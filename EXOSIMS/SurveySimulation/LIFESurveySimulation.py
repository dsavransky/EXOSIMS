"""Survey simulation interface for the LIFE nulling interferometer."""

from copy import deepcopy
import json
from pathlib import Path
import signal

import astropy.units as u
import numpy as np
from astropy.time import Time

from EXOSIMS.Prototypes.SurveySimulation import SurveySimulation
from EXOSIMS.TargetList.LIFETargetList import reference_rotation_angles
from EXOSIMS.util import LIFECheckpoint as checkpoint
from EXOSIMS.util import LIFEScheduling as scheduling


class LIFESurveySimulation(SurveySimulation):
    """LIFE survey simulation extending the EXOSIMS SurveySimulation.

    The base class provides module initialization, simulation state,
    and shared scheduling utilities.

    LIFE-specific methods implement detection-only mission scheduling
    and coordinate the Observatory, ZodiacalLight, and OpticalSystem
    modules without duplicating their physics.

    Inherited constructor options and attributes are documented in the parent class.

    Args:
        scriptfile (str or None):
            Optional EXOSIMS input specification file.
        ntFlux (int):
            Number of time intervals for inherited flux calculations.
        nVisitsMax (int):
            Maximum number of detection visits per target.
        charMargin (float):
            Characterization integration-time margin.
        dt_max (float):
            Maximum revisit-window time in days.
        record_counts_path (str or None):
            Optional photon-count output path.
        revisit_wait (float or None):
            Optional minimum revisit delay in days.
        nokoMap (bool):
            Skip keepout-map generation.
        nofZ (bool):
            Skip zodiacal-minimum precomputation.
        cachedir (str or None):
            Optional cache directory; None selects the EXOSIMS default.
        defaultAddExoplanetObsTime (bool):
            Count idle time as exoplanet observing time.
        find_known_RV (bool):
            Identify targets with known radial-velocity planets.
        include_known_RV (str or None):
            Optional known-planet target list path.
        make_debug_bird_plots (bool):
            Enable inherited completeness diagnostic plots.
        debug_plot_path (str or None):
            Directory for diagnostic plots.
        life_scheduler (str or None):
            Automatic scheduler identifier; None preserves manual scheduling.
        life_objective (str):
            Expected yield (E) or probability of at least one detection (P).
        life_linearj_revisits (bool):
            Enable cumulative LinearJ revisits, default True.
        life_mgg_top3 (bool):
            Enable three-pass Top3 MGG refinement, default True.
        life_temporal_cache_dir (str or None):
            Optional verified fixed-geometry temporal cache for MGG.
        life_temporal_cache_config_hash (str or None):
            Expected SHA-256 configuration fingerprint for that cache.
        life_checkpoint_dir (str or None):
            Optional trusted local checkpoint directory.
        life_resume (bool):
            Restore an existing checkpoint instead of starting a new mission.
        **specs (dict):
            Configuration passed to the inherited EXOSIMS module.

    Attributes:
        life_linearj_revisits (bool): LinearJ revisit switch.
        life_mgg_top3 (bool): MGG refinement switch.
        life_temporal_cache_dir (str or None): Optional archived rate cache path.
        life_temporal_cache_config_hash (str or None): Expected cache fingerprint.
    """

    def __init__(
        self,
        scriptfile=None,
        ntFlux=1,
        nVisitsMax=5,
        charMargin=0.15,
        dt_max=1.0,
        record_counts_path=None,
        revisit_wait=None,
        nokoMap=False,
        nofZ=False,
        cachedir=None,
        defaultAddExoplanetObsTime=True,
        find_known_RV=False,
        include_known_RV=None,
        make_debug_bird_plots=False,
        debug_plot_path=None,
        life_scheduler=None,
        life_objective="E",
        life_linearj_revisits=True,
        life_mgg_top3=True,
        life_temporal_cache_dir=None,
        life_temporal_cache_config_hash=None,
        life_checkpoint_dir=None,
        life_resume=False,
        **specs,
    ):
        # MissionSim expands JSON before constructing modules. Also honor
        # the two switches when this implementation is constructed directly.
        if scriptfile is not None:
            path = Path(scriptfile)
            if path.suffix.lower() == ".json":
                direct = json.loads(path.read_text())
            elif path.suffix.lower() in (".yaml", ".yml"):
                import yaml

                direct = yaml.safe_load(path.read_text())
            else:
                direct = {}
            life_checkpoint_dir = direct.get("life_checkpoint_dir", life_checkpoint_dir)
            life_resume = direct.get("life_resume", life_resume)
            life_scheduler = direct.get("life_scheduler", life_scheduler)
            life_objective = direct.get("life_objective", life_objective)
            life_linearj_revisits = direct.get(
                "life_linearj_revisits", life_linearj_revisits
            )
            life_mgg_top3 = direct.get("life_mgg_top3", life_mgg_top3)
            if direct.get("life_temporal_cache_dir") is not None:
                raise ValueError(
                    "Configure an archived temporal cache through MissionSim."
                )
        for name, value in (
            ("life_linearj_revisits", life_linearj_revisits),
            ("life_mgg_top3", life_mgg_top3),
        ):
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be boolean.")
        if life_scheduler is not None and life_scheduler not in (
            "ayo",
            *scheduling.WINDOWED_POLICIES,
        ):
            raise ValueError("Unknown LIFE scheduling policy.")
        if life_objective not in ("E", "P"):
            raise ValueError("Objective must be E or P.")
        self.life_scheduler = life_scheduler
        self.life_objective = life_objective
        self.life_linearj_revisits = bool(life_linearj_revisits)
        self.life_mgg_top3 = bool(life_mgg_top3)
        if (life_temporal_cache_dir is None) != (
            life_temporal_cache_config_hash is None
        ):
            raise ValueError(
                "Specify both the temporal cache directory and config hash."
            )
        self.life_temporal_cache_dir = (
            str(life_temporal_cache_dir)
            if life_temporal_cache_dir is not None
            else None
        )
        if life_temporal_cache_config_hash is not None and (
            not isinstance(life_temporal_cache_config_hash, str)
            or len(life_temporal_cache_config_hash) != 64
            or any(c not in "0123456789abcdef" for c in life_temporal_cache_config_hash)
        ):
            raise ValueError("Temporal cache config hash must be a SHA-256 hex digest.")
        self.life_temporal_cache_config_hash = life_temporal_cache_config_hash
        parent = dict(
            ntFlux=ntFlux,
            nVisitsMax=nVisitsMax,
            charMargin=charMargin,
            dt_max=dt_max,
            record_counts_path=record_counts_path,
            revisit_wait=revisit_wait,
            nokoMap=nokoMap,
            nofZ=nofZ,
            cachedir=cachedir,
            defaultAddExoplanetObsTime=defaultAddExoplanetObsTime,
            find_known_RV=find_known_RV,
            include_known_RV=include_known_RV,
            make_debug_bird_plots=make_debug_bird_plots,
            debug_plot_path=debug_plot_path,
        )
        if self.life_temporal_cache_dir is not None and not isinstance(
            specs.get("modules"), dict
        ):
            raise ValueError("Temporal cache requires MissionSim configuration.")
        if self.life_temporal_cache_dir is not None and not getattr(
            self, "_life_temporal_input_specs", None
        ):
            self._life_temporal_input_specs = deepcopy(
                {**{k: v for k, v in specs.items() if k != "logger"}, **parent}
            )
        if not isinstance(life_resume, bool):
            raise ValueError("life_resume must be boolean.")
        if life_resume and life_checkpoint_dir is None:
            raise ValueError("Resume requires a checkpoint directory.")
        if life_checkpoint_dir is not None and (
            life_scheduler is None or "seed" not in specs
        ):
            raise ValueError(
                "Checkpointing requires a JSON scheduler and explicit seed."
            )
        self.life_checkpoint_dir = (
            None if life_checkpoint_dir is None else str(life_checkpoint_dir)
        )
        self.life_resume = life_resume
        self._life_checkpoint_specs = (
            deepcopy(
                {
                    **{k: v for k, v in specs.items() if k != "logger"},
                    **parent,
                    "life_scheduler": life_scheduler,
                    "life_objective": life_objective,
                    "life_linearj_revisits": self.life_linearj_revisits,
                    "life_mgg_top3": self.life_mgg_top3,
                    "life_temporal_cache_dir": self.life_temporal_cache_dir,
                    "life_temporal_cache_config_hash": self.life_temporal_cache_config_hash,
                }
            )
            if life_checkpoint_dir is not None
            else None
        )
        self._life_scheduling_config = None
        self._life_snr_squared = None
        self._life_last_visit_snr = None
        super().__init__(scriptfile=scriptfile, **parent, **specs)
        self._outspec.update(
            life_checkpoint_dir=self.life_checkpoint_dir,
            life_resume=self.life_resume,
            life_scheduler=self.life_scheduler,
            life_objective=self.life_objective,
            life_linearj_revisits=self.life_linearj_revisits,
            life_mgg_top3=self.life_mgg_top3,
            life_temporal_cache_dir=self.life_temporal_cache_dir,
            life_temporal_cache_config_hash=self.life_temporal_cache_config_hash,
        )

    def _life_native_visit(self, visit):
        """Check a proposed visit against native keepout geometry.

        Args:
            visit (Visit): Proposed scheduled observation.

        Returns:
            bool: Whether its entire allocated science interval is visible.
        """
        cfg = self._life_scheduling_config
        tk = self.TimeKeeping
        n = self.TargetList.nStars
        start = (tk.missionStart + visit.start * u.day).tai.mjd
        end = (tk.missionStart + visit.end * u.day).tai.mjd
        return (
            self.keepout_filter(
                np.array([visit.star]),
                np.full(n, start),
                np.full(n, end),
                self.koMaps[cfg["mode"]["syst"]["name"]],
            ).size
            == 1
        )

    def _life_planning_rate(self, star, epoch, *, evolve, prepared=None):
        """Evaluate planning-population information at a specified epoch.

        Args:
            star (int): Target-star index.
            epoch (float): Mission time in days.
            evolve (bool): Propagate independent planning orbits if True.
            prepared (BatchedPlanningStar or None): Reusable physical planning inputs.

        Returns:
            numpy.ndarray: Squared SNR per day for each planning planet.
        """
        tl = self.TargetList
        obs = self.Observatory
        # Use the direct ephemeris path at the mission endpoint, where
        # interpolation may not extend to the final fractional day.
        previous = obs.has_earth_pos_interp
        if epoch >= self._life_scheduling_config["grid"][-1] - 1e-8:
            obs.has_earth_pos_interp = False
        try:
            coordinates = self.ZodiacalLight.get_life_local_zodi_coordinates(
                obs,
                tl,
                star,
                self.TimeKeeping.missionStart + epoch * u.day,
            )
        finally:
            obs.has_earth_pos_interp = previous
        if prepared is not None:
            return prepared.rate(coordinates, epoch if evolve else None)
        return self.Completeness.planning_information_rate(
            tl,
            star,
            self._life_scheduling_config["mode"],
            coordinates,
            epoch=epoch if evolve else None,
        )

    def _life_planning_information(self, star, start, exposure, *, prepared=None):
        """Integrate independent planning-planet information over a visit.

        Args:
            star (int): Target-star index.
            start (float): Science exposure start in mission days.
            exposure (float): Science exposure in days.
            prepared (BatchedPlanningStar or None): Reusable physical planning inputs.

        Returns:
            numpy.ndarray: Integrated squared SNR in aligned universe/planet order.
        """
        dt = exposure / self.ntFlux
        return sum(
            self._life_planning_rate(
                star, start + (k + 0.5) * dt, evolve=True, prepared=prepared
            )
            * dt
            for k in range(self.ntFlux)
        )

    def reset_sim(self, genNewPlanets=True, rewindPlanets=True, seed=None):
        """Reset a LIFE mission using fixed P-Pop realizations.

        Args:
            genNewPlanets (bool):
                Advance to the next predefined P-Pop universe.
            rewindPlanets (bool):
                Restore initial orbital positions when retaining
                the current universe.
            seed (int or None):
                Random seed passed to the inherited reset method.

        Returns:
            None: Resets the inherited survey state.

        Raises:
            ValueError:
                If the next universe is outside the catalog range.
        """
        if genNewPlanets:
            su = self.SimulatedUniverse
            current_id = su._outspec["ppop_universe_id"]

            su.select_ppop_universe(current_id + 1)

            # The newly selected universe is already initialized.
            rewindPlanets = False

        self._life_scheduling_config = None
        self._life_snr_squared = None
        self._life_last_visit_snr = None

        return super().reset_sim(
            genNewPlanets=False,
            rewindPlanets=rewindPlanets,
            seed=seed,
        )

    @staticmethod
    def make_life_sky_grid(
        half_width: u.Quantity,
        pixels_per_axis: int,
    ) -> tuple[u.Quantity, u.Quantity]:
        """Generate a square sky grid and its pixel solid angles.

        Args:
            half_width (astropy.units.Quantity):
                Angular half-width of the square grid.
            pixels_per_axis (int):
                Number of pixels along each sky axis.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Sky offsets, shape (n_pixels, 2), in radians; pixel solid angles, shape
                (n_pixels,), in sr.

        Notes:
            This method generates the integration grid only.
            It does not impose an optical field-of-view taper.
        """
        if not isinstance(half_width, u.Quantity):
            raise TypeError("half_width must be an Astropy Quantity.")

        width_rad = half_width.to_value(u.rad)

        if np.ndim(width_rad) != 0 or not np.isfinite(width_rad) or width_rad <= 0:
            raise ValueError("half_width must be finite and positive.")

        if (
            not isinstance(pixels_per_axis, (int, np.integer))
            or isinstance(pixels_per_axis, (bool, np.bool_))
            or pixels_per_axis < 2
        ):
            raise ValueError("pixels_per_axis must be an integer >= 2.")

        n = int(pixels_per_axis)
        pixel_width = 2.0 * width_rad / n

        axis = (np.arange(n) + 0.5) * pixel_width - width_rad

        xx, yy = np.meshgrid(axis, axis, indexing="ij")

        sky_positions = np.stack((xx.ravel(), yy.ravel()), axis=-1) * u.rad

        pixel_solid_angles = np.full(n * n, pixel_width**2) * u.sr

        return sky_positions, pixel_solid_angles

    def get_life_zodiacal_rates(
        self,
        sInd: int,
        wavelengths: u.Quantity,
        bin_widths: u.Quantity,
        sky_positions: u.Quantity,
        pixel_solid_angles: u.Quantity,
        rotation_angles: u.Quantity,
        mode: dict,
        local_zodi_longitude: u.Quantity,
        local_zodi_latitude: u.Quantity,
        nEZ: float | None = None,
        nulling_baseline: u.Quantity | None = None,
    ) -> dict[str, u.Quantity]:
        """Calculate local and exozodiacal photon rates for one star.

        Uses the configured TargetList and SimulatedUniverse to obtain
        stellar properties and, when possible, the system's dust level.

        Args:
            sInd (int):
                Index of the target star.
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            bin_widths (astropy.units.Quantity):
                Positive spectral-bin widths in length units.
            sky_positions (astropy.units.Quantity):
                Angular integration grid, shape (n_sky, 2).
            pixel_solid_angles (astropy.units.Quantity):
                Solid angles of grid pixels in sr.
            rotation_angles (astropy.units.Quantity):
                Projected array rotation angles.
            mode (dict):
                EXOSIMS observing-mode configuration.
            local_zodi_longitude (astropy.units.Quantity):
                Solar-relative target longitude.
            local_zodi_latitude (astropy.units.Quantity):
                Target ecliptic latitude.
            nEZ (float or None):
                Dust level in zodis; if None, use an unambiguous simulated system level.
            nulling_baseline (astropy.units.Quantity or None):
                Observation nulling baseline, or the configured default.

        Returns:
            dict[str, astropy.units.Quantity]:
                Local and exozodi left/right count rates, each shape (n_configurations,
                n_wavelengths) in 1/s.

        Notes:
            The exozodi is face-on and axisymmetric.
            The local foreground uses Mennesson, Darwinsim, or JWST.
            Optical field-of-view attenuation is not added here.
        """
        if (
            not isinstance(sInd, (int, np.integer))
            or isinstance(sInd, (bool, np.bool_))
            or sInd < 0
            or sInd >= len(self.TargetList.L)
        ):
            raise ValueError("sInd must identify a valid target star.")

        TL = self.TargetList
        ZL = self.ZodiacalLight
        Obs = self.Observatory
        OS = self.OpticalSystem

        # ---------------------------------------------------------
        # 1. Stellar parameters
        # ---------------------------------------------------------
        star_distance = TL.dist[sInd]
        star_luminosity = TL.L[sInd]

        # ---------------------------------------------------------
        # 2. Exozodiacal dust level
        # ---------------------------------------------------------
        if nEZ is None:
            SU = self.SimulatedUniverse
            planet_indices = np.flatnonzero(np.asarray(SU.plan2star) == sInd)

            if planet_indices.size == 0:
                raise ValueError(
                    "No planet-associated nEZ value for this star. "
                    "Provide an explicit nEZ."
                )

            dust_levels = np.asarray(SU.nEZ, dtype=float)[planet_indices]

            if not np.all(dust_levels == dust_levels[0]):
                raise ValueError(
                    "Multiple nEZ values found for one star. "
                    "Provide an explicit system-level nEZ."
                )

            nEZ = float(dust_levels[0])

        positions = Obs.get_collector_positions(
            rotation_angles,
            nulling_baseline=nulling_baseline,
        )

        absolute_longitude = None

        if mode.get("LIFE_local_zodi_model", "mennesson") == "jwst":
            absolute_longitude, local_zodi_latitude = OS.get_jwst_zodi_coordinates(
                TL, sInd
            )

        return OS.get_life_zodiacal_rates(
            zodiacal_light=ZL,
            collector_positions=positions,
            wavelengths=wavelengths,
            bin_widths=bin_widths,
            sky_positions=sky_positions,
            pixel_solid_angles=pixel_solid_angles,
            star_distance=star_distance,
            star_luminosity=star_luminosity,
            nEZ=nEZ,
            mode=mode,
            local_zodi_longitude=local_zodi_longitude,
            local_zodi_latitude=local_zodi_latitude,
            absolute_longitude=absolute_longitude,
        )

    def make_life_rate_provider(self, reference_context):
        """Delegate reference spectral-rate construction to OpticalSystem.

        Args:
            reference_context (callable):
                Maps reference candidates to explicit observation conditions.

        Returns:
            callable:
                Reference spectral-rate provider using survey geometry.
        """
        if not callable(reference_context):
            raise TypeError("reference_context must be callable.")

        def checked_context(TL, sInd, fZ, JEZ, mode, TK):
            """Validate the target list before evaluating reference conditions."""
            if TL is not self.TargetList:
                raise ValueError("TargetList does not match survey.")

            return reference_context(TL, sInd, fZ, JEZ, mode, TK)

        def evaluate_observation(TL, **inputs):
            """Evaluate a reference observation using initialized survey geometry."""
            return self.get_life_detection_metrics(**inputs)

        return self.OpticalSystem.make_life_rate_provider(
            checked_context,
            evaluate_observation=evaluate_observation,
        )

    def run_sim(self):
        """Run the survey, optionally saving at safe interruption boundaries.

        Returns:
            None: Mission results are stored in DRM.
        """
        if self.life_checkpoint_dir is None:
            return self._run_life_survey()
        path = Path(self.life_checkpoint_dir) / "mission.pkl"
        identity = checkpoint.fingerprint(self, self._life_checkpoint_specs)
        mode = self.TargetList.filter_mode
        if self.DRM or self.TimeKeeping.currentTimeNorm != 0 * u.day:
            raise ValueError("Checkpoint runs require a freshly initialized mission.")
        if self.life_resume:
            if checkpoint.restore(path, self, identity, mode):
                self.vprint("LIFE checkpoint already complete.")
                return
        else:
            if path.exists():
                raise FileExistsError(f"LIFE checkpoint already exists: {path}")
            if self._life_scheduling_config is not None:
                raise ValueError("Checkpointing requires automatic scheduler setup.")
            self.configure_life_chronological_policy(
                policy=self.life_scheduler, objective=self.life_objective
            )
            checkpoint.save(path, self, identity)

        stop = False

        def request_stop(signum, frame):
            nonlocal stop
            stop = True

        previous = signal.signal(signal.SIGINT, request_stop)
        try:
            self._run_life_survey(
                boundary=lambda: checkpoint.save(path, self, identity),
                stopped=lambda: stop,
            )
            if stop:
                self.vprint(f"LIFE interrupted; checkpoint saved at {path}")
                raise KeyboardInterrupt
            checkpoint.save(path, self, identity, complete=True)
        finally:
            signal.signal(signal.SIGINT, previous)

    def _run_life_survey(self, boundary=None, stopped=None):
        """Execute a detection-only LIFE survey.

        Results are stored in the inherited Design Reference Mission
        (DRM) list using the conventional EXOSIMS detection fields.

        Args:
            boundary (callable or None, optional):
                Callback invoked at safe observation boundaries. Defaults to
                None.
            stopped (callable or None, optional):
                Callback reporting whether an interruption was requested.
                Defaults to None.

        Notes:
            Target selection uses independent planning-population
            statistics. Realized planetary properties are accessed
            only after a target has been selected.

            Characterization, false alarms, and formation maneuvers are not modeled.
            LinearJ can reserve revisits using independent dynamic planning
            completeness and cumulative per-planet squared SNR. Zero characterization times
            and statuses denote observations that were not performed.

            When no target is immediately eligible, the scheduler advances
            to a future keepout-grid epoch or observing block. The survey
            terminates when no further feasible observations remain or
            mission resources are exhausted.
        """
        OS = self.OpticalSystem
        TL = self.TargetList
        SU = self.SimulatedUniverse
        Obs = self.Observatory
        TK = self.TimeKeeping

        if OS.haveOcculter:
            raise NotImplementedError(
                "LIFE mission execution does not support occulter maneuvers."
            )

        det_mode = next(mode for mode in OS.observingModes if mode["detectionMode"])

        if det_mode is not TL.filter_mode:
            raise NotImplementedError(
                "LIFE mission execution requires the TargetList "
                "reference detection mode."
            )

        if self.life_scheduler is not None and self._life_scheduling_config is None:
            self.configure_life_chronological_policy(
                policy=self.life_scheduler, objective=self.life_objective
            )

        message = f"OB{TK.OBnumber}: LIFE detection survey beginning."
        self.logger.info(message)
        self.vprint(message)

        sInd = self.DRM[-1]["star_ind"] if self.DRM else None
        ObsNum = len(self.DRM)

        termination_reason = "Mission resources exhausted."

        while not TK.mission_is_over(OS, Obs, det_mode):
            if stopped is not None and stopped():
                return
            DRM, next_sInd, det_intTime, waitTime = self.next_target(
                sInd,
                det_mode,
            )

            if next_sInd is None:
                if self.advance_life_mission(det_mode):
                    if boundary is not None:
                        boundary()
                    continue

                termination_reason = "No further feasible LIFE observations."
                break

            sInd = next_sInd

            if waitTime is not None and waitTime != 0 * u.day:
                raise NotImplementedError(
                    "LIFE formation maneuver times are not yet supported."
                )

            ObsNum += 1

            DRM["star_ind"] = sInd
            DRM["star_name"] = TL.Name[sInd]
            DRM["arrival_time"] = TK.currentTimeNorm.to(u.day).copy()
            DRM["OB_nb"] = TK.OBnumber
            DRM["ObsNum"] = ObsNum

            pInds = np.flatnonzero(SU.plan2star == sInd)
            DRM["plan_inds"] = pInds

            (
                detected,
                det_fZ,
                det_JEZ,
                det_systemParams,
                det_SNR,
                FA,
            ) = self.observation_detection(
                sInd,
                det_intTime.copy(),
                det_mode,
            )

            DRM["det_time"] = det_intTime.to(u.day)
            DRM["det_status"] = detected
            DRM["det_SNR"] = det_SNR
            schedule = getattr(self, "_life_scheduling_config", None)
            if schedule is not None and schedule.get("linearj_revisits"):
                DRM["det_visit_SNR"] = self._life_last_visit_snr.copy()
            DRM["det_fZ"] = det_fZ.to(self.fZ_unit)
            DRM["det_JEZ"] = det_JEZ.to(self.JEZ_unit)
            DRM["det_params"] = det_systemParams

            # Preserve the conventional not-characterized status.
            # No characterization exposure or physical calculation occurs.
            DRM["char_time"] = 0.0 * u.day
            DRM["char_status"] = np.zeros(pInds.size, dtype=int)
            DRM["char_SNR"] = np.zeros(pInds.size, dtype=float)
            DRM["char_fZ"] = 0.0 * self.fZ_unit
            DRM["char_params"] = {}
            DRM["char_mode"] = None

            # False alarms are not modeled in the current LIFE survey.
            DRM["FA_det_status"] = int(FA)
            DRM["FA_char_status"] = 0
            DRM["FA_char_SNR"] = 0.0
            DRM["FA_char_JEZ"] = 0.0 * self.JEZ_unit
            DRM["FA_char_dMag"] = 0.0
            DRM["FA_char_WA"] = 0.0 * u.arcsec

            DRM["det_mode"] = {
                key: value
                for key, value in det_mode.items()
                if key not in ("inst", "syst")
            }

            DRM["exoplanetObsTime"] = TK.exoplanetObsTime.copy()

            self.DRM.append(DRM)

            message = (
                f"LIFE observation {ObsNum}: "
                f"{TL.Name[sInd]}, "
                f"{np.count_nonzero(detected == 1)} detections."
            )
            self.logger.info(message)
            self.vprint(message)

            if np.isinf(TK.OBduration) and TK.missionPortion < 1.0:
                observation_duration = TK.currentTimeNorm - DRM["arrival_time"]

                reserved_time = (
                    observation_duration * (1.0 - TK.missionPortion) / TK.missionPortion
                )

                reserved_time = min(
                    reserved_time,
                    TK.missionLife.to(u.day) - TK.currentTimeNorm,
                    TK.OBendTimes[TK.OBnumber] - TK.currentTimeNorm,
                )

                if reserved_time > 0 * u.day:
                    if not TK.allocate_time(
                        reserved_time,
                        addExoplanetObsTime=False,
                    ):
                        raise RuntimeError("Could not allocate LIFE non-science time.")

            if boundary is not None:
                boundary()

        message = (
            f"LIFE survey ended: {termination_reason} "
            f"Results stored in SurveySimulation.DRM."
        )
        self.logger.info(message)
        self.vprint(message)

    def advance_life_mission(self, mode):
        """Advance LIFE mission time when no target is immediately eligible.

        Args:
            mode (dict):
                Detection observing mode.

        Returns:
            bool:
                True if mission time or observing-block state advanced.
                False if no further advancement is feasible.

        Notes:
            Future scheduling uses only independent reference integration
            times, target visit counts, mission resources, and keepout
            geometry.

            Waiting within an observing block respects the inherited
            defaultAddExoplanetObsTime setting. Gaps between observing
            blocks are not charged as exoplanet observing time.

            Visibility is sampled using the existing keepout grid rather
            than continuously optimized observation start times.
        """
        if getattr(self, "_life_scheduling_config", None) is not None:
            if self.nVisitsMax <= 0:
                return False

            TK = self.TimeKeeping

            now = float(TK.currentTimeNorm.to_value(u.day))

            visited = frozenset(np.flatnonzero(self.starVisits > 0))

            config = self._life_scheduling_config

            policy = config.get("policy")

            if policy in scheduling.WINDOWED_POLICIES:
                visit = scheduling.next_windowed_visit(config, visited)
                if visit is None:
                    return False
                epoch = visit.departure
            elif config["objective"] == "P" and policy == "ayo":
                epoch, actions, _ = scheduling.static_probability_actions(
                    self, now, visited
                )
                if not actions:
                    return False
            else:
                epoch, actions = self._life_future_actions(now, visited)
                if not actions and "recovery_options" in config:
                    epoch, actions = scheduling.recovery_future_actions(
                        self, now, visited
                    )
                if not actions:
                    return False
            if epoch <= now:
                return False
            return TK.allocate_time(
                (epoch - now) * u.day,
                addExoplanetObsTime=self.defaultAddExoplanetObsTime,
            )

        OS = self.OpticalSystem
        Obs = self.Observatory
        TK = self.TimeKeeping

        sInds = self.revisitFilter(
            self.intTimeFilterInds,
            TK.currentTimeNorm,
        )

        if sInds.size == 0:
            return False

        overhead = Obs.settlingTime + mode["syst"]["ohTime"]
        multiplier = float(mode["timeMultiplier"])

        remaining_mission_time = TK.missionLife.to(u.day) - TK.currentTimeNorm

        remaining_science_time = (
            TK.missionLife.to(u.day) * TK.missionPortion - TK.exoplanetObsTime
        )

        remaining_time = min(
            remaining_mission_time,
            remaining_science_time,
        )

        reference_times = self.calc_targ_intTime(
            sInds,
            TK.currentTimeAbs + np.zeros(sInds.size) * u.day,
            mode,
        )

        allocated_times = reference_times * multiplier + overhead

        valid = (
            np.isfinite(reference_times.to_value(u.day))
            & (reference_times > 0 * u.day)
            & (reference_times * multiplier <= OS.intCutoff)
            & (allocated_times <= remaining_time)
        )

        sInds = sInds[valid]

        if sInds.size == 0:
            return False

        # Reject advancement if none of the remaining targets has
        # any observable keepout samples after the earliest exposure start.
        exposure_start = TK.currentTimeAbs + overhead

        ko_times = self.koTimes.tai.mjd
        ko_map = self.koMaps[mode["syst"]["name"]]

        future_start = np.searchsorted(
            ko_times,
            exposure_start.tai.mjd,
            side="left",
        )

        if future_start >= ko_times.size:
            return False

        if not np.any(ko_map[sInds, future_start:]):
            return False

        current_time = TK.currentTimeNorm.copy()
        block_end = TK.OBendTimes[TK.OBnumber]

        # Move to the next observing block when the current one ends.
        if current_time >= block_end:
            if TK.OBnumber + 1 >= len(TK.OBstartTimes):
                return False

            previous_block = TK.OBnumber

            TK.advancetToStartOfNextOB()

            if TK.currentTimeNorm < current_time or TK.OBnumber <= previous_block:
                raise RuntimeError(
                    "LIFE observing-block advancement made no valid progress."
                )

            return True

        # Retry at the next keepout-grid epoch or the end of the
        # current observing block, whichever occurs first.
        grid_times = (self.koTimes - TK.missionStart).to(u.day)

        future_grid_times = grid_times[grid_times > current_time]

        if future_grid_times.size == 0:
            return False

        next_time = min(
            future_grid_times[0],
            block_end,
            TK.missionLife.to(u.day),
        )

        idle_time = next_time - current_time

        if idle_time <= 0 * u.day:
            return False

        success = TK.allocate_time(
            idle_time,
            addExoplanetObsTime=self.defaultAddExoplanetObsTime,
        )

        if not success:
            return False

        if TK.currentTimeNorm <= current_time:
            raise RuntimeError("LIFE mission-time advancement made no progress.")

        return True

    def configure_life_chronological_policy(
        self,
        policy="mgg",
        ayo_candidate_limit=8,
        random_seed=42,
        n_bins=400,
        objective="E",
        recover_unused_time=False,
    ):
        """Configure a LIFE detection policy at mission start.

        Args:
            policy (str): Scheduler name: mgg, ayo, slsqp, or linearj.
            ayo_candidate_limit (int): Maximum number of AYO candidate exposures.
            random_seed (int): LinearJ tie-breaking seed.
            n_bins (int): Completeness interpolation resolution.
            objective (str): Expected yield (E) or joint detection probability (P).
            recover_unused_time (bool): Enable AYO recovery of unused mission time.

        Returns:
            None: Sets the mission planning configuration and planned allocation.
        """
        if policy not in ("ayo", *scheduling.WINDOWED_POLICIES):
            raise ValueError("Unknown LIFE scheduling policy.")

        if objective not in ("E", "P"):
            raise ValueError("Objective must be E or P.")

        if self.TimeKeeping.currentTimeNorm != 0 * u.day:
            raise ValueError("Configure the policy at mission start.")

        if np.any(self.starVisits):
            raise ValueError("Configure the policy before observations.")

        self._initialize_life_planning(
            ayo_candidate_limit=ayo_candidate_limit,
        )

        config = self._life_scheduling_config
        config["policy"] = policy
        config["objective"] = objective

        if objective == "P":
            thresholds = np.stack(
                [
                    np.min(matrix, axis=1, initial=np.inf)
                    for matrix in config["planning_matrices"]
                ]
            )

            config["coverage_thresholds"] = thresholds
            config["covered"] = np.zeros(thresholds.shape[1], dtype=bool)

        if not isinstance(recover_unused_time, (bool, np.bool_)):
            raise ValueError("Recovery configuration must be boolean.")

        if recover_unused_time:
            if policy != "ayo":
                raise ValueError("Recovery is supported only for AYO.")

            config["recovery_options"] = config["options"].copy()
            config["recovery_visits"] = []

            if objective == "P":
                config["recovery_covered"] = np.zeros_like(config["covered"])

        TL = self.TargetList
        comp = self.Completeness
        mode = config["mode"]

        budget = config["end"]
        overhead = config["overhead"]
        multiplier = config["multiplier"]

        if policy == "linearj":
            sInds = np.arange(TL.nStars)

            reference = (
                self.calc_targ_intTime(
                    sInds,
                    self.TimeKeeping.currentTimeAbs
                    + np.full(TL.nStars, overhead) * u.day,
                    mode,
                )
                .to_value(u.day)
                .copy()
            )

            reference[~np.isin(sInds, self.intTimeFilterInds)] = np.nan

        if policy in scheduling.WINDOWED_POLICIES:
            windows = scheduling.windows_from_keepout(
                config["grid"],
                self.koMaps[mode["syst"]["name"]],
            )

        if policy == "linearj":
            allocation = scheduling.plan_linearj(
                self, config, reference, windows, random_seed
            )
        elif policy == "mgg":
            allocation = scheduling.plan_mgg(self, config, windows)
        elif policy == "slsqp":
            allocation = scheduling.plan_windowed_slsqp(self, config, windows, n_bins)
        else:
            allocation = scheduling.plan_ayo(self, config, n_bins)

        if (
            allocation.shape != (TL.nStars,)
            or np.any(~np.isfinite(allocation))
            or np.any(allocation < 0)
            or (
                not config.get("linearj_revisits")
                and np.any(allocation > config["cutoff"] + 1e-9)
            )
        ):
            raise RuntimeError("Invalid LIFE allocation.")

        if config.get("linearj_revisits"):
            charged = sum(
                overhead + multiplier * v.exposure for v in config["windowed_visits"]
            )
        else:
            charged = multiplier * np.sum(allocation) + overhead * np.count_nonzero(
                allocation
            )

        if charged > budget + 1e-9:
            raise RuntimeError("LIFE allocation exceeded the budget.")

        config["planned_allocation"] = allocation.copy()

        if config.get("linearj_revisits"):
            yields = np.zeros(TL.nStars)
            for record in config["linearj_diagnostics"]:
                yields[record["star_index"]] += record["expected_yield"]
            statistics = {"expected_detections": yields}
        else:
            statistics = comp.get_ppop_detection_statistics(
                allocation * u.day,
                TL,
                np.arange(TL.nStars),
                mode,
            )

        config["options"] = [
            (
                (
                    np.array([exposure]),
                    np.array([reward]),
                    np.array([reward / (overhead + multiplier * exposure)]),
                )
                if exposure > 0 and reward > 0
                else (np.empty(0), np.empty(0), np.empty(0))
            )
            for exposure, reward in zip(allocation, statistics["expected_detections"])
        ]

    def _initialize_life_planning(self, ayo_candidate_limit=8):
        """Prepare shared planning matrices, visibility and exposure options.

        Args:
            ayo_candidate_limit (int): Maximum AYO candidate count.

        Returns:
            None: Stores planning data in the scheduling configuration.
        """
        if not isinstance(ayo_candidate_limit, int) or ayo_candidate_limit < 1:
            raise ValueError("ayo_candidate_limit must be a positive integer.")

        planning = self.Completeness.PlanetPopulation
        evaluation = self.SimulatedUniverse.PlanetPopulation
        if planning is evaluation or planning.ppop_sha256 == evaluation.ppop_sha256:
            raise ValueError(
                "LIFE scheduling requires separate planning and evaluation "
                "P-Pop catalogs."
            )

        TL = self.TargetList
        TK = self.TimeKeeping
        mode = TL.filter_mode

        if TK.missionPortion != 1.0 or len(TK.OBendTimes) != 1:
            raise NotImplementedError(
                "LIFE scheduling requires one observing block and missionPortion=1."
            )

        if self.OpticalSystem.haveOcculter:
            raise NotImplementedError("Occulter maneuvers are unsupported.")

        overhead = float(
            (self.Observatory.settlingTime + mode["syst"]["ohTime"]).to_value(u.day)
        )

        multiplier = float(mode["timeMultiplier"])

        cutoff = self.OpticalSystem.intCutoff.to_value(u.day) / multiplier

        if not np.isfinite(overhead) or overhead < 0:
            raise ValueError("Invalid observation overhead.")

        if not np.isfinite(multiplier) or multiplier < 1:
            raise ValueError("Invalid observation time multiplier.")

        grid = (self.koTimes - TK.missionStart).to_value(u.day)

        visible = np.asarray(
            self.koMaps[mode["syst"]["name"]],
            dtype=bool,
        )

        if (
            grid.size < 2
            or np.any(np.diff(grid) <= 0)
            or visible.shape != (TL.nStars, grid.size)
        ):
            raise ValueError("Invalid LIFE keepout grid.")

        mission_end = min(
            TK.missionLife.to_value(u.day),
            TK.OBendTimes[0].to_value(u.day),
        )

        if grid[-1] < mission_end - 1e-9:
            endpoint = TK.missionStart + np.array([mission_end]) * u.day

            systems = {
                m["syst"]["name"]: m["syst"] for m in self.OpticalSystem.observingModes
            }

            names = list(self.koMaps)
            keys = (
                "koAngles_Sun",
                "koAngles_Moon",
                "koAngles_Earth",
                "koAngles_Small",
            )

            koangles = np.asarray(
                [[systems[name][key] for key in keys] for name in names]
            )

            obs = self.Observatory

            # Use the native direct ephemeris path at the endpoint
            # to avoid the known Earth interpolation boundary bug.
            previous = obs.has_earth_pos_interp
            obs.has_earth_pos_interp = False

            try:
                endpoint_map = obs.keepout(
                    TL,
                    np.arange(TL.nStars),
                    endpoint,
                    koangles,
                )
            finally:
                obs.has_earth_pos_interp = previous

            for i, name in enumerate(names):
                self.koMaps[name] = np.concatenate(
                    (self.koMaps[name], endpoint_map[i]),
                    axis=1,
                )

            self.koTimes = Time(
                np.concatenate((self.koTimes.tai.mjd, endpoint.tai.mjd)),
                format="mjd",
                scale="tai",
            )

            self.koTimes_mjd = self.koTimes.mjd
            grid = (self.koTimes - TK.missionStart).to_value(u.day)
            visible = self.koMaps[mode["syst"]["name"]]

        # First unavailable sample at or after every grid point.
        next_bad = np.minimum.accumulate(
            np.where(
                visible,
                grid.size,
                np.arange(grid.size)[None, :],
            )[:, ::-1],
            axis=1,
        )[:, ::-1]

        options = []
        planning_matrices = []

        if getattr(self.Completeness, "life_workers", 1) > 1:
            self.Completeness.prepare_ppop_detection_times(TL, range(TL.nStars), mode)

        for sInd in range(TL.nStars):
            matrix = self.Completeness.get_ppop_detection_times(
                TL,
                sInd,
                mode,
            ).to_value(u.day)

            if matrix.ndim != 2 or matrix.shape[0] == 0:
                raise ValueError("Invalid planning detection-time matrix.")

            planning_matrices.append(matrix)

            finite = matrix[np.isfinite(matrix) & (matrix > 0)]

            times, counts = np.unique(
                finite,
                return_counts=True,
            )

            # Small numerical margin for unit-conversion roundoff.
            times = times + 1e-10

            rewards = np.cumsum(counts) / matrix.shape[0]

            valid = times <= cutoff

            times = times[valid]
            rewards = rewards[valid]

            rates = rewards / (overhead + multiplier * times)

            options.append((times, rewards, rates))

        self._life_scheduling_config = {
            "policy": None,
            "objective": "E",
            "ayo_candidate_limit": ayo_candidate_limit,
            "mode": mode,
            "overhead": overhead,
            "multiplier": multiplier,
            "cutoff": cutoff,
            "grid": grid,
            "next_bad": next_bad,
            "end": mission_end,
            "options": options,
            "planning_matrices": planning_matrices,
        }

    def _life_candidate_actions(
        self,
        now,
        visited,
        covered=None,
        *,
        expected_yield=False,
        options=None,
    ):
        """Return feasible target and exposure choices at a future epoch.

        Args:
            now (float): Mission epoch in days before observation overhead.
            visited (set): Previously observed star indices.
            covered (numpy.ndarray, optional): Boolean universe coverage.
            expected_yield (bool): Rank by expected detections instead of P.
            options (list, optional): Exposure, reward and rate arrays per star.

        Returns:
            list: Tuples of star index, exposure in days, cost in days and reward.
        """
        config = self._life_scheduling_config

        if expected_yield:
            covered = None
        elif covered is None:
            covered = config.get("covered")

        grid = config["grid"]
        overhead = config["overhead"]
        multiplier = config["multiplier"]

        start = now + overhead

        if start < grid[0] or start >= config["end"]:
            return []

        # Include the grid sample preceding the exposure start.
        lo = max(
            np.searchsorted(grid, start - 1e-9) - 1,
            0,
        )

        last_good = config["next_bad"][:, lo] - 1

        actions = []

        if options is None:
            options = config["options"]

        for sInd, (times, rewards, rates) in enumerate(options):
            if sInd in visited or last_good[sInd] < lo or times.size == 0:
                continue

            end = min(
                config["end"],
                grid[last_good[sInd]],
            )

            capacity = min(
                config["cutoff"],
                (end - start - 1e-9) / multiplier,
            )

            n = np.searchsorted(
                times,
                capacity,
                side="right",
            )

            if n == 0:
                continue

            # Retain the existing E candidate-selection rule.
            if covered is None:
                candidate_rewards = rewards[:n]
                candidate_rates = rates[:n]
                best_reward = n - 1

            else:
                # Exact marginal P for all feasible exposure thresholds.
                first = config["coverage_thresholds"][sInd]

                uncovered = np.sort(first[~covered])

                candidate_rewards = (
                    np.searchsorted(
                        uncovered,
                        times[:n],
                        side="right",
                    )
                    / covered.size
                )

                if candidate_rewards[-1] == 0:
                    continue

                candidate_rates = candidate_rewards / (
                    overhead + multiplier * times[:n]
                )

                # Do not extend exposure beyond P saturation.
                best_reward = int(
                    np.searchsorted(
                        candidate_rewards,
                        candidate_rewards[-1],
                        side="left",
                    )
                )

            best_rate = int(np.argmax(candidate_rates))

            for j in sorted({best_rate, best_reward}):
                exposure = float(times[j])
                reward = float(candidate_rewards[j])
                cost = overhead + multiplier * exposure

                actions.append((sInd, exposure, cost, reward))

        actions.sort(
            key=lambda a: (
                -a[3] / a[2],
                -a[3],
                a[0],
                a[1],
            )
        )

        return actions

    def _life_future_actions(
        self, now, visited, covered=None, *, expected_yield=False, options=None
    ):
        """Find the next feasible epoch, including forced waiting.

        Args:
            now (float): Current mission time in days.
            visited (set): Previously observed star indices.
            covered (numpy.ndarray, optional): Boolean universe coverage.
            expected_yield (bool): Rank by expected detections instead of P.
            options (list, optional): Exposure, reward and rate arrays per star.

        Returns:
            tuple: Mission epoch in days or None, and feasible actions.
        """
        config = self._life_scheduling_config

        if expected_yield:
            covered = None
        elif covered is None:
            covered = config.get("covered")

        recovery = options is not None
        if options is None:
            options = config["options"]
        elif not any(
            i not in visited and option[0].size > 0 for i, option in enumerate(options)
        ):
            return None, []

        actions = self._life_candidate_actions(
            now,
            visited,
            covered=covered,
            expected_yield=expected_yield,
            **({"options": options} if recovery else {}),
        )

        if actions:
            return now, actions

        if covered is not None and not recovery:
            # Avoid scanning future epochs when no remaining target
            # can cover an additional universe at any candidate time.
            if not any(
                i not in visited
                and option[0].size > 0
                and np.any(
                    ~covered & (config["coverage_thresholds"][i] <= option[0][-1])
                )
                for i, option in enumerate(options)
            ):
                return None, []

        if not recovery and not any(
            i not in visited and option[0].size > 0 for i, option in enumerate(options)
        ):
            return None, []

        for epoch in config["grid"]:
            if epoch <= now + 1e-9:
                continue

            if epoch >= config["end"]:
                break

            actions = self._life_candidate_actions(
                float(epoch),
                visited,
                covered=covered,
                expected_yield=expected_yield,
                **({"options": options} if recovery else {}),
            )

            if actions:
                return float(epoch), actions

        return None, []

    def _select_life_action(self, now, visited):
        """Select the next feasible scheduled observation.

        Args:
            now (float): Current mission time in days.
            visited (set): Previously observed star indices.

        Returns:
            tuple or None: Star index, exposure and cost in days, and reward.
        """
        config = self._life_scheduling_config
        config["recovery_active"] = False

        if config["policy"] in scheduling.WINDOWED_POLICIES:
            visit = scheduling.next_windowed_visit(config, visited)

            if visit is None:
                return None

            if now < visit.departure - 1e-10:
                return None

            if now > visit.departure + 1e-9:
                raise RuntimeError(
                    "Visibility-aware scheduler missed a reserved visit."
                )

            if config.get("linearj_revisits"):
                record = config["linearj_diagnostics"][config["visit_cursor"]]
                reward = record["expected_yield"]
                if config["objective"] == "P" and record["marginal_probability"] > 0:
                    reward = record["marginal_probability"]
            else:
                if "temporal_counts" in config:
                    counts = config["temporal_counts"][visit.star]
                else:
                    matrix = config["planning_matrices"][visit.star]
                    counts = np.count_nonzero(matrix <= visit.exposure, axis=1)
                reward = scheduling.mission_reward(counts)
                if config["objective"] == "P":
                    marginal = scheduling.mission_reward(counts, "P", config["covered"])
                    if marginal > 0:
                        reward = marginal

            return (
                visit.star,
                visit.exposure,
                config["overhead"] + config["multiplier"] * visit.exposure,
                reward,
            )

        if config["policy"] != "ayo":
            raise ValueError("Invalid LIFE scheduling policy.")

        if config["objective"] == "P":
            epoch, actions, recovered = scheduling.static_probability_actions(
                self, now, visited
            )

            if not actions or epoch > now + 1e-9:
                return None

            config["recovery_active"] = recovered
            return actions[0]

        actions = self._life_candidate_actions(now, visited)

        if not actions:
            if "recovery_options" in config:
                _, planned = self._life_future_actions(now, visited)

                if not planned:
                    epoch, recovered = scheduling.recovery_future_actions(
                        self, now, visited
                    )

                    if recovered and epoch <= now + 1e-9:
                        config["recovery_active"] = True
                        return recovered[0]

            return None

        epoch, actions = self._life_future_actions(now, visited)

        return min(
            actions[: config["ayo_candidate_limit"]],
            key=lambda a: (
                -a[3] / (epoch + a[2] - now),
                -a[3],
                a[0],
                a[1],
            ),
        )

    def _next_life_scheduled_target(self, mode):
        """Execute the first scheduling decision.

        Args:
            mode (dict): Active detection observing mode.

        Returns:
            tuple: DRM dictionary, star index, integration time and wait time.
                The last three entries are None if no observation is selected.
        """
        config = self._life_scheduling_config
        TK = self.TimeKeeping

        if mode is not config["mode"]:
            raise ValueError("LIFE scheduling observing mode changed.")

        if self.nVisitsMax <= 0:
            return {}, None, None, None

        now = float(TK.currentTimeNorm.to_value(u.day))

        visited = frozenset(np.flatnonzero(self.starVisits > 0))

        action = self._select_life_action(
            now,
            visited,
        )

        if action is None:
            return {}, None, None, None

        sInd, exposure, _, _ = action
        intTime = exposure * u.day

        max_time = min(
            TK.get_ObsDetectionMaxIntTime(
                self.Observatory,
                mode,
            )
        )

        if intTime > max_time:
            raise RuntimeError("LIFE scheduling exceeded the native time constraint.")

        start = TK.currentTimeAbs + config["overhead"] * u.day

        end = start + intTime * config["multiplier"]

        start_mjd = np.full(
            self.TargetList.nStars,
            start.tai.mjd,
        )

        end_mjd = np.full(
            self.TargetList.nStars,
            end.tai.mjd,
        )

        valid = self.keepout_filter(
            np.array([sInd]),
            start_mjd,
            end_mjd,
            self.koMaps[mode["syst"]["name"]],
        )

        if valid.size != 1:
            raise RuntimeError("LIFE scheduling failed the native keepout check.")

        if "covered" in config:
            if "temporal_counts" in config:
                config["covered"] |= config["temporal_counts"][sInd] > 0
            else:
                config["covered"] |= config["coverage_thresholds"][sInd] <= exposure

        if "visit_cursor" in config:
            if self.starVisits[sInd] >= self.nVisitsMax:
                raise RuntimeError("LinearJ exceeded the native visit limit.")
            config["visit_cursor"] += 1

        if "recovery_covered" in config:
            config["recovery_covered"] |= (
                config["coverage_thresholds"][sInd] <= exposure
            )

        if config.get("recovery_active", False):
            config["recovery_visits"].append((int(sInd), float(exposure)))

        self.starVisits[sInd] += 1

        self.lastObsTimes[sInd] = TK.currentTimeNorm + config["overhead"] * u.day

        return {}, sInd, intTime, 0.0 * u.day

    def calc_targ_intTime(self, sInds, startTimes, mode):
        """Return physical reference integration times for LIFE targets.

        Args:
            sInds (numpy.ndarray):
                Candidate target-star indices, shape (n_candidates,).
            startTimes (astropy.time.Time):
                Absolute observation start times, shape (n_candidates,).
                Unused under fixed reference observing conditions.
            mode (dict):
                Detection observing mode.

        Returns:
            astropy.units.Quantity:
                Reference science integration times in days, shape
                (n_candidates,). Undefined times remain NaN.

        Notes:
            Planning uses the reference observation configuration.
            Actual observation execution uses time-dependent planetary
            geometry and zodiacal backgrounds.
        """
        TL = self.TargetList

        if mode is not TL.filter_mode:
            raise NotImplementedError(
                "LIFE reference integration times require the TargetList "
                "reference observing mode."
            )

        sInds = np.atleast_1d(np.asarray(sInds, dtype=int))

        return TL.int_tmin[sInds].to(u.day).copy()

    def next_target(self, old_sInd, mode):
        """Select an eligible target for a single LIFE detection visit.

        Args:
            old_sInd (int or None):
                Index of the previously observed target.
            mode (dict):
                Detection observing mode.

        Returns:
            tuple:
                Observation DRM dictionary, selected target index,
                science integration time in days, and slew time in days.
                If no target is eligible, the last three values are None.

        Notes:
            Formation maneuver times and fuel costs are not yet modeled.
            Visibility is checked over the allocated exposure interval
            using the existing EXOSIMS keepout map.

            Observations extending beyond the available keepout-map
            samples are conservatively rejected.
        """
        if getattr(self, "_life_scheduling_config", None) is not None:
            return self._next_life_scheduled_target(mode)

        OS = self.OpticalSystem
        TL = self.TargetList
        Obs = self.Observatory
        TK = self.TimeKeeping

        if OS.haveOcculter:
            raise NotImplementedError(
                "LIFE scheduling does not support occulter maneuvers."
            )

        DRM = {}

        overhead = Obs.settlingTime + mode["syst"]["ohTime"]
        multiplier = float(mode["timeMultiplier"])

        if not np.isfinite(multiplier) or multiplier < 1.0:
            raise ValueError("timeMultiplier must be finite and at least one.")

        if not np.isfinite(overhead.to_value(u.day)) or overhead < 0 * u.day:
            raise ValueError("Observation overhead must be finite and nonnegative.")

        exposure_start = TK.currentTimeAbs.copy() + overhead
        exposure_start_norm = TK.currentTimeNorm.copy() + overhead

        sInds = self.revisitFilter(
            self.intTimeFilterInds,
            exposure_start_norm,
        )

        if sInds.size == 0:
            return DRM, None, None, None

        max_int_time = min(TK.get_ObsDetectionMaxIntTime(Obs, mode))

        if max_int_time <= 0 * u.day:
            return DRM, None, None, None

        slewTimes = np.zeros(TL.nStars) * u.day
        intTimes = np.zeros(TL.nStars) * u.day

        startTimes = exposure_start + slewTimes

        intTimes[sInds] = self.calc_targ_intTime(
            sInds,
            startTimes[sInds],
            mode,
        )

        candidate_times = intTimes[sInds]

        valid = (
            np.isfinite(candidate_times.to_value(u.day))
            & (candidate_times > 0 * u.day)
            & (candidate_times <= max_int_time)
            & (candidate_times * multiplier <= OS.intCutoff)
        )

        sInds = sInds[valid]

        if sInds.size == 0:
            return DRM, None, None, None

        start_mjd = startTimes.tai.mjd
        end_mjd = start_mjd.copy()

        end_mjd[sInds] = (startTimes[sInds] + intTimes[sInds] * multiplier).tai.mjd

        ko_times = self.koTimes.tai.mjd
        ko_map = self.koMaps[mode["syst"]["name"]]

        if ko_times.size == 0:
            raise ValueError("LIFE scheduling requires a nonempty keepout map.")

        covered = (start_mjd[sInds] >= ko_times[0]) & (end_mjd[sInds] <= ko_times[-1])

        sInds = sInds[covered]

        if sInds.size == 0:
            return DRM, None, None, None

        sInds = self.keepout_filter(
            sInds,
            start_mjd,
            end_mjd,
            ko_map,
        )

        if sInds.size == 0:
            return DRM, None, None, None

        sInd, waitTime = self.choose_next_target(
            old_sInd,
            sInds,
            slewTimes,
            intTimes[sInds],
        )

        if sInd is None:
            return DRM, None, None, waitTime

        self.starVisits[sInd] += 1
        self.lastObsTimes[sInd] = exposure_start_norm

        return DRM, sInd, intTimes[sInd], waitTime

    def revisitFilter(self, sInds, tmpCurrentTimeNorm):
        """Restrict LIFE scheduling to previously unvisited targets.

        Args:
            sInds (numpy.ndarray):
                Candidate target-star indices, shape (n_candidates,).
            tmpCurrentTimeNorm (astropy.units.Quantity):
                Normalized mission time in days. Unused for single-visit
                scheduling.

        Returns:
            numpy.ndarray:
                Eligible unvisited target-star indices.

        Notes:
            This filter applies to single-visit target selection. Configured
            LinearJ revisit scheduling uses its own cumulative detection
            accounting and native visit limit.
        """
        sInds = np.atleast_1d(np.asarray(sInds, dtype=int))

        return sInds[(self.starVisits[sInds] == 0) & (self.nVisitsMax > 0)]

    def choose_next_target(self, old_sInd, sInds, slewTimes, intTimes):
        """Select the LIFE target with maximum single-visit completeness.

        Args:
            old_sInd (int or None):
                Index of the previous target. Unused by the initial
                single-visit selection policy.
            sInds (numpy.ndarray):
                Eligible target-star indices, shape (n_candidates,).
            slewTimes (astropy.units.Quantity):
                Slew times for all target stars, in days, shape (n_stars,).
            intTimes (astropy.units.Quantity):
                Candidate science integration times in days, shape
                (n_candidates,), aligned with sInds.

        Returns:
            tuple:
                Selected target-star index and its slew time, or
                (None, None) when no candidates are available.

        Notes:
            Candidates must already satisfy visibility, visit and
            observation-time constraints.

            Completeness is evaluated using the independent planning
            population under fixed reference observing conditions.

            Equal probabilities are resolved deterministically using
            the smallest target-star index.
        """
        sInds = np.atleast_1d(np.asarray(sInds, dtype=int))

        if sInds.size == 0:
            return None, None

        mode = next(
            mode for mode in self.OpticalSystem.observingModes if mode["detectionMode"]
        )

        statistics = self.Completeness.get_ppop_detection_statistics(
            intTimes,
            self.TargetList,
            sInds,
            mode,
        )

        probabilities = statistics["probability_at_least_one"]

        best_candidates = sInds[probabilities == np.max(probabilities)]

        sInd = int(np.min(best_candidates))

        return sInd, slewTimes[sInd]

    def observation_detection(self, sInd, intTime, mode):
        """Execute a photon-noise-limited LIFE detection observation.

        Args:
            sInd (int):
                Index of the observed target star.
            intTime (astropy.units.Quantity):
                Positive science integration time.
            mode (dict):
                EXOSIMS detection observing mode.

        Returns:
            tuple:
                Integer detection status per planet, local-zodi
                diagnostic in 1 / arcsec2, exozodi reference intensity
                in photon / (s m2 arcsec2), averaged system parameters,
                per-planet SNR, and false-alarm status.

        Notes:
            Uses deterministic SNR-threshold detection. The scalar
            zodiacal quantities are compatibility diagnostics only.
            Physical noise is calculated from spectral photon rates.

            False alarms are not modeled. Configured LinearJ revisits return
            cumulative SNR and mark only the first threshold crossing.
            Empty planetary systems consume observation time normally
            and return empty per-planet detection arrays.
        """
        TL = self.TargetList
        SU = self.SimulatedUniverse
        TK = self.TimeKeeping
        Obs = self.Observatory
        ZL = self.ZodiacalLight

        if (
            not isinstance(sInd, (int, np.integer))
            or isinstance(sInd, (bool, np.bool_))
            or sInd < 0
            or sInd >= TL.nStars
        ):
            raise ValueError("sInd must identify a valid target star.")

        if not isinstance(intTime, u.Quantity):
            raise TypeError("intTime must have time units.")

        duration = intTime.to_value(u.day)

        if np.ndim(duration) != 0 or not np.isfinite(duration) or duration <= 0:
            raise ValueError("intTime must be finite and positive.")

        if self.ntFlux < 1:
            raise ValueError("ntFlux must be positive.")

        threshold = float(mode["SNR"])

        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Detection SNR must be finite and positive.")

        local_model = mode.get(
            "LIFE_local_zodi_model",
            "mennesson",
        )

        if local_model not in ("mennesson", "darwinsim"):
            raise ValueError(
                "Time-dependent LIFE observations require "
                "Mennesson or Darwinsim local zodiacal light."
            )

        pInds = np.flatnonzero(SU.plan2star == sInd)

        dust_levels = np.asarray(SU.nEZ[pInds], dtype=float)

        if dust_levels.size and (
            not np.all(np.isfinite(dust_levels))
            or np.any(dust_levels < 0)
            or not np.all(dust_levels == dust_levels[0])
        ):
            raise ValueError("Expected one finite, nonnegative system dust level.")

        config = TL._outspec.get("life_reference_observation")

        if config is None:
            raise ValueError("LIFE observation configuration is required.")

        context = TL.life_reference_context(
            TL,
            sInd,
            None,
            None,
            mode,
            TK,
        )

        rotation_angles = u.Quantity(
            reference_rotation_angles(config),
            u.deg,
        )

        multiplier = float(mode["timeMultiplier"])

        if not np.isfinite(multiplier) or multiplier < 1:
            raise ValueError("timeMultiplier must be finite and at least one.")

        overhead = Obs.settlingTime + mode["syst"]["ohTime"]

        if not np.isfinite(overhead.to_value(u.day)) or overhead < 0 * u.day:
            raise ValueError("Observation overhead must be finite and nonnegative.")

        exposure_start = TK.currentTimeNorm.copy() + overhead

        allocated_time = intTime.to(u.day) * multiplier + overhead

        first_midpoint = exposure_start + intTime / (2.0 * self.ntFlux)

        if first_midpoint < self.propagTimes[sInd]:
            raise ValueError("Observation would require backward orbital propagation.")

        # Preserve the conventional EXOSIMS time-allocation interface.
        success = TK.allocate_time(allocated_time, True)

        if not success:
            raise RuntimeError(
                f"Could not allocate LIFE detection time " f"({allocated_time})."
            )

        result = self.get_life_temporal_detection_metrics(
            sInd,
            intTime,
            mode,
            exposure_start=exposure_start,
            rotation_angles=rotation_angles,
            sky_positions=context["sky_positions"],
            pixel_solid_angles=context["pixel_solid_angles"],
            detector_pixels_per_output=context["detector_pixels_per_output"],
            rotation_fractions=context["rotation_fractions"],
        )

        snr = result["snr"]
        detected = (snr >= threshold).astype(int)
        schedule = getattr(self, "_life_scheduling_config", None)
        if schedule is not None and schedule.get("linearj_revisits"):
            if getattr(self, "_life_snr_squared", None) is None:
                self._life_snr_squared = np.zeros(SU.nPlans)
            self._life_last_visit_snr = snr.copy()
            cumulative, new = scheduling.cumulative_detection(
                self._life_snr_squared[pInds], snr**2, threshold
            )
            self._life_snr_squared[pInds] = cumulative
            snr = np.sqrt(cumulative)
            detected = new.astype(int)

        system_params = result["system_params"]

        # Conventional scalar local-zodi diagnostic at the mode's
        # reference wavelength, using the actual selected dust model.
        flux_density = mode["F0"] / mode["deltaLam"]

        fz_samples = []

        for longitude, latitude in zip(
            result["local_zodi_longitudes"],
            result["local_zodi_latitudes"],
        ):
            radiance = ZL.get_local_zodi_spectral_radiance(
                mode["lam"],
                longitude,
                latitude,
                model=local_model,
            )[0]

            fz_samples.append((radiance / flux_density).to(self.fZ_unit))

        fZ = np.mean(u.Quantity(fz_samples))

        # Reference exozodi intensity at 1 AU, not the integrated
        # photon rate of the full thermal disk.
        JEZ = (dust_levels * TL.JEZ0[mode["hex"]][sInd]).to(self.JEZ_unit)

        # Preserve the inherited detection-record structure.
        self.lastDetected[sInd, :] = [
            detected == 1,
            JEZ.flatten(),
            system_params["dMag"],
            system_params["WA"].to_value(u.arcsec),
        ]

        return detected, fZ, JEZ, system_params, snr, False

    def get_life_temporal_detection_metrics(
        self,
        sInd: int,
        intTime: u.Quantity,
        mode: dict,
        *,
        exposure_start: u.Quantity,
        rotation_angles: u.Quantity,
        sky_positions: u.Quantity | None,
        pixel_solid_angles: u.Quantity | None,
        detector_pixels_per_output: float | np.ndarray,
        rotation_fractions: np.ndarray | None = None,
    ) -> dict:
        """Integrate LIFE detection sensitivity over temporal intervals.

        Args:
            sInd (int):
                Index of the observed target star.
            intTime (astropy.units.Quantity):
                Positive total science exposure duration.
            mode (dict):
                EXOSIMS observing-mode configuration.
            exposure_start (astropy.units.Quantity):
                Science exposure start relative to mission start.
                Settling and observation overheads must already be included.
            rotation_angles (astropy.units.Quantity):
                Projected array rotation angles.
            sky_positions (astropy.units.Quantity or None):
                Angular integration grid, shape (n_sky, 2).
            pixel_solid_angles (astropy.units.Quantity or None):
                Integration pixel solid angles in sr.
            detector_pixels_per_output (float or numpy.ndarray):
                Effective detector pixels per channel and output.
            rotation_fractions (numpy.ndarray or None):
                Exposure fractions assigned to array rotations.

        Returns:
            dict:
                Planet indices, combined per-planet SNR, interval SNRs,
                normalized midpoint times, and local-zodi coordinates.

        Notes:
            Updates the observed planetary system and its propagation time.
            Does not allocate mission time or update detection bookkeeping.

            Independent photon-noise-limited intervals are combined in
            quadrature using their individual matched-filter SNRs.
        """
        TL = self.TargetList
        SU = self.SimulatedUniverse
        TK = self.TimeKeeping
        ZL = self.ZodiacalLight
        Obs = self.Observatory
        OS = self.OpticalSystem

        if (
            not isinstance(sInd, (int, np.integer))
            or isinstance(sInd, (bool, np.bool_))
            or sInd < 0
            or sInd >= TL.nStars
        ):
            raise ValueError("sInd must identify a valid target star.")

        if not isinstance(intTime, u.Quantity):
            raise TypeError("intTime must have time units.")

        if not isinstance(exposure_start, u.Quantity):
            raise TypeError("exposure_start must have time units.")

        duration = intTime.to_value(u.day)
        start = exposure_start.to_value(u.day)

        if np.ndim(duration) != 0 or not np.isfinite(duration) or duration <= 0:
            raise ValueError("intTime must be finite and positive.")

        if np.ndim(start) != 0 or not np.isfinite(start) or start < 0:
            raise ValueError("exposure_start must be finite and nonnegative.")

        if self.ntFlux < 1:
            raise ValueError("ntFlux must be positive.")

        if exposure_start + intTime > TK.missionLife:
            raise ValueError("Exposure exceeds mission lifetime.")

        if mode.get("LIFE_local_zodi_model", "mennesson") == "jwst":
            raise ValueError(
                "The static JWST local-zodi model does not support "
                "time-dependent observations."
            )

        pInds = np.flatnonzero(SU.plan2star == sInd)

        wavelengths, bin_widths = OS.get_spectral_bins_from_mode(mode)

        dt = intTime.to(u.day) / self.ntFlux

        midpoint_times = exposure_start.to(u.day) + (np.arange(self.ntFlux) + 0.5) * dt

        if midpoint_times[0] < self.propagTimes[sInd]:
            raise ValueError("Exposure would require backward orbital propagation.")

        interval_snr = np.zeros((self.ntFlux, pInds.size))
        system_params = []

        longitudes = np.zeros(self.ntFlux) * u.deg
        latitudes = np.zeros(self.ntFlux) * u.deg

        for k, midpoint in enumerate(midpoint_times):
            absolute_time = TK.missionStart + midpoint

            longitude, latitude = ZL.get_life_local_zodi_coordinates(
                Obs,
                TL,
                sInd,
                absolute_time,
            )

            if pInds.size:
                SU.propag_system(
                    sInd,
                    midpoint - self.propagTimes[sInd],
                )

                self.propagTimes[sInd] = midpoint

                result = self.get_life_target_detection_metrics(
                    sInd=sInd,
                    wavelengths=wavelengths,
                    bin_widths=bin_widths,
                    sky_positions=sky_positions,
                    pixel_solid_angles=pixel_solid_angles,
                    rotation_angles=rotation_angles,
                    mode=mode,
                    local_zodi_longitude=longitude,
                    local_zodi_latitude=latitude,
                    integration_time=dt,
                    detector_pixels_per_output=detector_pixels_per_output,
                    rotation_fractions=rotation_fractions,
                )

                interval_snr[k] = result["snr"]

            system_params.append(SU.dump_system_params(sInd))

            longitudes[k] = longitude
            latitudes[k] = latitude

        averaged_params = {
            key: sum(params[key] for params in system_params) / self.ntFlux
            for key in system_params[0]
        }

        return {
            "planet_indices": pInds,
            "system_params": averaged_params,
            "snr": np.sqrt(np.sum(interval_snr**2, axis=0)),
            "interval_snr": interval_snr,
            "midpoint_times": midpoint_times,
            "local_zodi_longitudes": longitudes,
            "local_zodi_latitudes": latitudes,
        }

    def get_life_target_detection_metrics(
        self,
        *,
        sInd: int,
        wavelengths: u.Quantity,
        bin_widths: u.Quantity,
        sky_positions: u.Quantity,
        pixel_solid_angles: u.Quantity,
        rotation_angles: u.Quantity,
        mode: dict,
        local_zodi_longitude: u.Quantity,
        local_zodi_latitude: u.Quantity,
        integration_time: u.Quantity,
        detector_pixels_per_output: float | np.ndarray,
        nEZ: float | None = None,
        nulling_baseline: u.Quantity | None = None,
        rotation_fractions: np.ndarray | None = None,
        snr_threshold: float | None = None,
    ) -> dict:
        """Calculate detection metrics from the physical simulated universe.

        Stellar and planetary properties are obtained directly from
        TargetList and SimulatedUniverse.

        The observing geometry and instrument configuration are supplied
        by the caller. All planets around the selected star are included
        in the photon-noise calculation.

        Args:
            sInd (int):
                Index of the target star.
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            bin_widths (astropy.units.Quantity):
                Positive spectral-bin widths in length units.
            sky_positions (astropy.units.Quantity):
                Angular integration grid, shape (n_sky, 2).
            pixel_solid_angles (astropy.units.Quantity):
                Solid angles of grid pixels in sr.
            rotation_angles (astropy.units.Quantity):
                Projected array rotation angles.
            mode (dict):
                EXOSIMS observing-mode configuration.
            local_zodi_longitude (astropy.units.Quantity):
                Solar-relative target longitude.
            local_zodi_latitude (astropy.units.Quantity):
                Target ecliptic latitude.
            integration_time (astropy.units.Quantity):
                Total observation duration.
            detector_pixels_per_output (float or numpy.ndarray):
                Effective detector pixels per spectral channel and output.
            nEZ (float or None):
                Dust level in zodis; if None, use an unambiguous simulated system level.
            nulling_baseline (astropy.units.Quantity or None):
                Observation nulling baseline, or the configured default.
            rotation_fractions (numpy.ndarray or None):
                Fractions of total exposure assigned to rotations; None uses equal
                fractions.
            snr_threshold (float or None):
                Required detection SNR, or mode SNR when None.

        Returns:
            dict:
                Physical photon and noise rates, per-planet SNR, required integration
                time and planet indices.
        """
        TL = self.TargetList
        SU = self.SimulatedUniverse

        if (
            not isinstance(sInd, (int, np.integer))
            or isinstance(sInd, (bool, np.bool_))
            or sInd < 0
            or sInd >= len(TL.dist)
        ):
            raise ValueError("sInd must identify a valid target star.")

        pInds = np.flatnonzero(SU.plan2star == sInd)

        if pInds.size == 0:
            raise ValueError("Selected target contains no planets.")

        planet_positions = SU.planet_sky_positions[pInds]

        planet_spectra = SU.get_planet_spectra(
            wavelengths,
            pInds=pInds,
        )

        stellar_radius = TL.diameter[sInd] / 2

        stellar_spectrum = TL.blackbody_photon_flux_density(
            wavelengths,
            TL.Teff[sInd],
            TL.radius[sInd],
            TL.dist[sInd],
        )[0].to(u.photon / (u.s * u.m**2 * u.um))

        # Explicit caller baselines retain precedence. Otherwise use the
        # same opt-in target baseline as the completeness/reference provider.
        if nulling_baseline is None and isinstance(
            getattr(TL, "_life_target_baseline_config", None), dict
        ):
            nulling_baseline = TL.life_nulling_baseline_for_target(sInd)

        result = self.get_life_detection_metrics(
            sInd=sInd,
            wavelengths=wavelengths,
            bin_widths=bin_widths,
            planet_sky_positions=planet_positions,
            planet_spectral_fluxes=planet_spectra,
            stellar_angular_radius=stellar_radius,
            stellar_spectral_flux=stellar_spectrum,
            sky_positions=sky_positions,
            pixel_solid_angles=pixel_solid_angles,
            rotation_angles=rotation_angles,
            mode=mode,
            local_zodi_longitude=local_zodi_longitude,
            local_zodi_latitude=local_zodi_latitude,
            integration_time=integration_time,
            detector_pixels_per_output=detector_pixels_per_output,
            nEZ=nEZ,
            nulling_baseline=nulling_baseline,
            rotation_fractions=rotation_fractions,
            snr_threshold=snr_threshold,
        )

        result["planet_indices"] = pInds

        return result

    def get_life_detection_metrics(
        self,
        *,
        sInd: int,
        wavelengths: u.Quantity,
        bin_widths: u.Quantity,
        planet_sky_positions: u.Quantity,
        planet_spectral_fluxes: u.Quantity,
        stellar_angular_radius: u.Quantity,
        stellar_spectral_flux: u.Quantity,
        sky_positions: u.Quantity,
        pixel_solid_angles: u.Quantity,
        rotation_angles: u.Quantity,
        mode: dict,
        local_zodi_longitude: u.Quantity,
        local_zodi_latitude: u.Quantity,
        integration_time: u.Quantity,
        detector_pixels_per_output: float | np.ndarray,
        nEZ: float | None = None,
        nulling_baseline: u.Quantity | None = None,
        rotation_fractions: np.ndarray | None = None,
        snr_threshold: float | None = None,
    ) -> dict:
        """Assemble LIFE detection SNR and integration times for one star.

        Planet spectra have shape (n_planets, n_wavelengths) and units
        photon/(s m2 um); planet sky offsets have shape (n_planets, 2).
        All spectra are flux densities at the observer, not surface fluxes.
        The supplied total integration time is distributed over rotations.
        Other planets contribute photon noise to each candidate detection.
        This method does not generate spectra or propagate orbits.

        Args:
            sInd (int):
                Index of the target star.
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            bin_widths (astropy.units.Quantity):
                Positive spectral-bin widths in length units.
            planet_sky_positions (astropy.units.Quantity):
                Planet angular offsets, shape (n_planets, 2).
            planet_spectral_fluxes (astropy.units.Quantity):
                Planet photon flux densities, shape (n_planets, n_wavelengths), in
                photon / (s m2 um).
            stellar_angular_radius (astropy.units.Quantity):
                Apparent angular radius of the star.
            stellar_spectral_flux (astropy.units.Quantity):
                Stellar photon flux density per wavelength in photon / (s m2 um).
            sky_positions (astropy.units.Quantity):
                Angular integration grid, shape (n_sky, 2).
            pixel_solid_angles (astropy.units.Quantity):
                Solid angles of grid pixels in sr.
            rotation_angles (astropy.units.Quantity):
                Projected array rotation angles.
            mode (dict):
                EXOSIMS observing-mode configuration.
            local_zodi_longitude (astropy.units.Quantity):
                Solar-relative target longitude.
            local_zodi_latitude (astropy.units.Quantity):
                Target ecliptic latitude.
            integration_time (astropy.units.Quantity):
                Total observation duration.
            detector_pixels_per_output (float or numpy.ndarray):
                Effective detector pixels per spectral channel and output.
            nEZ (float or None):
                Dust level in zodis; if None, use an unambiguous simulated system level.
            nulling_baseline (astropy.units.Quantity or None):
                Observation nulling baseline, or the configured default.
            rotation_fractions (numpy.ndarray or None):
                Fractions of total exposure assigned to rotations; None uses equal
                fractions.
            snr_threshold (float or None):
                Required detection SNR, or mode SNR when None.

        Returns:
            dict:
                Left/right planet, stellar and background rates, detector rates,
                spectral signal and variance rates, per-planet SNR and required
                integration times.
        """
        collector_positions = self.Observatory.get_collector_positions(
            rotation_angles,
            nulling_baseline=nulling_baseline,
        )

        zodiacal_rates = self.get_life_zodiacal_rates(
            sInd=sInd,
            wavelengths=wavelengths,
            bin_widths=bin_widths,
            sky_positions=sky_positions,
            pixel_solid_angles=pixel_solid_angles,
            rotation_angles=rotation_angles,
            mode=mode,
            local_zodi_longitude=local_zodi_longitude,
            local_zodi_latitude=local_zodi_latitude,
            nEZ=nEZ,
            nulling_baseline=nulling_baseline,
        )

        return self.OpticalSystem.get_life_detection_metrics(
            collector_positions=collector_positions,
            wavelengths=wavelengths,
            bin_widths=bin_widths,
            planet_sky_positions=planet_sky_positions,
            planet_spectral_fluxes=planet_spectral_fluxes,
            stellar_angular_radius=stellar_angular_radius,
            stellar_spectral_flux=stellar_spectral_flux,
            zodiacal_rates=zodiacal_rates,
            mode=mode,
            integration_time=integration_time,
            detector_pixels_per_output=detector_pixels_per_output,
            rotation_fractions=rotation_fractions,
            snr_threshold=snr_threshold,
        )
