"""Import Kammerer-Quanz P-Pop planetary-system snapshots."""

from copy import copy, deepcopy
from pathlib import Path

import astropy.units as u
from astropy.constants import G
from keplertools.keplerSTM import planSys
from EXOSIMS.util.eccanom import eccanom
import numpy as np

from EXOSIMS.PlanetPopulation.LIFEPlanetPopulation import (
    LIFEPlanetPopulation,
    ppop_sky_positions,
)
from EXOSIMS.Prototypes.SimulatedUniverse import SimulatedUniverse

_LIFE_ARCHIVE_FIELDS = (
    "Abond",
    "AgeomMIR",
    "Tp",
    "ppop_nu",
    "ppop_r_orbit",
    "ppop_ang_sep",
    "ppop_nstar",
    "ppop_star_name",
)


class LIFESimulatedUniverse(SimulatedUniverse):
    """Load fixed P-Pop planetary systems into EXOSIMS.

    Supports catalog-only initialization and full LIFE mission execution.
    Planet properties are imported from P-Pop without independent resampling.

    Inherited constructor options and attributes are documented in the parent class.

    Args:
        fixedPlanPerStar (int or None):
            Inherited fixed multiplicity option; unsupported for fixed P-Pop
            systems.
        Min (float or None):
            Inherited minimum mean-anomaly option; unsupported for fixed P-Pop
            systems.
        cachedir (str or None):
            Optional cache directory; None selects the EXOSIMS default.
        lucky_planets (bool):
            Inherited lucky-planet configuration.
        commonSystemPlane (bool):
            Inherited common-plane resampling option; unsupported for P-Pop.
        commonSystemPlaneParams (list):
            Parameters of the inherited common-plane model.
        commonSystemnEZ (bool):
            Inherited common system dust-level configuration.
        fixed_nEZ_val (float or None):
            Inherited fixed dust-level override; unsupported for P-Pop.
        ppop_catalog (str or pathlib.Path):
            Original P-Pop catalog, passed through specs.
        ppop_universe_id (int):
            Zero-based universe identifier, passed through specs.
        ppop_total_universes (int or None):
            Total generated universe count, passed through specs.
        **specs (dict):
            Configuration passed to the inherited EXOSIMS module.

    Attributes:
        plan2star (numpy.ndarray):
            TargetList index of each planet host.
        nPlans (int):
            Number of planets.
        sInds (numpy.ndarray):
            Unique host star indices.
        a (astropy.units.Quantity):
            Semi-major axes.
        e (numpy.ndarray):
            Eccentricities.
        I (astropy.units.Quantity):
            Inclinations.
        O (astropy.units.Quantity):
            Ascending-node longitudes.
        w (astropy.units.Quantity):
            Arguments of periapsis.
        Rp (astropy.units.Quantity):
            Planet radii.
        Mp (astropy.units.Quantity):
            Planet masses.
        p (numpy.ndarray):
            Visible geometric albedos.
        nEZ (numpy.ndarray):
            Exozodiacal dust levels in zodis.
        Abond (numpy.ndarray):
            Bond albedos.
        AgeomMIR (numpy.ndarray):
            Mid-infrared geometric albedos.
        Tp (astropy.units.Quantity):
            Catalog planet temperatures.
        nu (astropy.units.Quantity):
            True anomalies.
        ppop_r_orbit (astropy.units.Quantity):
            Original P-Pop orbital radii.
        ppop_ang_sep (astropy.units.Quantity):
            Original angular separations.
        ppop_nstar (numpy.ndarray):
            Original host indices.
        ppop_star_name (numpy.ndarray):
            Original host names.
        phiIndex (numpy.ndarray):
            Empty phase-function index array.
        M0 (astropy.units.Quantity):
            Initial mean anomalies.
        AU_div_day (astropy.units.UnitBase):
            Velocity unit.
        AU3_div_day2 (astropy.units.UnitBase):
            Gravitational-parameter unit.
        mu_AU3_div_day2 (numpy.ndarray):
            Numerical gravitational parameters in AU3/day2.
        r (astropy.units.Quantity):
            Planet position vectors.
        v (astropy.units.Quantity):
            Planet velocity vectors.
        d (astropy.units.Quantity):
            Planet-star distances.
        s (astropy.units.Quantity):
            Projected physical separations.
        WA (astropy.units.Quantity):
            Angular working separations.
        planet_sky_positions (astropy.units.Quantity):
            Two-dimensional sky offsets in radians.
        dMag (numpy.ndarray):
            Unavailable reflected-light contrasts, initialized to NaN.
        phi (numpy.ndarray):
            Unavailable reflected-light phase functions, initialized to NaN.
    """

    _modtype = "SimulatedUniverse"

    @staticmethod
    def load_ppop_universe(catalog_path, universe_id, total_universes=None):
        """Read one P-Pop universe through the shared population reader.

        Args:
            catalog_path (str or pathlib.Path):
                Original P-Pop text catalog.
            universe_id (int):
                Zero-based P-Pop universe identifier.
            total_universes (int or None):
                Explicit total universe count, including empty universes.

        Returns:
            dict:
                Original planetary properties with Astropy units and
                reconstructed angular sky positions.
        """
        return LIFEPlanetPopulation.load_ppop_universe(
            catalog_path,
            universe_id,
            total_universes=total_universes,
        )

    @staticmethod
    def _orbital_basis(inclination, ascending_node, periapsis):
        """Return the inertial periapsis and transverse unit vectors.

        Args:
            inclination (numpy.ndarray):
                Orbital inclination angles in radians.
            ascending_node (numpy.ndarray):
                Ascending-node angles in radians.
            periapsis (numpy.ndarray):
                Arguments of periapsis in radians.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]:
                Periapsis and transverse unit-vector arrays, each shape (n_planets, 3).
        """
        ci, si = np.cos(inclination), np.sin(inclination)
        co, so = np.cos(ascending_node), np.sin(ascending_node)
        cw, sw = np.cos(periapsis), np.sin(periapsis)

        p = np.column_stack((co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si))
        q = np.column_stack((-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si))
        return p, q

    def gen_physical_properties(self, **specs):
        """Populate EXOSIMS planet attributes from one fixed P-Pop universe.

        Args:
            **specs (dict):
                P-Pop catalog path, universe identifier, optional total universe count
                and EXOSIMS settings.
        """
        path = specs.get("ppop_catalog")
        uid = specs.get("ppop_universe_id")

        if path is None or uid is None:
            raise ValueError("ppop_catalog and ppop_universe_id are required.")

        if (
            self.Min is not None
            or self.commonSystemPlane
            or self.fixedPlanPerStar is not None
            or self.fixed_nEZ_val is not None
        ):
            raise ValueError(
                "P-Pop planets cannot be combined with resampling options."
            )

        population = getattr(self, "PlanetPopulation", None)
        total_universes = specs.get("ppop_total_universes")

        if isinstance(population, LIFEPlanetPopulation):
            matches_identifier = path == getattr(
                population, "_ppop_catalog_identifier", None
            )
            matches_path = (
                str(Path(path).expanduser().resolve()) == population.ppop_catalog
            )
            if not matches_identifier and not matches_path:
                raise ValueError(
                    "SimulatedUniverse and PlanetPopulation catalogs disagree."
                )

            if (
                total_universes is not None
                and total_universes != population.ppop_total_universes
            ):
                raise ValueError(
                    "SimulatedUniverse and PlanetPopulation universe counts disagree."
                )

            path = population.ppop_catalog
            total_universes = population.ppop_total_universes
            data = population.get_ppop_universe(uid)
        else:
            data = self.load_ppop_universe(
                path,
                uid,
                total_universes=total_universes,
            )

        # Map P-Pop stars by identifier rather than assuming original
        # Nstar indices survived EXOSIMS TargetList filtering.
        TL = self.TargetList
        catalog = getattr(TL, "StarCatalog", TL)

        target_names = ["".join(str(name).split()).casefold() for name in TL.Name]

        catalog_names = ["".join(str(name).split()).casefold() for name in catalog.Name]

        if len(set(target_names)) != len(target_names):
            raise ValueError("TargetList contains ambiguous normalized star names.")

        if len(set(catalog_names)) != len(catalog_names):
            raise ValueError("StarCatalog contains ambiguous normalized star names.")

        lookup = {name: index for index, name in enumerate(target_names)}

        catalog_lookup = {name: index for index, name in enumerate(catalog_names)}

        source_to_name = {}
        name_to_source = {}
        catalog_indices = []
        indices = []
        retained_rows = []

        for row, (source, name) in enumerate(zip(data["Nstar"], data["name"])):
            key = "".join(str(name).split()).casefold()
            source = int(source)

            if source in source_to_name and source_to_name[source] != key:
                raise ValueError("One P-Pop star index maps to multiple names.")
            if key in name_to_source and name_to_source[key] != source:
                raise ValueError("One P-Pop star name maps to multiple indices.")

            source_to_name[source] = key
            name_to_source[key] = source

            if key not in catalog_lookup:
                raise ValueError(
                    f"P-Pop host star {name!r} is absent from TargetList "
                    "and original StarCatalog."
                )

            catalog_indices.append(catalog_lookup[key])

            # Exclude planets around verified stars removed by target filtering.
            if key not in lookup:
                continue

            retained_rows.append(row)
            indices.append(lookup[key])

        catalog_indices = np.asarray(catalog_indices, dtype=int)

        # Validate every original host, including filtered-out stars.
        if not np.allclose(
            data["star_distance"].to_value(u.pc),
            catalog.dist[catalog_indices].to_value(u.pc),
            rtol=1e-4,
            atol=1e-4,
        ):
            raise ValueError("P-Pop and StarCatalog stellar distances disagree.")

        retained_rows = np.asarray(retained_rows, dtype=int)

        # Apply the same selection to every planetary property.
        data = {
            name: values if name == "universe_id" else values[retained_rows]
            for name, values in data.items()
        }

        self.plan2star = np.asarray(indices, dtype=int)

        if self.plan2star.size:
            catalog_dist = data["star_distance"].to_value(u.pc)
            target_dist = TL.dist[self.plan2star].to_value(u.pc)

            if not np.allclose(
                catalog_dist,
                target_dist,
                rtol=1e-4,
                atol=1e-4,
            ):
                raise ValueError("P-Pop and TargetList stellar distances disagree.")

        # EXOSIMS planetary population attributes.
        self.nPlans = len(self.plan2star)
        self.sInds = np.unique(self.plan2star)

        self.a = data["a"].copy()
        self.e = data["e"].copy()
        self.I = data["I"].copy()
        self.O = data["O"].copy()
        self.w = data["w"].copy()
        self.Rp = data["Rp"].copy()
        self.Mp = data["Mp"].copy()

        # The conventional p attribute is visible geometric albedo.
        # It must not be used as the planet's thermal Bond albedo.
        self.p = data["p"].copy()
        self.nEZ = data["nEZ"].copy()

        # Additional LIFE-relevant properties from P-Pop.
        self.Abond = data["Abond"].copy()
        self.AgeomMIR = data["AgeomMIR"].copy()
        self.Tp = data["Tp"].copy()
        self.nu = data["nu"].copy()

        # Preserve source quantities for traceability.
        self.ppop_nu = data["nu"].copy()
        self.ppop_r_orbit = data["r_orbit"].copy()
        self.ppop_ang_sep = data["AngSep"].copy()
        self.ppop_nstar = data["Nstar"].copy()
        self.ppop_star_name = data["name"].copy()

        self.phiIndex = np.array([], dtype=int)

        # Convert P-Pop true anomaly to EXOSIMS initial mean anomaly.
        nu = self.nu.to_value(u.rad)
        eccentric_anomaly = np.arctan2(
            np.sqrt(1.0 - self.e**2) * np.sin(nu),
            self.e + np.cos(nu),
        )
        self.M0 = (
            np.mod(
                eccentric_anomaly - self.e * np.sin(eccentric_anomaly),
                2 * np.pi,
            )
            * u.rad
        )

        self._outspec["ppop_catalog"] = str(Path(path).expanduser().resolve())
        self._outspec["ppop_universe_id"] = int(uid)
        self._outspec["ppop_total_universes"] = total_universes

        for name in (
            "Abond",
            "AgeomMIR",
            "Tp",
            "nu",
            "ppop_nu",
            "ppop_r_orbit",
            "ppop_nstar",
            "ppop_star_name",
            "ppop_ang_sep",
            "planet_sky_positions",
        ):
            if name not in self.planet_atts:
                self.planet_atts.append(name)

    def dump_systems(self):
        """Archive initial planetary properties and catalog provenance.

        Returns:
            dict:
                EXOSIMS planetary properties extended with LIFE thermal
                parameters, initial orbital geometry and catalog metadata.

        Notes:
            Returned arrays are independent copies. The archive describes
            the initial planetary configuration, not the propagated state.
        """
        systems = super().dump_systems()

        for name in _LIFE_ARCHIVE_FIELDS:
            systems[name] = getattr(self, name)

        systems.update(
            ppop_catalog=self._outspec["ppop_catalog"],
            ppop_catalog_sha256=self.PlanetPopulation.ppop_sha256,
            ppop_universe_id=self._outspec["ppop_universe_id"],
            ppop_total_universes=self.PlanetPopulation.ppop_total_universes,
            target_names=self.TargetList.Name,
            target_masses=self.TargetList.MsTrue,
            target_distances=self.TargetList.dist,
        )

        return deepcopy(systems)

    def load_systems(self, systems):
        """Restore initial planetary properties from a LIFE archive.

        Args:
            systems (dict):
                Dictionary generated by dump_systems.

        Notes:
            The configured planetary catalog and TargetList must match
            the archived provenance. Mission time and survey storage
            are not restored by this method.
        """
        if not isinstance(systems, dict):
            raise TypeError("systems must be a dictionary.")

        snapshot = deepcopy(systems)

        quantity_fields = {
            "a": u.AU,
            "I": u.rad,
            "O": u.rad,
            "w": u.rad,
            "M0": u.rad,
            "Mp": u.earthMass,
            "Rp": u.earthRad,
            "Tp": u.K,
            "ppop_nu": u.rad,
            "ppop_r_orbit": u.AU,
            "ppop_ang_sep": u.arcsec,
        }

        numeric_fields = (
            "e",
            "p",
            "nEZ",
            "Abond",
            "AgeomMIR",
        )

        required = set(quantity_fields).union(
            numeric_fields,
            _LIFE_ARCHIVE_FIELDS,
            (
                "mu",
                "plan2star",
                "star",
                "ppop_catalog",
                "ppop_catalog_sha256",
                "ppop_universe_id",
                "ppop_total_universes",
                "target_names",
                "target_masses",
                "target_distances",
            ),
        )

        missing = required.difference(snapshot)

        if missing:
            raise ValueError(f"Missing LIFE archive fields: {sorted(missing)}")

        if "systemInclination" in snapshot or "systemOmega" in snapshot:
            raise ValueError("LIFE archives do not support common-plane overrides.")

        population = self.PlanetPopulation
        tl = self.TargetList

        if (
            snapshot["ppop_catalog_sha256"] != population.ppop_sha256
            or snapshot["ppop_total_universes"] != population.ppop_total_universes
        ):
            raise ValueError("LIFE archive catalog provenance disagrees.")

        universe_id = snapshot["ppop_universe_id"]

        if (
            isinstance(universe_id, (bool, np.bool_))
            or not isinstance(universe_id, (int, np.integer))
            or not 0 <= universe_id < population.ppop_total_universes
        ):
            raise ValueError("Invalid LIFE archive universe ID.")

        if not np.array_equal(snapshot["target_names"], tl.Name):
            raise ValueError("LIFE archive TargetList names disagree.")

        for name, expected in (
            ("target_masses", tl.MsTrue),
            ("target_distances", tl.dist),
        ):
            values = snapshot[name]

            if not isinstance(values, u.Quantity):
                raise ValueError(f"Invalid LIFE archive field: {name}.")

            if not values.unit.is_equivalent(expected.unit):
                raise ValueError(f"Invalid LIFE archive units: {name}.")

            if not np.array_equal(
                values.to_value(expected.unit),
                expected.value,
            ):
                raise ValueError(f"LIFE archive TargetList {name} disagrees.")

        mapping = np.asarray(snapshot["plan2star"])

        if (
            mapping.ndim != 1
            or not np.issubdtype(mapping.dtype, np.integer)
            or np.any((mapping < 0) | (mapping >= len(tl.Name)))
        ):
            raise ValueError("Invalid LIFE archive planet-to-star mapping.")

        n = mapping.size

        if not np.array_equal(snapshot["star"], tl.Name[mapping]):
            raise ValueError("LIFE archive stellar mapping disagrees.")

        source_ids = np.asarray(snapshot["ppop_nstar"])
        source_names = np.asarray(snapshot["ppop_star_name"])

        if (
            source_ids.shape != (n,)
            or source_names.shape != (n,)
            or not np.issubdtype(source_ids.dtype, np.integer)
            or np.any((source_ids < 0) | (source_ids >= population.ppop_nstars))
        ):
            raise ValueError("Invalid LIFE archive P-Pop stellar mapping.")

        for source_id, source_name, target_name in zip(
            source_ids,
            source_names,
            tl.Name[mapping],
        ):
            if (
                population.get_ppop_star_id(source_name) != source_id
                or population.get_ppop_star_id(target_name) != source_id
            ):
                raise ValueError("LIFE archive P-Pop stellar mapping disagrees.")

        for name, unit in quantity_fields.items():
            values = snapshot[name]

            if (
                not isinstance(values, u.Quantity)
                or not values.unit.is_equivalent(unit)
                or values.shape != (n,)
                or not np.all(np.isfinite(values.value))
            ):
                raise ValueError(f"Invalid LIFE archive field: {name}.")

        for name in numeric_fields:
            values = np.asarray(snapshot[name])

            if (
                values.shape != (n,)
                or not np.issubdtype(values.dtype, np.number)
                or not np.all(np.isfinite(values))
            ):
                raise ValueError(f"Invalid LIFE archive field: {name}.")

            snapshot[name] = values

        for name in ("a", "Mp", "Rp", "Tp", "ppop_r_orbit"):
            if np.any(snapshot[name].value <= 0):
                raise ValueError(f"Nonphysical LIFE archive field: {name}.")

        if np.any((snapshot["e"] < 0) | (snapshot["e"] >= 1)):
            raise ValueError("Nonphysical LIFE archive eccentricities.")

        if np.any(snapshot["nEZ"] < 0) or np.any(snapshot["ppop_ang_sep"].value < 0):
            raise ValueError("Nonphysical LIFE archive geometry or dust.")

        for name in ("p", "Abond", "AgeomMIR"):
            if np.any((snapshot[name] < 0) | (snapshot[name] > 1)):
                raise ValueError(f"Nonphysical LIFE archive field: {name}.")

        snapshot["plan2star"] = mapping
        snapshot["ppop_nstar"] = source_ids
        snapshot["ppop_star_name"] = source_names

        # Validate and initialize a temporary orbital state before
        # replacing the active planetary properties.
        restored = copy(self)
        restored._outspec = dict(self._outspec)
        restored.nPlans = n
        restored.sInds = np.unique(mapping)
        restored.phiIndex = np.array([], dtype=int)

        for name in _LIFE_ARCHIVE_FIELDS:
            setattr(restored, name, snapshot[name])

        super(LIFESimulatedUniverse, restored).load_systems(snapshot)

        restored._outspec["ppop_universe_id"] = int(universe_id)

        self.__dict__.update(restored.__dict__)

    def select_ppop_universe(self, universe_id):
        """Load and initialize an existing P-Pop realization.

        Args:
            universe_id (int):
                Zero-based identifier in the existing mission catalog.

        Notes:
            The TargetList and independent completeness population
            remain unchanged. Survey storage must be reset before
            executing another mission.
        """
        specs = dict(self._outspec)
        specs["ppop_universe_id"] = universe_id

        self.gen_physical_properties(**specs)
        self.init_systems()

    def get_planet_spectra(self, wavelengths, pInds=None):
        """Return thermal photon spectra for selected planets.

        Args:
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            pInds (array-like or int or None):
                Planet indices; None selects all planets.

        Returns:
            astropy.units.Quantity:
                Photon flux densities, shape (n_planets, n_wavelengths), in photon / (s
                m2 um).
        """
        if pInds is None:
            pInds = np.arange(self.nPlans, dtype=int)
        else:
            pInds = np.atleast_1d(pInds)

            if pInds.ndim != 1:
                raise ValueError("Planet indices must be one-dimensional.")

            if pInds.size == 0:
                pInds = np.empty(0, dtype=int)

            if not np.issubdtype(pInds.dtype, np.integer):
                raise TypeError("Planet indices must be integers.")

            if np.any((pInds < 0) | (pInds >= self.nPlans)):
                raise IndexError("Planet index outside simulated universe.")

        distances = self.TargetList.dist[self.plan2star[pInds]]

        return self.PlanetPhysicalModel.get_thermal_spectrum(
            wavelengths=wavelengths,
            temperatures=self.Tp[pInds],
            radii=self.Rp[pInds],
            distances=distances,
        )

    def _update_life_geometry(self, pinds):
        """Refresh orbital geometry without reflected-light photometry.

        Args:
            pinds (array-like):
                Planet indices whose geometric properties are refreshed.
        """
        if not len(pinds):
            return

        r = self.r[pinds].to_value(u.AU)

        self.d[pinds] = np.linalg.norm(r, axis=1) * u.AU
        self.s[pinds] = np.linalg.norm(r[:, :2], axis=1) * u.AU

        ratio = self.r[pinds, :2] / self.TargetList.dist[self.plan2star[pinds], None]
        self.planet_sky_positions[pinds] = ratio.decompose().value * u.rad

        projected_ratio = (
            (self.s[pinds] / self.TargetList.dist[self.plan2star[pinds]])
            .decompose()
            .value
        )

        self.WA[pinds] = (np.arctan(projected_ratio) * u.rad).to(u.arcsec)

        p, q = self._orbital_basis(
            self.I[pinds].to_value(u.rad),
            self.O[pinds].to_value(u.rad),
            self.w[pinds].to_value(u.rad),
        )

        self.nu[pinds] = (
            np.mod(
                np.arctan2(
                    np.sum(r * q, axis=1),
                    np.sum(r * p, axis=1),
                ),
                2 * np.pi,
            )
            * u.rad
        )

    def init_systems(self):
        """Initialize 3D position and velocity from the P-Pop snapshot."""
        n = self.nPlans
        self.AU_div_day = u.AU / u.day
        self.AU3_div_day2 = u.AU**3 / u.day**2

        mu = G * (self.Mp + self.TargetList.MsTrue[self.plan2star])
        self.mu_AU3_div_day2 = mu.to_value(self.AU3_div_day2)

        self.nu = self.ppop_nu.copy()
        nu = self.nu.to_value(u.rad)

        p, q = self._orbital_basis(
            self.I.to_value(u.rad),
            self.O.to_value(u.rad),
            self.w.to_value(u.rad),
        )

        direction = np.cos(nu)[:, None] * p + np.sin(nu)[:, None] * q

        # Preserve P-Pop's original, rounded orbital radius.
        self.r = self.ppop_r_orbit[:, None] * direction

        speed = (mu / (self.a * (1 - self.e**2))) ** 0.5

        self.v = (
            speed[:, None]
            * (-np.sin(nu)[:, None] * p + (self.e + np.cos(nu))[:, None] * q)
        ).to(self.AU_div_day)

        self.d = np.zeros(n) * u.AU
        self.s = np.zeros(n) * u.AU
        self.WA = np.zeros(n) * u.arcsec
        self.planet_sky_positions = np.zeros((n, 2)) * u.rad

        # Reflected-light quantities are deliberately unavailable.
        self.dMag = np.full(n, np.nan)
        self.phi = np.full(n, np.nan)

        self._update_life_geometry(np.arange(n))

        if not np.allclose(
            self.WA.to_value(u.arcsec),
            self.ppop_ang_sep.to_value(u.arcsec),
            atol=3e-5,
            rtol=0.0,
        ):
            raise ValueError(
                "Reconstructed orbital geometry disagrees with " "P-Pop AngSep."
            )

    def propag_system(self, sInd, dt):
        """Propagate one planetary system using EXOSIMS's Kepler integrator.

        Args:
            sInd (int):
                Index of the target star.
            dt (astropy.units.Quantity):
                Elapsed orbital-propagation time.
        """
        if not isinstance(sInd, (int, np.integer)) or isinstance(
            sInd, (bool, np.bool_)
        ):
            raise TypeError("sInd must be a scalar star index.")

        if sInd < 0 or sInd >= len(self.TargetList.Name):
            raise ValueError("sInd is outside TargetList.")

        if not isinstance(dt, u.Quantity):
            raise TypeError("dt must have time units.")

        days = np.asarray(dt.to_value(u.day), dtype=float)

        if days.shape == (1,):
            days = days[0]

        if days.ndim != 0 or not np.isfinite(days) or days < 0:
            raise ValueError("dt must be finite and nonnegative.")

        pinds = np.flatnonzero(self.plan2star == sInd)

        if len(pinds) == 0 or days == 0:
            return

        state = np.column_stack(
            (
                self.r[pinds].to_value(u.AU),
                self.v[pinds].to_value(self.AU_div_day),
            )
        ).ravel()

        mu = self.mu_AU3_div_day2[pinds]

        integrator = planSys(state, mu, epsmult=10.0)

        try:
            integrator.takeStep(float(days))
        except ValueError:
            integrator = planSys(state, mu, epsmult=100.0)
            integrator.takeStep(float(days) / 2)
            integrator.takeStep(float(days) / 2)

        evolved = np.asarray(integrator.x0).reshape(-1, 6)

        self.r[pinds] = evolved[:, :3] * u.AU
        self.v[pinds] = evolved[:, 3:] * self.AU_div_day

        self._update_life_geometry(pinds)


def planning_orbital_positions(system, epoch):
    """Propagate independent P-Pop catalog orbits to a planning epoch.

    Args:
        system (dict): One catalog planetary system in stable row order.
        epoch (float): Days since the initial catalog snapshot.

    Returns:
        astropy.units.Quantity: Projected planet positions in radians.

    Notes:
        Uses the catalog Keplerian periods, not the realized mission planets.
        The initial rounded radius is retained at epoch zero.
    """
    if epoch == 0:
        return system["planet_sky_positions"]
    e = system["e"]
    nu = system["nu"].to_value(u.rad)
    E0 = 2 * np.arctan2(
        np.sqrt(1 - e) * np.sin(nu / 2),
        np.sqrt(1 + e) * np.cos(nu / 2),
    )
    M = E0 - e * np.sin(E0) + 2 * np.pi * epoch / system["Porb"].to_value(u.day)
    E = eccanom(np.mod(M, 2 * np.pi), e)
    nu = 2 * np.arctan2(
        np.sqrt(1 + e) * np.sin(E / 2),
        np.sqrt(1 - e) * np.cos(E / 2),
    )
    r = system["a"].to_value(u.AU) * (1 - e * np.cos(E))
    return ppop_sky_positions(
        r,
        system["I"].to_value(u.rad),
        system["O"].to_value(u.rad),
        system["w"].to_value(u.rad) + nu,
        system["star_distance"].to_value(u.pc),
    )
