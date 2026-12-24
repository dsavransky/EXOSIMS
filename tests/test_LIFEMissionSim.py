"""End-to-end integration tests for LIFE missions."""

import gzip
import hashlib
import json
import os
import signal
import pickle
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import astropy.units as u
import numpy as np

from EXOSIMS.MissionSim import MissionSim
from EXOSIMS.SurveyEnsemble.LIFESurveyEnsemble import LIFESurveyEnsemble
from EXOSIMS.SimulatedUniverse.LIFESimulatedUniverse import (
    LIFESimulatedUniverse,
)
from EXOSIMS.SurveySimulation.LIFESurveySimulation import (
    LIFESurveySimulation,
)
from EXOSIMS.TargetList.LIFETargetList import LIFETargetList
from EXOSIMS.util.LIFEDetectionFingerprint import physical_inputs
from EXOSIMS.util.LIFEPopulationCatalog import (
    POPULATION_PRESETS,
    PopulationPreset,
    preset_catalog_path,
)
from EXOSIMS.util.read_ipcluster_ensemble import read_all
from tests.TestSupport.LIFE import make_full_life_mission_specs


class TestLIFEMissionSim(unittest.TestCase):
    """Validate LIFE missions through the standard EXOSIMS API."""

    def test_json_scheduler_refinements(self):
        """Run both default-enabled policies through native JSON missions."""
        specs = make_full_life_mission_specs(self)
        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            nokoMap=False,
            nofZ=False,
            seed=42,
            nopar=True,
            cherryPickStars=["STAR_A", "STAR_B", "STAR_C"],
        )
        path = Path(specs["cachedir"]) / "scheduler_refinements.json"
        for policy in ("linearj", "mgg"):
            for objective in ("E", "P"):
                with self.subTest(policy=policy, objective=objective):
                    path.write_text(json.dumps(specs))
                    mission = MissionSim(scriptfile=str(path))
                    survey = mission.SurveySimulation
                    self.assertTrue(survey.life_linearj_revisits)
                    self.assertTrue(survey.life_mgg_top3)
                    if policy == "linearj":
                        tl = survey.TargetList
                        # Force feasible short reference exposures to exercise
                        # repeated visits within the ten-day synthetic mission.
                        # A synthetic detectable held-out planet ensures the
                        # first-crossing bookkeeping is exercised physically.
                        mission.SimulatedUniverse.Rp[:] = 3.0 * u.earthRad
                        tl.int_tmin[:] = 0.0001 * u.day
                        survey.intTimeFilterInds = np.arange(tl.nStars)
                        survey.OpticalSystem.intCutoff = 0.00015 * u.day
                    survey.configure_life_chronological_policy(
                        policy=policy, objective=objective
                    )
                    config = survey._life_scheduling_config
                    mission.run_sim()
                    self.assertGreater(len(survey.DRM), 0)
                    self.assertEqual(len(survey.DRM), len(config["windowed_visits"]))
                    self.assertLessEqual(survey.TimeKeeping.currentTimeNorm, 10 * u.day)
                    if policy == "mgg":
                        self.assertEqual(config["mgg_top3_diagnostics"]["passes"], 3)
                        self.assertTrue(np.all(survey.starVisits <= 1))
                    else:
                        self.assertTrue(np.any(survey.starVisits > 1))
                        self.assertTrue(np.all(survey.starVisits <= survey.nVisitsMax))
                        accum = np.zeros(mission.SimulatedUniverse.nPlans)
                        found = set()
                        for row in survey.DRM:
                            ids = row["plan_inds"]
                            accum[ids] += row["det_visit_SNR"] ** 2
                            np.testing.assert_allclose(row["det_SNR"] ** 2, accum[ids])
                            new = set(ids[row["det_status"] == 1])
                            self.assertFalse(found & new)
                            found.update(new)
                        self.assertTrue(found)
                        survey.reset_sim(genNewPlanets=False)
                        self.assertIsNone(survey._life_snr_squared)
                        self.assertIsNone(survey._life_scheduling_config)

    def test_full_life_mission_sim_initialization(self):
        """Initialize a LIFE mission through the standard EXOSIMS backbone."""
        specs = make_full_life_mission_specs(self)

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            nokoMap=False,
            nofZ=False,
            seed=42,
            nopar=True,
            checkInputs=True,
        )

        mission = MissionSim(**deepcopy(specs))

        survey = mission.SurveySimulation
        su = mission.SimulatedUniverse
        tl = mission.TargetList

        self.assertIsInstance(survey, LIFESurveySimulation)
        self.assertIsInstance(su, LIFESimulatedUniverse)
        self.assertIsInstance(tl, LIFETargetList)

        # MissionSim must expose the existing initialized modules.
        module_names = (
            "StarCatalog",
            "PlanetPopulation",
            "PlanetPhysicalModel",
            "OpticalSystem",
            "ZodiacalLight",
            "BackgroundSources",
            "PostProcessing",
            "Completeness",
            "TargetList",
            "SimulatedUniverse",
            "Observatory",
            "TimeKeeping",
        )

        for name in module_names:
            with self.subTest(module=name):
                self.assertIs(
                    getattr(mission, name),
                    getattr(survey, name),
                )

        self.assertIs(mission.modules, survey.modules)

        self.assertIs(
            mission.modules["SurveySimulation"],
            survey,
        )

        self.assertIs(
            mission.modules["SurveyEnsemble"],
            mission.SurveyEnsemble,
        )

        self.assertEqual(
            mission.SurveyEnsemble._modtype,
            "SurveyEnsemble",
        )

        # Preserve independent planning and mission populations.
        self.assertIsNot(
            mission.Completeness.PlanetPopulation,
            mission.PlanetPopulation,
        )

        self.assertEqual(tl.nStars, 2)
        self.assertEqual(su.nPlans, 2)
        self.assertEqual(mission.seed, 42)
        self.assertEqual(mission.seed, survey.seed)

        self.assertTrue(mission.Observatory.havejplephem)
        self.assertTrue(mission.Observatory.has_earth_pos_interp)
        self.assertTrue(mission.checkInputs)
        self.assertTrue(mission.nopar)

        self.assertEqual(
            mission.TimeKeeping.currentTimeNorm,
            0.0 * u.day,
        )

        self.assertEqual(survey.DRM, [])

        # Verify that the conventional output specification is available.
        outspec = mission.genOutSpec()

        self.assertIsInstance(outspec, dict)
        self.assertIn("modules", outspec)

    def test_life_configuration_roundtrip(self):
        """Reconstruct a LIFE mission from its exported specification."""
        specs = make_full_life_mission_specs(
            self,
            multiple_mission_universes=True,
        )

        specs["modules"]["SurveyEnsemble"] = "LIFESurveyEnsemble"

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            settlingTime=0.1,
            ntFlux=4,
            nokoMap=False,
            nofZ=False,
            int_dMag=16.0,
            defaultAddExoplanetObsTime=False,
            seed=42,
            nopar=False,
            checkInputs=True,
        )

        specs["starlightSuppressionSystems"][0]["ohTime"] = 0.2
        specs["starlightSuppressionSystems"][0]["koAngles_Sun"] = [
            45.0,
            180.0,
        ]
        specs["observingModes"][0]["timeMultiplier"] = 1.5

        original = MissionSim(**deepcopy(specs))

        # Export the configuration after selecting another realization.
        original.reset_sim(
            genNewPlanets=True,
            rewindPlanets=True,
            seed=42,
        )

        path = Path(specs["cachedir"]) / "life_outspec.json"

        original.genOutSpec(tofile=str(path))

        self.assertTrue(path.is_file())

        exported = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(
            exported["ppop_universe_id"],
            1,
        )

        self.assertEqual(
            exported["modules"]["SurveyEnsemble"],
            "LIFESurveyEnsemble",
        )

        # Reconstruct using only the exported configuration.
        restored = MissionSim(**deepcopy(exported))

        self.assertIsInstance(
            restored.SurveyEnsemble,
            LIFESurveyEnsemble,
        )

        original_su = original.SimulatedUniverse
        restored_su = restored.SimulatedUniverse

        original_tl = original.TargetList
        restored_tl = restored.TargetList

        self.assertEqual(original.seed, restored.seed)

        self.assertEqual(
            original_su.nPlans,
            restored_su.nPlans,
        )

        self.assertEqual(
            restored_su._outspec["ppop_universe_id"],
            1,
        )

        np.testing.assert_array_equal(
            original_tl.Name,
            restored_tl.Name,
        )

        np.testing.assert_array_equal(
            original_tl.int_tmin,
            restored_tl.int_tmin,
        )

        # Verify identical planetary properties.
        for name in (
            "plan2star",
            "Rp",
            "Mp",
            "Tp",
            "nEZ",
            "a",
            "e",
            "M0",
            "r",
            "v",
        ):
            with self.subTest(attribute=name):
                np.testing.assert_array_equal(
                    getattr(original_su, name),
                    getattr(restored_su, name),
                )

        # Preserve both independent population catalogs.
        self.assertEqual(
            original.PlanetPopulation.ppop_sha256,
            restored.PlanetPopulation.ppop_sha256,
        )

        self.assertEqual(
            original.Completeness.PlanetPopulation.ppop_sha256,
            restored.Completeness.PlanetPopulation.ppop_sha256,
        )

        self.assertIsNot(
            restored.PlanetPopulation,
            restored.Completeness.PlanetPopulation,
        )

        # Verify identical mission results.
        original.run_sim()
        restored.run_sim()

        original_drm = original.SurveySimulation.DRM
        restored_drm = restored.SurveySimulation.DRM

        self.assertGreater(len(original_drm), 0)

        self.assertEqual(
            len(original_drm),
            len(restored_drm),
        )

        for first, second in zip(original_drm, restored_drm):
            self.assertEqual(
                first["star_name"],
                second["star_name"],
            )

            self.assertEqual(
                first["arrival_time"],
                second["arrival_time"],
            )

            self.assertEqual(
                first["det_time"],
                second["det_time"],
            )

            np.testing.assert_array_equal(
                first["plan_inds"],
                second["plan_inds"],
            )

            np.testing.assert_array_equal(
                first["det_status"],
                second["det_status"],
            )

            np.testing.assert_allclose(
                first["det_SNR"],
                second["det_SNR"],
                rtol=1e-10,
                atol=0,
            )

    def test_fixed_ppop_mission_ensemble(self):
        """Execute each fixed realization exactly once."""
        specs = make_full_life_mission_specs(
            self,
            multiple_mission_universes=True,
        )

        specs["modules"]["SurveyEnsemble"] = "LIFESurveyEnsemble"

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            settlingTime=0.1,
            ntFlux=4,
            nokoMap=False,
            nofZ=False,
            int_dMag=16.0,
            defaultAddExoplanetObsTime=False,
            seed=42,
            nopar=False,
            checkInputs=True,
        )

        specs["starlightSuppressionSystems"][0]["ohTime"] = 0.2
        specs["starlightSuppressionSystems"][0]["koAngles_Sun"] = [
            45.0,
            180.0,
        ]
        specs["observingModes"][0]["timeMultiplier"] = 1.5

        mission = MissionSim(**deepcopy(specs))

        ensemble = mission.SurveyEnsemble
        survey = mission.SurveySimulation
        su = mission.SimulatedUniverse
        comp = mission.Completeness
        planning_population = comp.PlanetPopulation

        self.assertIsInstance(ensemble, LIFESurveyEnsemble)

        # Reject an oversized ensemble before executing any mission.
        with self.assertRaisesRegex(
            ValueError,
            "exceeds the remaining P-Pop universes",
        ):
            mission.run_ensemble(4)

        self.assertEqual(su._outspec["ppop_universe_id"], 0)
        self.assertEqual(survey.DRM, [])
        self.assertEqual(
            mission.TimeKeeping.currentTimeNorm,
            0 * u.day,
        )

        # Capture native EXOSIMS archives before advancing each universe.
        archive_dir = Path(specs["cachedir"]) / "ensemble_archives"
        archive_dir.mkdir(exist_ok=True)
        original_run = mission.run_sim

        def run_and_archive():
            original_run()
            systems = su.dump_systems()
            systems["MsTrue"] = mission.TargetList.MsTrue
            systems["MsEst"] = mission.TargetList.MsEst
            universe_id = systems["ppop_universe_id"]

            archive = {
                "DRM": deepcopy(survey.DRM),
                "systems": systems,
                "seed": survey.seed,
            }

            with (archive_dir / f"run_{universe_id}.pkl").open("wb") as f:
                pickle.dump(archive, f)

        # Execute all three realizations, including universe zero.
        with patch.object(mission, "run_sim", side_effect=run_and_archive):
            results = mission.run_ensemble(
                3,
                genNewPlanets=True,
                rewindPlanets=True,
            )

        archives = {
            item["systems"]["ppop_universe_id"]: item
            for item in read_all(str(archive_dir))
        }

        self.assertEqual(set(archives), {0, 1, 2})

        for universe_id, drm in enumerate(results):
            archive = archives[universe_id]
            systems = archive["systems"]

            self.assertEqual(set(archive), {"DRM", "systems", "seed"})
            self.assertEqual(len(archive["DRM"]), len(drm))
            self.assertEqual(len(systems["Rp"]), [2, 1, 0][universe_id])
            self.assertTrue(systems["Rp"].unit.is_equivalent(u.earthRad))

            for saved, original in zip(archive["DRM"], drm):
                np.testing.assert_array_equal(
                    saved["det_status"], original["det_status"]
                )
                np.testing.assert_array_equal(saved["det_SNR"], original["det_SNR"])
                np.testing.assert_array_equal(saved["plan_inds"], original["plan_inds"])
                self.assertEqual(saved["det_time"], original["det_time"])
                self.assertTrue(np.all(saved["plan_inds"] < len(systems["Rp"])))

        self.assertEqual(len(results), 3)
        self.assertEqual(
            ensemble.ppop_universe_ids,
            [0, 1, 2],
        )

        expected_planet_counts = [2, 1, 0]

        for universe_id, drm in enumerate(results):
            with self.subTest(universe_id=universe_id):
                self.assertEqual(len(drm), 2)

                self.assertTrue(
                    all(record["ppop_universe_id"] == universe_id for record in drm)
                )

                observed_planets = sum(record["plan_inds"].size for record in drm)

                self.assertEqual(
                    observed_planets,
                    expected_planet_counts[universe_id],
                )

                if universe_id == 2:
                    for record in drm:
                        self.assertEqual(
                            record["det_status"].size,
                            0,
                        )

                        self.assertEqual(
                            record["det_SNR"].size,
                            0,
                        )

        # Verify that module identities remain synchronized.
        self.assertIs(mission.modules, survey.modules)

        self.assertIs(
            mission.modules["SurveyEnsemble"],
            ensemble,
        )

        self.assertIs(mission.Completeness, comp)
        self.assertIs(
            comp.PlanetPopulation,
            planning_population,
        )

        self.assertEqual(su._outspec["ppop_universe_id"], 2)
        self.assertEqual(su.nPlans, 0)

        # Explicitly return to universe zero and repeat it.
        su.select_ppop_universe(0)

        repeated = mission.run_ensemble(
            2,
            genNewPlanets=False,
            rewindPlanets=True,
        )

        self.assertEqual(len(repeated), 2)
        self.assertEqual(
            ensemble.ppop_universe_ids,
            [0, 0],
        )

        for drm in repeated:
            self.assertEqual(len(drm), len(results[0]))

            for original, record in zip(results[0], drm):
                self.assertEqual(
                    record["star_name"],
                    original["star_name"],
                )

                np.testing.assert_array_equal(
                    record["det_status"],
                    original["det_status"],
                )

                np.testing.assert_allclose(
                    record["det_SNR"],
                    original["det_SNR"],
                    rtol=1e-10,
                    atol=0,
                )

        # Previously returned mission results remain independent.
        self.assertIsNot(repeated[0], repeated[1])
        self.assertEqual(len(results), 3)

        self.assertEqual(
            results[2][0]["ppop_universe_id"],
            2,
        )

    def test_sequential_ppop_universe_reset(self):
        """Advance through fixed realizations without changing planning."""
        specs = make_full_life_mission_specs(
            self,
            multiple_mission_universes=True,
        )

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            settlingTime=0.1,
            ntFlux=4,
            nokoMap=False,
            nofZ=False,
            int_dMag=16.0,
            defaultAddExoplanetObsTime=False,
            seed=42,
            nopar=True,
            checkInputs=True,
        )

        specs["starlightSuppressionSystems"][0]["ohTime"] = 0.2
        specs["starlightSuppressionSystems"][0]["koAngles_Sun"] = [
            45.0,
            180.0,
        ]
        specs["observingModes"][0]["timeMultiplier"] = 1.5

        mission = MissionSim(**deepcopy(specs))

        survey = mission.SurveySimulation
        su = mission.SimulatedUniverse
        tl = mission.TargetList
        comp = mission.Completeness
        planning_population = comp.PlanetPopulation

        initial_attributes = list(su.planet_atts)
        initial_radii = su.Rp.copy()
        reference_times = tl.int_tmin.copy()
        indices = np.arange(tl.nStars)
        mode = tl.filter_mode

        initial_probabilities = comp.get_ppop_detection_statistics(
            reference_times,
            tl,
            indices,
            mode,
        )["probability_at_least_one"].copy()

        self.assertEqual(su.nPlans, 2)

        mission.run_sim()
        self.assertEqual(len(survey.DRM), 2)

        # Advance through every remaining realization,
        # including an empty universe.
        for universe_id, expected_count in ((1, 1), (2, 0)):
            with self.subTest(universe_id=universe_id):
                mission.reset_sim(
                    genNewPlanets=True,
                    seed=42,
                )

                self.assertEqual(
                    su._outspec["ppop_universe_id"],
                    universe_id,
                )
                self.assertEqual(su.nPlans, expected_count)
                self.assertEqual(su.planet_atts, initial_attributes)

                self.assertEqual(su.r.shape, (expected_count, 3))
                self.assertEqual(su.v.shape, (expected_count, 3))

                self.assertEqual(survey.DRM, [])
                self.assertEqual(
                    survey.fullSpectra.shape,
                    (expected_count,),
                )
                self.assertEqual(
                    survey.partialSpectra.shape,
                    (expected_count,),
                )
                self.assertTrue(np.all(survey.starVisits == 0))

                self.assertEqual(
                    mission.TimeKeeping.currentTimeNorm,
                    0 * u.day,
                )

                self.assertIs(mission.TargetList, tl)
                self.assertIs(mission.Completeness, comp)
                self.assertIs(
                    comp.PlanetPopulation,
                    planning_population,
                )

                np.testing.assert_array_equal(
                    tl.int_tmin,
                    reference_times,
                )

                probabilities = comp.get_ppop_detection_statistics(
                    reference_times,
                    tl,
                    indices,
                    mode,
                )["probability_at_least_one"]

                np.testing.assert_array_equal(
                    probabilities,
                    initial_probabilities,
                )

                if universe_id == 1:
                    np.testing.assert_array_equal(
                        su.Rp.to_value(u.earthRad),
                        [4.0],
                    )

        # Never silently wrap around the catalog.
        with self.assertRaisesRegex(ValueError, "universe ID"):
            mission.reset_sim(genNewPlanets=True)

        self.assertEqual(su._outspec["ppop_universe_id"], 2)
        self.assertEqual(su.nPlans, 0)

        # Explicitly return to the original realization.
        su.select_ppop_universe(0)

        mission.reset_sim(
            genNewPlanets=False,
            rewindPlanets=True,
            seed=42,
        )

        self.assertEqual(su.nPlans, 2)
        self.assertEqual(su._outspec["ppop_universe_id"], 0)

        np.testing.assert_array_equal(su.Rp, initial_radii)

        self.assertEqual(su.planet_atts, initial_attributes)
        self.assertEqual(survey.fullSpectra.shape, (2,))

    def test_fixed_population_mission_reset(self):
        """Reset and rerun a mission with the same physical P-Pop universe."""
        specs = make_full_life_mission_specs(
            self,
            empty_mission_star="STAR_A",
        )

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            settlingTime=0.1,
            ntFlux=4,
            nokoMap=False,
            nofZ=False,
            int_dMag=16.0,
            defaultAddExoplanetObsTime=False,
            seed=42,
            nopar=True,
            checkInputs=True,
        )

        specs["starlightSuppressionSystems"][0]["ohTime"] = 0.2
        specs["starlightSuppressionSystems"][0]["koAngles_Sun"] = [
            45.0,
            180.0,
        ]
        specs["observingModes"][0]["timeMultiplier"] = 1.5

        mission = MissionSim(**deepcopy(specs))

        survey = mission.SurveySimulation
        su = mission.SimulatedUniverse
        tk = mission.TimeKeeping

        initial_r = su.r.copy()
        initial_v = su.v.copy()
        initial_radii = su.Rp.copy()
        initial_mapping = su.plan2star.copy()
        initial_temperature = su.Tp.copy()

        mission.run_sim()

        self.assertEqual(len(survey.DRM), 2)
        first_drm = deepcopy(survey.DRM)

        mission.reset_sim(
            genNewPlanets=False,
            rewindPlanets=True,
            seed=42,
        )

        # Verify mission state reset.
        self.assertEqual(survey.DRM, [])
        self.assertEqual(tk.currentTimeNorm, 0 * u.day)
        self.assertEqual(tk.exoplanetObsTime, 0 * u.day)

        self.assertTrue(np.all(survey.starVisits == 0))
        self.assertTrue(np.all(survey.propagTimes == 0 * u.day))
        self.assertTrue(np.all(survey.lastObsTimes == 0 * u.day))

        # Verify that the original population is retained.
        np.testing.assert_array_equal(su.Rp, initial_radii)
        np.testing.assert_array_equal(su.Tp, initial_temperature)
        np.testing.assert_array_equal(su.plan2star, initial_mapping)

        # Verify that planetary orbits are rewound.
        np.testing.assert_array_equal(su.r, initial_r)
        np.testing.assert_array_equal(su.v, initial_v)

        # Execute the same mission again.
        mission.run_sim()

        self.assertEqual(len(survey.DRM), len(first_drm))

        for first, second in zip(first_drm, survey.DRM):
            self.assertEqual(first["star_name"], second["star_name"])

            np.testing.assert_array_equal(
                first["plan_inds"],
                second["plan_inds"],
            )

            np.testing.assert_array_equal(
                first["det_status"],
                second["det_status"],
            )

            np.testing.assert_allclose(
                first["det_SNR"],
                second["det_SNR"],
                rtol=1e-10,
                atol=0,
            )

            self.assertEqual(first["det_time"], second["det_time"])
            self.assertEqual(
                first["arrival_time"],
                second["arrival_time"],
            )

    def test_full_life_mission_execution(self):
        """Execute a complete physical LIFE detection-only mission."""
        specs = make_full_life_mission_specs(
            self,
            empty_mission_star="STAR_A",
        )

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            settlingTime=0.1,
            ntFlux=4,
            nokoMap=False,
            nofZ=False,
            int_dMag=16.0,
            defaultAddExoplanetObsTime=False,
            seed=42,
            nopar=True,
            checkInputs=True,
        )

        specs["starlightSuppressionSystems"][0]["ohTime"] = 0.2
        specs["starlightSuppressionSystems"][0]["koAngles_Sun"] = [
            45.0,
            180.0,
        ]

        specs["observingModes"][0]["timeMultiplier"] = 1.5

        mission = MissionSim(**deepcopy(specs))

        survey = mission.SurveySimulation
        tl = mission.TargetList
        su = mission.SimulatedUniverse
        tk = mission.TimeKeeping
        obs = mission.Observatory
        comp = mission.Completeness

        mode = tl.filter_mode

        self.assertIsInstance(survey, LIFESurveySimulation)
        self.assertEqual(tl.nStars, 2)
        self.assertEqual(su.nPlans, 1)

        self.assertIsNot(
            comp.PlanetPopulation,
            su.PlanetPopulation,
        )

        self.assertTrue(obs.havejplephem)
        self.assertTrue(obs.has_earth_pos_interp)

        empty_index = int(np.flatnonzero(tl.Name == "STAR_A")[0])
        populated_index = int(np.flatnonzero(tl.Name == "STAR_B")[0])

        self.assertEqual(
            np.count_nonzero(su.plan2star == empty_index),
            0,
        )

        self.assertEqual(
            np.count_nonzero(su.plan2star == populated_index),
            1,
        )

        # Verify the independent planning probabilities before execution.
        sInds = np.arange(tl.nStars)

        reference_times = tl.int_tmin.copy()

        statistics = comp.get_ppop_detection_statistics(
            reference_times,
            tl,
            sInds,
            mode,
        )

        probabilities = statistics["probability_at_least_one"]

        self.assertGreater(probabilities[empty_index], 0.0)
        self.assertEqual(probabilities[populated_index], 0.0)

        self.assertTrue(np.all(np.isfinite(reference_times.value)))
        self.assertTrue(np.all(reference_times > 0 * u.day))

        np.testing.assert_array_equal(
            survey.intTimeFilterInds,
            sInds,
        )

        overhead = obs.settlingTime + mode["syst"]["ohTime"]
        multiplier = mode["timeMultiplier"]

        allocated_times = reference_times * multiplier + overhead

        expected_observing_time = np.sum(allocated_times)

        self.assertLess(
            expected_observing_time,
            tk.missionLife.to(u.day),
        )

        initial_positions = su.r.copy()
        initial_absolute_time = tk.currentTimeAbs.copy()

        # Execute the actual mission through the standard EXOSIMS API.
        mission.run_sim()

        self.assertIsInstance(survey.DRM, list)
        self.assertEqual(len(survey.DRM), 2)

        empty, populated = survey.DRM

        # Target ordering must follow planning completeness rather
        # than the actual presence of planets in the realized universe.
        self.assertEqual(empty["star_ind"], empty_index)
        self.assertEqual(populated["star_ind"], populated_index)

        self.assertEqual(empty["star_name"], "STAR_A")
        self.assertEqual(populated["star_name"], "STAR_B")

        self.assertEqual(empty["ObsNum"], 1)
        self.assertEqual(populated["ObsNum"], 2)

        self.assertEqual(empty["OB_nb"], 0)
        self.assertEqual(populated["OB_nb"], 0)

        # Empty planetary systems still consume observation time.
        for key in ("plan_inds", "det_status", "det_SNR", "det_JEZ"):
            self.assertEqual(empty[key].shape, (0,))

        np.testing.assert_array_equal(
            populated["plan_inds"],
            np.flatnonzero(su.plan2star == populated_index),
        )

        self.assertEqual(populated["det_SNR"].shape, (1,))
        self.assertTrue(np.all(np.isfinite(populated["det_SNR"])))
        self.assertTrue(np.all(populated["det_SNR"] > 0))

        np.testing.assert_array_equal(
            populated["det_status"],
            (populated["det_SNR"] >= mode["SNR"]).astype(int),
        )

        # Verify all observation records against the physical and
        # scheduling interfaces.
        cumulative_observing_time = 0.0 * u.day

        for record in survey.DRM:
            self.assertIn("det_mode", record)
            sInd = record["star_ind"]
            pInds = record["plan_inds"]

            self.assertEqual(
                record["det_time"],
                reference_times[sInd],
            )

            self.assertTrue(record["det_fZ"].unit.is_equivalent(survey.fZ_unit))

            self.assertTrue(np.isfinite(record["det_fZ"].value))
            self.assertGreater(record["det_fZ"].value, 0.0)

            self.assertTrue(record["det_JEZ"].unit.is_equivalent(survey.JEZ_unit))

            expected_jez = (su.nEZ[pInds] * tl.JEZ0[mode["hex"]][sInd]).to(
                survey.JEZ_unit
            )

            np.testing.assert_allclose(
                record["det_JEZ"].to_value(survey.JEZ_unit),
                expected_jez.value,
                rtol=1e-12,
            )

            for key in ("d", "phi", "dMag", "WA"):
                self.assertEqual(
                    record["det_params"][key].shape,
                    (pInds.size,),
                )

            self.assertTrue(np.all(np.isnan(record["det_params"]["dMag"])))

            self.assertEqual(record["FA_det_status"], 0)
            self.assertEqual(record["char_time"], 0.0 * u.day)
            self.assertIsNone(record["char_mode"])

            np.testing.assert_array_equal(
                record["char_status"],
                np.zeros(pInds.size, dtype=int),
            )

            np.testing.assert_array_equal(
                survey.lastDetected[sInd, 0],
                record["det_status"] == 1,
            )

            # Verify that the allocated exposure was covered by
            # observable keepout samples.
            exposure_start = tk.missionStart + record["arrival_time"] + overhead

            exposure_end = exposure_start + record["det_time"] * multiplier

            ko_times = survey.koTimes.tai.mjd

            start_mjd = exposure_start.tai.mjd
            end_mjd = exposure_end.tai.mjd

            self.assertGreaterEqual(start_mjd, ko_times[0])
            self.assertLessEqual(end_mjd, ko_times[-1])

            lower = max(
                np.searchsorted(ko_times, start_mjd) - 1,
                0,
            )

            upper = min(
                np.searchsorted(ko_times, end_mjd) + 1,
                ko_times.size,
            )

            self.assertTrue(
                np.all(
                    survey.koMaps[mode["syst"]["name"]][
                        sInd,
                        lower:upper,
                    ]
                )
            )

            cumulative_observing_time += allocated_times[sInd]

            self.assertAlmostEqual(
                record["exoplanetObsTime"].to_value(u.day),
                cumulative_observing_time.to_value(u.day),
            )

        # Verify orbital propagation for the populated system.
        expected_last_midpoint = (
            populated["arrival_time"]
            + overhead
            + populated["det_time"]
            - populated["det_time"] / (2.0 * survey.ntFlux)
        )

        self.assertAlmostEqual(
            survey.propagTimes[populated_index].to_value(u.day),
            expected_last_midpoint.to_value(u.day),
        )

        self.assertEqual(
            survey.propagTimes[empty_index],
            0.0 * u.day,
        )

        self.assertFalse(
            np.allclose(
                su.r.to_value(u.AU),
                initial_positions.to_value(u.AU),
            )
        )

        # Verify final mission resource accounting and termination.
        np.testing.assert_array_equal(
            survey.starVisits,
            np.ones(tl.nStars, dtype=int),
        )

        self.assertAlmostEqual(
            tk.exoplanetObsTime.to_value(u.day),
            expected_observing_time.to_value(u.day),
        )

        self.assertGreaterEqual(
            tk.currentTimeNorm,
            tk.exoplanetObsTime,
        )

        self.assertLessEqual(
            tk.currentTimeNorm,
            tk.missionLife.to(u.day),
        )

        self.assertAlmostEqual(
            (tk.currentTimeAbs - initial_absolute_time).to_value(u.day),
            tk.currentTimeNorm.to_value(u.day),
            places=9,
        )

        self.assertEqual(survey.starRevisit.size, 0)

        np.testing.assert_array_equal(
            survey.fullSpectra,
            np.zeros(su.nPlans, dtype=int),
        )

        np.testing.assert_array_equal(
            survey.partialSpectra,
            np.zeros(su.nPlans, dtype=int),
        )

        # Verify compatibility with the standard EXOSIMS DRM reader.
        np.testing.assert_array_equal(
            mission.DRM2array("star_ind"),
            np.array([empty_index, populated_index]),
        )

    def test_full_life_mission_detection_metrics(self):
        """Evaluate physical detection metrics from an initialized mission."""
        specs = make_full_life_mission_specs(self)

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            nokoMap=False,
            nofZ=False,
            seed=42,
            nopar=True,
            checkInputs=True,
        )

        mission = MissionSim(**deepcopy(specs))

        survey = mission.SurveySimulation
        su = mission.SimulatedUniverse
        tl = mission.TargetList
        osys = mission.OpticalSystem
        tk = mission.TimeKeeping

        mode = tl.filter_mode

        wavelengths, bin_widths = osys.get_spectral_bins_from_mode(mode)

        # Use the explicitly configured reference observing geometry.
        rotation_angles = (
            np.asarray(specs["life_reference_observation"]["rotation_angles_deg"])
            * u.deg
        )

        initial_positions = su.r.copy()
        initial_time = tk.currentTimeNorm.copy()

        for sInd in range(tl.nStars):
            with self.subTest(target=tl.Name[sInd]):
                context = tl.life_reference_context(
                    tl,
                    sInd,
                    None,
                    None,
                    mode,
                    tk,
                )

                inputs = {
                    "sInd": sInd,
                    "wavelengths": wavelengths,
                    "bin_widths": bin_widths,
                    "sky_positions": context["sky_positions"],
                    "pixel_solid_angles": context["pixel_solid_angles"],
                    "rotation_angles": rotation_angles,
                    "mode": mode,
                    "local_zodi_longitude": context["local_zodi_longitude"],
                    "local_zodi_latitude": context["local_zodi_latitude"],
                    "detector_pixels_per_output": context["detector_pixels_per_output"],
                    "rotation_fractions": context["rotation_fractions"],
                }

                short = survey.get_life_target_detection_metrics(
                    **inputs,
                    integration_time=1.0 * u.hour,
                )

                long = survey.get_life_target_detection_metrics(
                    **inputs,
                    integration_time=4.0 * u.hour,
                )

                expected_indices = np.flatnonzero(su.plan2star == sInd)

                np.testing.assert_array_equal(
                    short["planet_indices"],
                    expected_indices,
                )

                self.assertEqual(
                    short["snr"].shape,
                    (len(expected_indices),),
                )

                self.assertTrue(np.all(np.isfinite(short["snr"])))

                self.assertTrue(np.all(short["snr"] > 0))

                # Photon-noise-limited SNR scales with sqrt(time).
                np.testing.assert_allclose(
                    long["snr"],
                    2.0 * short["snr"],
                    rtol=1e-12,
                    atol=0,
                )

                required_time = short["required_integration_time"]

                self.assertTrue(np.all(np.isfinite(required_time.value)))

                self.assertTrue(np.all(required_time > 0.0 * u.s))

                # Required integration time must recover the SNR threshold.
                threshold_snr = short["snr"] * np.sqrt(required_time.to_value(u.hour))

                np.testing.assert_allclose(
                    threshold_snr,
                    mode["SNR"],
                    rtol=1e-12,
                    atol=0,
                )

        # Evaluating sensitivity alone must not advance mission state.
        self.assertEqual(tk.currentTimeNorm, initial_time)
        self.assertEqual(survey.DRM, [])

        np.testing.assert_array_equal(
            su.r.to_value(u.AU),
            initial_positions.to_value(u.AU),
        )

    def test_scheduler_objectives(self):
        """Initialize all eight combinations without a manual policy call."""
        specs = make_full_life_mission_specs(self)
        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            nokoMap=False,
            nofZ=False,
            seed=42,
            nopar=True,
            cherryPickStars=["STAR_A", "STAR_B", "STAR_C"],
        )
        path = Path(specs["cachedir"]) / "automatic_scheduler.json"
        for policy in ("mgg", "ayo", "slsqp", "linearj"):
            for objective in ("E", "P"):
                with self.subTest(policy=policy, objective=objective):
                    specs.update(life_scheduler=policy, life_objective=objective)
                    path.write_text(json.dumps(specs))
                    mission = MissionSim(scriptfile=str(path))
                    survey = mission.SurveySimulation
                    self.assertIsNone(survey._life_scheduling_config)
                    self.assertEqual(survey._outspec["life_scheduler"], policy)
                    self.assertEqual(survey._outspec["life_objective"], objective)
                    for attempt in range(2):
                        mission.run_sim()
                        config = survey._life_scheduling_config
                        self.assertEqual(config["policy"], policy)
                        self.assertEqual(config["objective"], objective)
                        self.assertLessEqual(
                            survey.TimeKeeping.currentTimeNorm, 10 * u.day
                        )
                        if attempt == 0:
                            survey.reset_sim(genNewPlanets=False, seed=42)
                            self.assertIsNone(survey._life_scheduling_config)

    def test_checkpoint_resume(self):
        """Resume an interrupted physical mission and compare detection records."""
        specs = make_full_life_mission_specs(self)
        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            nokoMap=False,
            nofZ=False,
            seed=42,
            nopar=True,
            cherryPickStars=["STAR_A", "STAR_B", "STAR_C"],
            life_scheduler="mgg",
            life_objective="E",
        )
        baseline = MissionSim(**deepcopy(specs))
        baseline.run_sim()
        self.assertGreater(len(baseline.SurveySimulation.DRM), 0)
        specs["life_checkpoint_dir"] = str(Path(specs["cachedir"]) / "checkpoint")
        interrupted = MissionSim(**deepcopy(specs))
        survey = interrupted.SurveySimulation
        original = survey.observation_detection

        def interrupt(*args, **kwargs):
            result = original(*args, **kwargs)
            os.kill(os.getpid(), signal.SIGINT)
            return result

        with patch.object(survey, "observation_detection", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                interrupted.run_sim()
        self.assertEqual(len(survey.DRM), 1)
        specs["life_resume"] = True
        resumed = MissionSim(**deepcopy(specs))
        resumed.run_sim()
        expected = baseline.SurveySimulation.DRM
        actual = resumed.SurveySimulation.DRM
        self.assertEqual(len(expected), len(actual))
        for left, right in zip(expected, actual):
            for key in ("star_ind", "ObsNum", "arrival_time", "det_time"):
                self.assertEqual(left[key], right[key])
            for key in ("plan_inds", "det_status", "det_SNR"):
                np.testing.assert_array_equal(left[key], right[key])
        self.assertEqual(
            baseline.TimeKeeping.currentTimeNorm,
            resumed.TimeKeeping.currentTimeNorm,
        )
        incompatible = MissionSim(**{**deepcopy(specs), "life_objective": "P"})
        with self.assertRaises(ValueError):
            incompatible.run_sim()

    def test_json_worker_budget(self):
        """Exercise top-level worker configuration through native JSON missions."""
        specs = make_full_life_mission_specs(self)
        specs.update(seed=42, nopar=True)
        specs["observingModes"][0]["LIFE_local_zodi_model"] = "darwinsim"
        directory = Path(specs["cachedir"])
        script = directory / "worker_budget.json"

        def initialize(workers):
            config = deepcopy(specs)
            config["life_workers"] = workers
            config["life_detection_cache_dir"] = str(
                directory / f"detection_workers_{workers}"
            )
            script.write_text(json.dumps(config), encoding="utf-8")
            mission = MissionSim(scriptfile=str(script))
            self.assertEqual(mission.Completeness.life_workers, workers)
            self.assertEqual(mission.Completeness._outspec["life_workers"], workers)
            return mission

        serial = initialize(1)
        with patch(
            "EXOSIMS.Completeness.LIFECompleteness.ThreadPoolExecutor",
            wraps=ThreadPoolExecutor,
        ) as pool:
            with patch.object(
                ThreadPoolExecutor,
                "submit",
                autospec=True,
                side_effect=ThreadPoolExecutor.submit,
            ) as submit:
                threaded = initialize(2)
            pool.assert_any_call(max_workers=2)
            self.assertGreaterEqual(submit.call_count, 2)

        self.assertGreater(
            threaded.Completeness.life_detection_cache_stats["misses"], 0
        )
        self.assertEqual(
            threaded.Completeness.life_detection_cache_stats["invalid_entries"], 0
        )
        np.testing.assert_array_equal(serial.TargetList.Name, threaded.TargetList.Name)
        for name in ("int_comp", "intCutoff_comp"):
            np.testing.assert_array_equal(
                getattr(serial.TargetList, name), getattr(threaded.TargetList, name)
            )

        for index in range(serial.TargetList.nStars):
            matrices = []
            for mission in (serial, threaded):
                tl = mission.TargetList
                mode = next(
                    mode
                    for mode in tl.OpticalSystem.observingModes
                    if mode["detectionMode"]
                )
                matrices.append(
                    mission.Completeness.get_ppop_detection_times(
                        tl, index, mode
                    ).to_value(u.s)
                )
            np.testing.assert_array_equal(*matrices)

    def test_example_worker_budget(self):
        """Keep the worker setting at mission scope in both LIFE examples."""
        directory = Path(__file__).resolve().parents[1] / "EXOSIMS" / "Scripts"
        for name in ("LIFE_demo.json", "LIFE_reference.json"):
            with self.subTest(script=name):
                specs = json.loads((directory / name).read_text(encoding="utf-8"))
                self.assertEqual(specs["life_workers"], "auto")
                self.assertNotIn("life_workers", specs["completeness_specs"])

    def test_invalid_configuration(self):
        """Reject invalid scheduler and objective identifiers."""
        specs = make_full_life_mission_specs(self)
        for key, value in (("life_scheduler", "invalid"), ("life_objective", "X")):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    MissionSim(**{**specs, key: value})

    def test_native_json_population_presets(self):
        """Preserve independent populations and physical fingerprint inputs."""
        specs = make_full_life_mission_specs(self, multiple_mission_universes=True)
        specs.update(seed=42, nopar=True)
        planning = specs["completeness_specs"]
        planning_path = Path(planning["ppop_catalog"])
        evaluation_path = Path(specs["ppop_catalog"])

        # Presets require a complete generating-star mapping in the records.
        # The existing fixture has no planning planets around STAR_B.
        row = evaluation_path.read_bytes().splitlines()[2]
        with planning_path.open("ab") as stream:
            stream.write(row + b"\n")

        # The explicit reference and compact input cover the same three stars
        # and identical uniformly spaced rotation angles.
        specs["cherryPickStars"] = ["STAR_A", "STAR_B", "STAR_C"]
        specs["life_reference_observation"]["rotation_angles_deg"] = [0.0, 120.0, 240.0]
        portable = deepcopy(specs)
        portable.pop("cherryPickStars")
        rotation = portable["life_reference_observation"]
        rotation.pop("rotation_angles_deg")
        rotation["rotation_samples"] = 3
        downloads = str(Path(specs["cachedir"]) / "preset_downloads")
        portable["downloadsdir"] = downloads
        portable["completeness_specs"]["downloadsdir"] = downloads
        presets = {}
        archives = {}
        for identifier, config in (
            ("test_evaluation", portable),
            ("test_planning", portable["completeness_specs"]),
        ):
            raw = Path(config["ppop_catalog"]).read_bytes()
            archive = gzip.compress(raw, mtime=0)
            presets[identifier] = PopulationPreset(
                total_universes=config.pop("ppop_total_universes"),
                nstars=config.pop("ppop_nstars"),
                planet_count=len(raw.splitlines()) - 2,
                sha256=hashlib.sha256(raw).hexdigest(),
                gzip_sha256=hashlib.sha256(archive).hexdigest(),
            )
            archives[identifier] = archive
            config["ppop_catalog"] = identifier
            config.pop("ppop_star_names")

        original = MissionSim(**deepcopy(specs))
        with patch.dict(POPULATION_PRESETS, presets):
            for identifier, archive in archives.items():
                path = preset_catalog_path(identifier, downloads)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.with_suffix(".txt.gz").write_bytes(archive)

            script = Path(specs["cachedir"]) / "portable_population.json"
            script.write_text(json.dumps(portable), encoding="utf-8")
            mission = MissionSim(scriptfile=str(script))
            su = mission.SimulatedUniverse
            reference = original.SimulatedUniverse
            evaluation = su.PlanetPopulation
            planning = mission.TargetList.Completeness.PlanetPopulation
            self.assertIsNot(evaluation, planning)
            np.testing.assert_array_equal(
                mission.TargetList.Name, original.TargetList.Name
            )
            np.testing.assert_array_equal(
                mission.TargetList.Name, ["STAR_B", "STAR_C", "STAR_A"]
            )
            self.assertEqual(
                mission.TargetList._outspec["life_reference_observation"],
                rotation,
            )
            for identifier, population in (
                ("test_evaluation", evaluation),
                ("test_planning", planning),
            ):
                preset = presets[identifier]
                self.assertEqual(population.ppop_sha256, preset.sha256)
                self.assertEqual(population.ppop_total_universes, 3)
                self.assertEqual(population.ppop_nstars, 3)
                self.assertEqual(
                    population.ppop_catalog,
                    str(preset_catalog_path(identifier, downloads)),
                )
            self.assertNotEqual(evaluation.ppop_sha256, planning.ppop_sha256)
            np.testing.assert_array_equal(su.Rp, reference.Rp)
            np.testing.assert_array_equal(su.plan2star, reference.plan2star)
            self.assertEqual(su._outspec["ppop_catalog"], evaluation.ppop_catalog)
            self.assertEqual(su._outspec["ppop_total_universes"], 3)

            fingerprints = []
            for sim in (original, mission):
                tl = sim.TargetList
                mode = next(
                    mode
                    for mode in tl.OpticalSystem.observingModes
                    if mode["detectionMode"]
                )
                fingerprints.append(physical_inputs(tl.Completeness, tl, 0, mode))
            self.assertEqual(*fingerprints)

            mission.SurveySimulation.reset_sim(genNewPlanets=False)
            np.testing.assert_array_equal(su.Rp, reference.Rp)
            np.testing.assert_array_equal(su.plan2star, reference.plan2star)
            self.assertEqual(su._outspec["ppop_universe_id"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
