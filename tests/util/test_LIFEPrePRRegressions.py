"""Regression tests for LIFE input integrity and scheduling boundaries."""

import gzip
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import astropy.units as u
from astropy.coordinates import SkyCoord
import numpy as np

from EXOSIMS.PlanetPopulation.LIFEPlanetPopulation import LIFEPlanetPopulation
from EXOSIMS.SurveySimulation.LIFESurveySimulation import LIFESurveySimulation
from EXOSIMS.util.LIFECheckpoint import fingerprint
from EXOSIMS.util.LIFEDetectionCache import LIFEDetectionCache
from EXOSIMS.util.LIFEScheduling import allocate_windowed_greedy


class TestLIFEPrePRRegressions(unittest.TestCase):
    """Exercise the five defects independently of external services."""

    def test_population_separation(self):
        """Reject shared objects and identical catalogs before planning."""
        evaluation = SimpleNamespace(ppop_sha256="evaluation")
        for planning in (
            evaluation,
            SimpleNamespace(ppop_sha256="evaluation"),
            SimpleNamespace(ppop_sha256="planning"),
        ):
            with self.subTest(shared=planning is evaluation, planning=planning):
                survey = SimpleNamespace(
                    Completeness=SimpleNamespace(PlanetPopulation=planning),
                    SimulatedUniverse=SimpleNamespace(PlanetPopulation=evaluation),
                    TargetList=SimpleNamespace(filter_mode={}),
                    TimeKeeping=SimpleNamespace(missionPortion=0.5),
                )
                if planning.ppop_sha256 == evaluation.ppop_sha256:
                    with self.assertRaisesRegex(ValueError, "separate planning"):
                        LIFESurveySimulation._initialize_life_planning(survey)
                else:
                    with self.assertRaisesRegex(NotImplementedError, "observing block"):
                        LIFESurveySimulation._initialize_life_planning(survey)

    def test_mgg_exact_budget(self):
        """Accept an exactly feasible visit but never extend beyond the window."""
        for objective in ("E", "P"):
            with self.subTest(objective=objective):
                allocation, visits = allocate_windowed_greedy(
                    [np.array([[0.4, 0.400001]])],
                    [np.array([[0.0, 0.5]])],
                    0.5,
                    objective=objective,
                    overhead=0.1,
                )
                np.testing.assert_array_equal(allocation, [0.4])
                self.assertEqual(len(visits), 1)
                self.assertEqual(visits[0].start, 0.1)
                self.assertEqual(visits[0].end, 0.5)

    def test_population_content_identity(self):
        """Hash precisely the parsed bytes, retaining the lazy-load integrity."""
        archive = (
            Path(__file__).resolve().parents[2]
            / "EXOSIMS/PlanetPopulation/LTC4_demo/planning_population.txt.gz"
        )
        with gzip.open(archive, "rt", encoding="utf-8") as source:
            first, header, data = next(source), next(source), next(source)
        columns = header.rstrip().split("\t")
        row = data.rstrip().split("\t")
        row[columns.index("Nstar")] = "0"
        row[columns.index("Nuniverse")] = "0"
        row[columns.index("Tp")] = "288"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "population.txt"
            for newline in ("\n", "\r\n", "\r"):
                with self.subTest(newline=newline):
                    original = newline.join(
                        (first.rstrip(), header.rstrip(), "\t".join(row))
                    ).encode("utf-8")
                    path.write_bytes(original)
                    pop = LIFEPlanetPopulation(
                        ppop_catalog=path,
                        ppop_total_universes=1,
                        ppop_nstars=1,
                        modules={"PlanetPhysicalModel": "LIFEPlanetPhysicalModel"},
                        verbose=False,
                    )
                    self.assertEqual(
                        pop.ppop_sha256, hashlib.sha256(original).hexdigest()
                    )
                    np.testing.assert_array_equal(
                        pop.get_ppop_universe(0)["Tp"].to_value(u.K), [288]
                    )

                    unloaded = LIFEPlanetPopulation(
                        ppop_catalog=path,
                        ppop_total_universes=1,
                        ppop_nstars=1,
                        modules={"PlanetPhysicalModel": "LIFEPlanetPhysicalModel"},
                        verbose=False,
                    )
                    modified = row.copy()
                    modified[columns.index("Tp")] = "588"
                    path.write_bytes(
                        newline.join(
                            (first.rstrip(), header.rstrip(), "\t".join(modified))
                        ).encode("utf-8")
                    )
                    with self.assertRaisesRegex(ValueError, "SHA-256 changed"):
                        unloaded.get_ppop_universe(0)
                    self.assertFalse(hasattr(unloaded, "_ppop_data"))

    def test_checkpoint_physical_identity(self):
        """Invalidate checkpoints when loaded physical inputs change."""
        evaluation = SimpleNamespace(ppop_sha256="evaluation")
        planning = SimpleNamespace(ppop_sha256="planning")
        tl = SimpleNamespace(
            StarCatalog=SimpleNamespace(_outspec={"catalog_sha256": "catalog"}),
            Name=np.array(["STAR_A"]),
            MsTrue=np.array([1.0]) * u.Msun,
            MsEst=np.array([1.0]) * u.Msun,
            dist=np.array([10.0]) * u.pc,
            coords=SkyCoord([10.0], [20.0], unit="deg"),
            Teff=np.array([5700.0]) * u.K,
            radius=np.array([1.0]) * u.Rsun,
            diameter=np.array([1.0]) * u.mas,
            L=np.array([1.0]),
            filter_mode={},
        )
        survey = SimpleNamespace(
            SimulatedUniverse=SimpleNamespace(
                PlanetPopulation=evaluation, _outspec={"ppop_universe_id": 0}
            ),
            Completeness=SimpleNamespace(PlanetPopulation=planning),
            TargetList=tl,
            ZodiacalLight=SimpleNamespace(),
            Observatory=SimpleNamespace(havejplephem=False),
            seed=42,
        )
        specs = {"catalogpath": "same.csv"}
        original = fingerprint(survey, specs)
        self.assertEqual(original, fingerprint(survey, specs))
        for name, changed in (
            ("Teff", np.array([6500.0]) * u.K),
            ("radius", np.array([1.1]) * u.Rsun),
            ("diameter", np.array([1.1]) * u.mas),
            ("L", np.array([1.1])),
            ("coords", SkyCoord([11.0], [20.0], unit="deg")),
        ):
            with self.subTest(name=name):
                old = getattr(tl, name)
                setattr(tl, name, changed)
                self.assertNotEqual(original, fingerprint(survey, specs))
                setattr(tl, name, old)
        tl.StarCatalog._outspec["catalog_sha256"] = "changed"
        self.assertNotEqual(original, fingerprint(survey, specs))
        tl.StarCatalog._outspec["catalog_sha256"] = "catalog"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kernel.bsp"
            path.write_bytes(b"original kernel")
            survey.Observatory.havejplephem = True
            survey.Observatory.spkpath = path
            before = fingerprint(survey, specs)
            path.write_bytes(b"changed kernel")
            self.assertNotEqual(before, fingerprint(survey, specs))
            tl.filter_mode["LIFE_local_zodi_model"] = "jwst"
            survey.ZodiacalLight.jwst_local_zodi_path = path
            before = fingerprint(survey, specs)
            path2 = Path(directory) / "zodi.npy"
            path2.write_bytes(b"changed zodi")
            survey.ZodiacalLight.jwst_local_zodi_path = path2
            self.assertNotEqual(before, fingerprint(survey, specs))

    def test_cache_metadata(self):
        """Reject incompatible or incomplete detection-cache metadata."""
        with tempfile.TemporaryDirectory() as directory:
            cache = LIFEDetectionCache(directory)
            inputs = {"example": 1}
            matrix = np.array([[1.0, np.inf]])
            cache.store(inputs, matrix, 1)
            path = Path(directory) / cache.fingerprint(inputs) / "metadata.json"
            original = json.loads(path.read_text())
            for field, value in (
                ("schema_version", 999),
                ("schema_version", True),
                ("unit", "day"),
                ("dtype", "float32"),
                ("inputs", {"example": 2}),
                ("inputs", None),
                ("matrix_sha256", None),
                ("shape", None),
            ):
                with self.subTest(field=field, value=value):
                    path.write_text(json.dumps({**original, field: value}))
                    with self.assertRaises(ValueError):
                        cache.load(inputs, 1)
            path.write_text(json.dumps(original))
            np.testing.assert_array_equal(cache.load(inputs, 1), matrix)
