"""Synthetic cache schema and analytic integration regressions."""

from EXOSIMS.util.LIFEDetectionCache import _load_temporal_planning

import hashlib
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import astropy
import astropy.units as u
import scipy

from EXOSIMS.util import LIFEScheduling as scheduling
from EXOSIMS.util.LIFEDetectionCache import (
    LIFEDetectionCache,
    LIFETemporalDetectionCache,
    TemporalWindow,
    file_sha256,
)


def make_cache(root):
    root = Path(root)
    (root / "cache").mkdir()
    (root / "checkpoints").mkdir()
    (root / "input_specs.json").write_text("{}")
    p = dict(
        schema=1,
        stars=2,
        universes=3,
        nodes_per_window=3,
        planet_geometry="fixed",
        local_zodi_model="darwinsim",
        accuracy_gate_pct=0.1,
        inputs={
            "mission_specs": {"sha256": file_sha256(root / "input_specs.json")},
            "specs.completeness_specs.ppop_catalog": {"sha256": "pop"},
            "specs.catalogpath": {"sha256": "cat"},
        },
    )
    fingerprint = hashlib.sha256(
        json.dumps(p, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    for i, sid in enumerate((9, 4)):
        arrays = dict(
            star_index=i,
            ppop_star_id=sid,
            star_name=f"Star {sid}",
            window_count=2 if i == 0 else 0,
            universe_ids=np.arange(3, dtype=np.int64),
            offsets=np.array([0, 2, 2, 3], dtype=np.int64),
            owner_ids=np.array([0, 0, 2], dtype=np.int64),
            planet_slots=np.array([0, 1, 0], dtype=np.int64),
        )
        if i == 0:
            for j, start in enumerate((0.0, 5.0)):
                arrays[f"times_{j}"] = np.array([start, start + 1, start + 2])
                arrays[f"rates_{j}"] = (
                    np.array([[1.0, 0.0, 0.0], [1.0, 2.0, 0.0], [1.0, 0.0, 0.0]])
                    / 86400
                )
        path = root / "cache" / f"star_{i:03d}_nodes_3.npz"
        np.savez_compressed(path, **arrays)
        c = dict(
            config_hash=fingerprint,
            star_index=i,
            ppop_star_id=sid,
            star=f"Star {sid}",
            population_sha256="pop",
            universes=3,
            nodes=3,
            quality_pass=True,
            planets=3,
            population_planets=6,
            windows=2 if i == 0 else 0,
            bytes=path.stat().st_size,
            sha256=file_sha256(path),
        )
        (root / "checkpoints" / f"star_{i:03d}.json").write_text(json.dumps(c))
    m = dict(
        status="passed",
        config_hash=fingerprint,
        provenance=p,
        summary=dict(
            completed_stars=2,
            total_stars=2,
            planets=6,
            windows=2,
            observable_stars=1,
            failed_accuracy_stars=[],
            max_error_pct=0.01,
        ),
    )
    (root / "manifest.json").write_text(json.dumps(m))
    return fingerprint


class TestTemporalCache(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fp = make_cache(self.root)
        self.cache = LIFETemporalDetectionCache(
            self.root, expected_config_hash=self.fp, max_loaded_stars=1
        )

    def test_identity_and_empty_system(self):
        star = self.cache.load(9, name="Star 9")
        np.testing.assert_array_equal(star.universe_ids, [0, 1, 2])
        np.testing.assert_array_equal(star.counts(0, 1, 1), [2, 0, 0])
        self.assertFalse(star.owner_ids.flags.writeable)
        self.assertEqual(self.cache.load(4).windows, ())
        self.assertIsNot(self.cache.load(9), star)

    def test_piecewise_integration(self):
        star = self.cache.load(9)
        np.testing.assert_allclose(star.integrated_snr(0.5, 1), np.sqrt([1, 1.5, 0]))
        w = TemporalWindow(np.array([0.0, 10.0]), np.array([[2.0, 0.0], [2.0, 0.0]]))
        np.testing.assert_allclose(w.information(2.0, 1.0), [172800.0, 0.0])
        np.testing.assert_array_equal(w.information(2.0, 0.0), [0.0, 0.0])

    def test_reject_gaps(self):
        star = self.cache.load(9)
        for start, duration in ((1.9, 0.2), (2.5, 0.1), (0.0, -1.0)):
            with self.assertRaises(ValueError):
                star.integrated_snr(start, duration)
        with self.assertRaises(ValueError):
            self.cache.load(4).integrated_snr(0, 5)

    def test_fingerprint_and_checksum(self):
        with self.assertRaises(ValueError):
            LIFETemporalDetectionCache(self.root, expected_config_hash="wrong")
        with self.assertRaises(ValueError):
            self.cache.load(9, name="wrong")
        path = self.root / "cache/star_000_nodes_3.npz"
        path.write_bytes(path.read_bytes() + b"bad")
        with self.assertRaises(ValueError):
            self.cache.load(9)

    def test_owner_reordering_even_with_updated_checksum(self):
        path = self.root / "cache/star_000_nodes_3.npz"
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        arrays["owner_ids"] = np.array([2, 0, 0], dtype=np.int64)
        np.savez_compressed(path, **arrays)
        cp = self.root / "checkpoints/star_000.json"
        c = json.loads(cp.read_text())
        c.update(bytes=path.stat().st_size, sha256=file_sha256(path))
        cp.write_text(json.dumps(c))
        cache = LIFETemporalDetectionCache(self.root, expected_config_hash=self.fp)
        with self.assertRaises(ValueError):
            cache.load(9)


class TestPortableTemporalCache(unittest.TestCase):
    """Exercise live temporal cache validation independently of Git."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.legacy_fp = make_cache(self.root)
        self.package_hashes = {"model.py": "physical-hash"}
        mocked = patch(
            "EXOSIMS.util.LIFEDetectionCache.temporal_physics_hashes",
            return_value=self.package_hashes,
        )
        mocked.start()
        self.addCleanup(mocked.stop)
        self.specs = {
            "missionLife": 1.0,
            "catalogpath": str(self.root / "catalog.csv"),
            "completeness_specs": {"ppop_catalog": str(self.root / "population.txt")},
        }
        Path(self.specs["catalogpath"]).write_text("catalog")
        Path(self.specs["completeness_specs"]["ppop_catalog"]).write_text("population")

    def portable(self):
        """Upgrade the synthetic fixture with portable provenance."""
        root = self.root
        manifest = json.loads((root / "manifest.json").read_text())
        p = manifest["provenance"]
        p.update(
            schema=2,
            physics_sha256=self.package_hashes,
            versions=dict(
                python=sys.version,
                numpy=np.__version__,
                astropy=astropy.__version__,
                scipy=scipy.__version__,
            ),
        )
        (root / "input_specs.json").write_text(json.dumps(self.specs))
        np.savez(root / "geometry.npz", days=[0.0, 10.0], names=["Star 9", "Star 4"])
        self.cat_hash = file_sha256(self.specs["catalogpath"])
        self.pop_hash = file_sha256(self.specs["completeness_specs"]["ppop_catalog"])
        p["inputs"] = {
            "mission_specs": {"sha256": file_sha256(root / "input_specs.json")},
            "geometry": {
                "path": "geometry.npz",
                "sha256": file_sha256(root / "geometry.npz"),
            },
            "specs.catalogpath": {"sha256": self.cat_hash},
            "specs.completeness_specs.ppop_catalog": {"sha256": self.pop_hash},
        }
        fp = hashlib.sha256(
            json.dumps(p, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        manifest["config_hash"] = fp
        (root / "manifest.json").write_text(json.dumps(manifest))
        for path in (root / "checkpoints").glob("*.json"):
            c = json.loads(path.read_text())
            c.update(config_hash=fp, population_sha256=self.pop_hash)
            path.write_text(json.dumps(c))
        self.fp = fp

    def bind(self, names=("Star 4",), horizon=5.0, specs=None):
        """Bind a synthetic live target subset to the archived population."""
        pop = SimpleNamespace(
            ppop_sha256=self.pop_hash,
            ppop_total_universes=3,
            get_ppop_star_id=lambda name: int(name.split()[-1]),
        )
        ss = SimpleNamespace(
            TargetList=SimpleNamespace(
                Name=np.array(names),
                nStars=len(names),
                StarCatalog=SimpleNamespace(_outspec={"catalog_sha256": self.cat_hash}),
                filter_mode={"LIFE_local_zodi_model": "darwinsim"},
            ),
            Completeness=SimpleNamespace(PlanetPopulation=pop),
            TimeKeeping=SimpleNamespace(missionLife=horizon * u.day),
        )
        return _load_temporal_planning(
            ss,
            self.specs if specs is None else specs,
            self.root,
            expected_config_hash=self.fp,
        )[0]

    def test_legacy_archive_not_used_as_live_cache(self):
        cache = LIFETemporalDetectionCache(
            self.root,
            expected_config_hash=self.legacy_fp,
        )
        self.assertEqual(cache.load(9).name, "Star 9")
        with self.assertRaisesRegex(ValueError, "Legacy temporal cache"):
            cache.validate_physics()

    def test_subset_relocation_and_duration(self):
        self.portable()
        new = self.root / "relocated.csv"
        new.write_text("catalog")
        specs = dict(
            self.specs,
            catalogpath=str(new),
            missionLife=0.01,
            cherryPickStars=["Star 4"],
        )
        self.assertEqual(self.bind(specs=specs)[0].ppop_star_id, 4)
        self.assertEqual(
            [s.ppop_star_id for s in self.bind(("Star 4", "Star 9"))], [4, 9]
        )
        new.write_text("different")
        with self.assertRaisesRegex(ValueError, "input content differs"):
            self.bind(specs=specs)

    def test_geometry_and_identity_rejected(self):
        self.portable()
        for names, horizon in (
            (("Star 5",), 5.0),
            (("Star 4", "Star 4"), 5.0),
            (("Star 4",), 11.0),
        ):
            with self.subTest(names=names, horizon=horizon):
                with self.assertRaisesRegex(ValueError, "geometry support"):
                    self.bind(names, horizon)
        path = self.root / "geometry.npz"
        path.write_bytes(path.read_bytes() + b"bad")
        with self.assertRaisesRegex(ValueError, "geometry file"):
            self.bind()

    def test_changed_physics_rejected(self):
        self.portable()
        with patch(
            "EXOSIMS.util.LIFEDetectionCache.temporal_physics_hashes",
            return_value={"model.py": "changed"},
        ):
            with self.assertRaisesRegex(ValueError, "physical implementation"):
                self.bind()


class TestStaticDetectionCache(unittest.TestCase):
    def test_static_roundtrip_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = LIFEDetectionCache(directory)
            inputs = {"example": "static"}
            matrix = np.array([[1.0, np.inf], [2.0, 3.0]])
            self.assertIsNone(cache.load(inputs, 2))
            result = cache.store(inputs, matrix, 2)
            np.testing.assert_array_equal(result, matrix)
            self.assertFalse(result.flags.writeable)
            np.testing.assert_array_equal(cache.load(inputs, 2), matrix)
            with self.assertRaises(ValueError):
                cache.store(inputs, matrix * 2, 2)
