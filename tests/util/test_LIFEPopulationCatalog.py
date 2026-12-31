"""Offline tests for LIFE population resolution."""

import gzip
import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from EXOSIMS.util.LIFEPopulationCatalog import (
    POPULATION_PRESETS,
    PopulationPreset,
    preset_catalog_path,
    resolve_ppop_catalog,
)


class TestLIFEPopulationCatalog(unittest.TestCase):
    """Test retrieval and integrity without network access."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = temp.name
        self.raw = b"P-Pop test\nNuniverse\tNstar\n0\t0\n"
        self.archive = gzip.compress(self.raw, mtime=0)
        self.preset = PopulationPreset(
            1,
            1,
            1,
            hashlib.sha256(self.raw).hexdigest(),
            hashlib.sha256(self.archive).hexdigest(),
            "https://example.invalid/population.txt.gz",
        )
        registry = patch.dict(POPULATION_PRESETS, {"test": self.preset})
        registry.start()
        self.addCleanup(registry.stop)
        self.path = preset_catalog_path("test", self.directory)
        download = patch(
            "EXOSIMS.util.LIFEPopulationCatalog.urlretrieve",
            side_effect=lambda url, filename: Path(filename).write_bytes(self.archive),
        )
        self.download = download.start()
        self.addCleanup(download.stop)

    def resolve(self):
        return resolve_ppop_catalog("test", self.directory)

    def test_download_and_reuse(self):
        self.assertEqual(self.resolve(), self.path)
        self.assertEqual(self.path.read_bytes(), self.raw)
        self.assertEqual(self.resolve(), self.path)
        self.download.assert_called_once()

    def test_local_archive(self):
        self.path.parent.mkdir(parents=True)
        self.path.with_suffix(".txt.gz").write_bytes(self.archive)
        self.assertEqual(self.resolve().read_bytes(), self.raw)
        self.download.assert_not_called()

    def test_corrupt_archive(self):
        self.archive = b"bad"
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.resolve()
        self.assertFalse(self.path.exists())

    def test_corrupt_raw(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.resolve()
        self.download.assert_not_called()

    def test_wrong_raw_hash(self):
        POPULATION_PRESETS["test"] = replace(self.preset, sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.resolve()
        self.assertFalse(preset_catalog_path("test", self.directory).exists())

    def test_missing_url(self):
        POPULATION_PRESETS["test"] = replace(self.preset, url=None)
        with self.assertRaisesRegex(FileNotFoundError, "No approved download URL"):
            self.resolve()
        self.download.assert_not_called()

    def test_bundled_demo_populations(self):
        """Resolve both actual packaged demo catalogues without network access."""
        for name in ("LTC4_demo_planning", "LTC4_demo_evaluation"):
            with self.subTest(preset=name):
                preset = POPULATION_PRESETS[name]
                path = preset_catalog_path(name, self.directory)
                self.assertFalse(path.exists())
                resolved = resolve_ppop_catalog(name, self.directory)
                self.assertEqual(resolved, path)
                self.assertEqual(
                    hashlib.sha256(resolved.read_bytes()).hexdigest(), preset.sha256
                )
                self.assertEqual(resolve_ppop_catalog(name, self.directory), path)
        self.download.assert_not_called()

    def test_bundled_archive_integrity(self):
        """Reject corrupt packaged archives before publishing a catalog."""
        directory = Path(self.directory) / "bundled"
        directory.mkdir()
        archive = directory / "test.txt.gz"
        archive.write_bytes(b"corrupt")
        POPULATION_PRESETS["test"] = replace(self.preset, url=None)
        with (
            patch(
                "EXOSIMS.util.LIFEPopulationCatalog._BUNDLED_DEMO_DIRECTORY",
                directory,
            ),
            patch.dict(
                "EXOSIMS.util.LIFEPopulationCatalog._BUNDLED_DEMO_ARCHIVES",
                {"test": archive.name},
            ),
        ):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                self.resolve()
        self.assertFalse(self.path.exists())
        self.download.assert_not_called()

    def test_custom_path(self):
        path = Path(self.directory) / "custom.txt"
        path.write_bytes(self.raw)
        self.assertEqual(resolve_ppop_catalog(path), path.resolve())
        self.download.assert_not_called()

    def test_interrupted_download(self):
        self.download.side_effect = OSError("interrupted")
        with self.assertRaises(OSError):
            self.resolve()
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.path.parent.iterdir()), [])
