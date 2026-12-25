"""Resolve immutable LIFE P-Pop catalogs using EXOSIMS downloads."""

import gzip
import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

from EXOSIMS.util.get_dirs import get_downloads_dir


@dataclass(frozen=True)
class PopulationPreset:
    """Pinned population metadata and optional approved download URL.

    Args:
        total_universes (int):
            Number of generated universes, including empty systems.
        nstars (int): Number of generating target stars.
        planet_count (int): Number of planet catalog rows.
        sha256 (str): SHA-256 checksum of the uncompressed catalog.
        gzip_sha256 (str): SHA-256 checksum of the compressed catalog.
        url (str or None, optional):
            Approved download URL, or None when no automatic download is
            available. Defaults to None.

    Attributes:
        total_universes (int):
            Number of generated universes, including empty systems.
        nstars (int): Number of generating target stars.
        planet_count (int): Number of planet catalog rows.
        sha256 (str): SHA-256 checksum of the uncompressed catalog.
        gzip_sha256 (str): SHA-256 checksum of the compressed catalog.
        url (str or None):
            Approved download URL, or None when no automatic download is
            available.
    """

    total_universes: int
    nstars: int
    planet_count: int
    sha256: str
    gzip_sha256: str
    url: str | None = None


# URLs intentionally unset until redistribution is approved.
POPULATION_PRESETS = {
    "LTC4_demo_planning": PopulationPreset(
        100,
        207,
        20586,
        "2eed773702e937588c87e3f97e0d8e2207d5b11c1f4090bfcf2871d97c0b5a43",
        "1895ca46cbe026128242b6ce690b4b147a3c7e68933b9d1db091cd3800f87800",
    ),
    "LTC4_demo_evaluation": PopulationPreset(
        10,
        207,
        2119,
        "81ca2feb9fd65a3ee05de5699cbc3d845ef980ba956f6c1c9fb0ade80983333c",
        "f8b7daf04086cf09102c51ba96e47820916ffce6f9bb55f5aff982c50b7e3aad",
    ),
    "LTC4_reference_planning": PopulationPreset(
        7000,
        207,
        1449203,
        "1ecef4a3a5ea44ceaad275c1ba99f8278141185a7bcb7b7186451d28925ed82f",
        "ed02076e99242bd55ba6c2f420dd799823ac940a6a106a195f9c1408f1b0520d",
    ),
    "LTC4_reference_evaluation": PopulationPreset(
        3000,
        207,
        620675,
        "6885c3f2cec4cf68608781ad246c1a2deae44acf60075181640ef79c5fd24b9d",
        "a53ac52f00d54ca541b6baf8ba83c5b8e1a206df358abf09c9a5789dd0a2863d",
    ),
}


# Only the small demonstration catalogues are distributed with EXOSIMS.
_BUNDLED_DEMO_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "PlanetPopulation" / "LTC4_demo"
)
_BUNDLED_DEMO_ARCHIVES = {
    "LTC4_demo_planning": "planning_population.txt.gz",
    "LTC4_demo_evaluation": "evaluation_population.txt.gz",
}


def get_population_preset(catalog):
    """Return registered metadata or None for a custom path.

    Args:
        catalog (str or pathlib.Path): Preset identifier or custom population path.

    Returns:
        PopulationPreset or None:
            Matching registered metadata, or None for a custom path.
    """
    return POPULATION_PRESETS.get(catalog) if isinstance(catalog, str) else None


def _verify(path, expected):
    """Reject a file whose SHA-256 differs from the pinned checksum.

    Args:
        path (str or pathlib.Path): Population file to verify.
        expected (str): Expected SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"P-Pop catalog SHA-256 mismatch: {path}")


def preset_catalog_path(catalog, downloadsdir=None):
    """Return the content-addressed location of a predefined catalog.

    Args:
        catalog (str): Registered population preset identifier.
        downloadsdir (str or pathlib.Path or None, optional):
            EXOSIMS download directory override. Defaults to None.

    Returns:
        pathlib.Path: Content-addressed location of the uncompressed catalog.
    """
    return (
        Path(get_downloads_dir(downloadsdir)).resolve()
        / "LIFE"
        / "populations"
        / POPULATION_PRESETS[catalog].sha256
        / "population.txt"
    )


def resolve_ppop_catalog(catalog, downloadsdir=None):
    """Resolve a custom path or retrieve and verify a predefined catalog.

    Args:
        catalog (str or pathlib.Path): Preset identifier or local text path.
        downloadsdir (str or None): Optional EXOSIMS downloads directory.

    Returns:
        pathlib.Path: Absolute path to the uncompressed catalog.
    """
    preset = get_population_preset(catalog)
    if preset is None:
        path = Path(catalog).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"P-Pop catalog does not exist: {path}")
        if path.suffix.lower() != ".txt":
            raise ValueError("Use an uncompressed P-Pop .txt catalog.")
        return path

    path = preset_catalog_path(catalog, downloadsdir)
    if path.is_file():
        _verify(path, preset.sha256)
        return path

    archive = path.with_suffix(".txt.gz")
    # Prefer a verified user-supplied archive; otherwise use packaged demo
    # data. Reference presets remain external and custom paths are unchanged.
    bundled_name = _BUNDLED_DEMO_ARCHIVES.get(catalog)
    if not archive.is_file() and bundled_name is not None:
        bundled = _BUNDLED_DEMO_DIRECTORY / bundled_name
        if bundled.is_file():
            archive = bundled
    if not archive.is_file() and preset.url is None:
        raise FileNotFoundError(
            f"No approved download URL for {catalog}. "
            f"Provide the verified catalog at {path} or {archive}."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory)
        source = archive
        if not archive.is_file():
            source = temporary / "population.txt.gz"
            urlretrieve(preset.url, str(source))
        _verify(source, preset.gzip_sha256)
        output = temporary / "population.txt"
        with gzip.open(source, "rb") as compressed, output.open("wb") as stream:
            shutil.copyfileobj(compressed, stream)
        _verify(output, preset.sha256)
        output.replace(path)
    return path
