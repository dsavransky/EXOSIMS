"""Persistent storage for LIFE population detection-time matrices."""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np


class LIFEDetectionCache:
    """Content-addressed storage of reference detection times in seconds."""

    SCHEMA_VERSION = 1

    def __init__(self, directory):
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def sha256_file(path):
        """Calculate the SHA-256 checksum of a file.

        Args:
            path (str or pathlib.Path):
                Path to the file.

        Returns:
            str:
                Hexadecimal SHA-256 checksum.
        """
        digest = hashlib.sha256()

        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()

    @classmethod
    def fingerprint(cls, inputs):
        """Generate a deterministic fingerprint for cache inputs.

        Args:
            inputs (dict):
                JSON-compatible inputs defining the detection-time cache.

        Returns:
            str:
                SHA-256 fingerprint of the inputs and cache schema version.
        """
        payload = {
            "schema_version": cls.SCHEMA_VERSION,
            "inputs": inputs,
        }

        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def validate(matrix, n_universes):
        """Validate the format and values of a detection-time matrix.

        Args:
            matrix (numpy.ndarray):
                Two-dimensional float64 detection-time matrix in seconds.
            n_universes (int):
                Expected number of population universes.

        Raises:
            ValueError:
                If the matrix has an invalid format or contains values
                other than positive finite times or positive infinity.
        """
        if (
            matrix.dtype != np.dtype("float64")
            or matrix.ndim != 2
            or matrix.shape[0] != n_universes
        ):
            raise ValueError("Invalid detection-time matrix format.")

        valid = (np.isfinite(matrix) & (matrix > 0)) | np.isposinf(matrix)

        if not np.all(valid):
            raise ValueError("Invalid detection-time values.")

    def load(self, inputs, n_universes):
        """Return a read-only memory-mapped matrix, or None."""
        key = self.fingerprint(inputs)
        entry = self.directory / key

        if not entry.exists():
            return None

        metadata = json.loads((entry / "metadata.json").read_text())

        if metadata["fingerprint"] != key:
            raise ValueError("Cache fingerprint mismatch.")

        path = entry / "times.npy"

        if self.sha256_file(path) != metadata["matrix_sha256"]:
            raise ValueError("Cache matrix checksum mismatch.")

        matrix = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False,
        )

        self.validate(matrix, n_universes)

        if list(matrix.shape) != metadata["shape"]:
            raise ValueError("Cache matrix shape mismatch.")

        return matrix

    def store(self, inputs, matrix, n_universes, provenance=None):
        """Publish a validated cache entry atomically."""
        key = self.fingerprint(inputs)
        entry = self.directory / key

        matrix = np.asarray(matrix, dtype=np.float64)
        self.validate(matrix, n_universes)

        if entry.exists():
            existing = self.load(inputs, n_universes)

            if not np.array_equal(existing, matrix):
                raise ValueError("Conflicting cache matrices.")

            return existing

        temporary = Path(
            tempfile.mkdtemp(
                prefix=".life-cache-",
                dir=self.directory,
            )
        )

        try:
            path = temporary / "times.npy"
            np.save(path, matrix, allow_pickle=False)

            metadata = {
                "schema_version": self.SCHEMA_VERSION,
                "fingerprint": key,
                "inputs": inputs,
                "shape": list(matrix.shape),
                "dtype": "float64",
                "unit": "s",
                "matrix_sha256": self.sha256_file(path),
                "provenance": provenance,
            }

            (temporary / "metadata.json").write_text(
                json.dumps(
                    metadata,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )

            try:
                os.rename(temporary, entry)
            except OSError:
                if not entry.is_dir():
                    raise

            existing = self.load(inputs, n_universes)

            if not np.array_equal(existing, matrix):
                raise ValueError("Conflicting concurrent cache matrices.")

            return existing

        finally:
            if temporary.exists():
                shutil.rmtree(temporary)


SECONDS_PER_DAY = 86400.0


# Keep a shared function for the temporal manifest and its callers.
file_sha256 = LIFEDetectionCache.sha256_file


# These modules consume the archive, rather than determining its physical rates.
# Keep the same scope for portable manifests and historical archive migration.
_TEMPORAL_CONSUMERS = {
    "util/LIFEScheduling.py",
    "util/LIFEDetectionCache.py",
    "SurveySimulation/LIFESurveySimulation.py",
}
_TEMPORAL_FILE_SUFFIXES = {
    ".py",
    ".fits",
    ".csv",
    ".json",
    ".gz",
    ".mat",
    ".txt",
    ".votable",
    ".yaml",
    ".yml",
    ".npy",
    ".npz",
    ".dat",
    ".pkl",
    ".h5",
    ".hdf5",
}


def temporal_physics_file(relative):
    """Identify package sources and data included in a temporal fingerprint.

    Args:
        relative (str or pathlib.Path): Path relative to the EXOSIMS package.

    Returns:
        bool: Whether the package file contributes to the fingerprint.
    """
    path = Path(relative)
    return (
        path.as_posix() not in _TEMPORAL_CONSUMERS
        and not any(
            part.startswith(".") or part == "__pycache__" for part in path.parts
        )
        and path.suffix.lower() in _TEMPORAL_FILE_SUFFIXES
    )


def temporal_physics_hashes():
    """Hash installed EXOSIMS sources and bundled data, without Git.

    Returns:
        dict: Package-relative filenames and SHA-256 digests.
    """
    root = Path(__file__).resolve().parents[1]
    return {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and temporal_physics_file(path.relative_to(root))
    }


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path):
    return json.loads(Path(path).read_text())


@dataclass(frozen=True)
class TemporalWindow:
    """Piecewise-linear information rates over a single visibility window.

    Args:
        times (numpy.ndarray): Node epochs in mission days.
        rates (numpy.ndarray): Squared-SNR rates per second and planet.

    Attributes:
        times (numpy.ndarray): Ordered node epochs.
        rates (numpy.ndarray): Node information rates.
    """

    times: np.ndarray
    rates: np.ndarray

    def _segments(self, start, end):
        _require(
            np.isfinite(start)
            and np.isfinite(end)
            and self.times[0] <= start <= end <= self.times[-1],
            "Science exposure outside one cache window.",
        )
        for j in range(len(self.times) - 1):
            a, b = self.times[j : j + 2]
            left, right = max(start, a), min(end, b)
            if right <= left:
                continue
            r0, r1 = self.rates[j : j + 2]
            q0 = r0 + (r1 - r0) * ((left - a) / (b - a))
            q1 = r0 + (r1 - r0) * ((right - a) / (b - a))
            yield left, right, np.maximum(q0, 0), np.maximum(q1, 0)

    def information(self, start, exposure):
        """Integrate over one supported science interval.

        Args:
            start (float): Science start in mission days.
            exposure (float): Exposure in days.

        Returns:
            numpy.ndarray: Integrated squared SNR per planet.
        """
        _require(np.isfinite(exposure) and exposure >= 0, "Invalid exposure.")
        result = np.zeros(self.rates.shape[1])
        for left, right, q0, q1 in self._segments(start, start + exposure):
            result += (q0 + q1) * (0.5 * SECONDS_PER_DAY * (right - left))
        return result


@dataclass(frozen=True)
class TemporalStar:
    """Aligned temporal planning information for one target.

    Args:
        star_index (int): Cache catalog index.
        ppop_star_id (int): P-Pop star identifier.
        name (str): Target name.
        universe_ids (numpy.ndarray): Ordered universe identities.
        offsets (numpy.ndarray): Planet-row offsets per universe.
        owner_ids (numpy.ndarray): Universe ID per planet.
        planet_slots (numpy.ndarray): Within-universe planet slot.
        windows (tuple): Temporal information windows.

    Attributes:
        star_index (int): Cache catalog index.
        ppop_star_id (int): P-Pop star identifier.
        name (str): Target name.
        universe_ids (numpy.ndarray): Ordered universe identities.
        offsets (numpy.ndarray): Planet-row offsets.
        owner_ids (numpy.ndarray): Planet universe identities.
        planet_slots (numpy.ndarray): Within-universe planet slots.
        windows (tuple): Temporal information windows.
    """

    star_index: int
    ppop_star_id: int
    name: str
    universe_ids: np.ndarray
    offsets: np.ndarray
    owner_ids: np.ndarray
    planet_slots: np.ndarray
    windows: tuple

    def window_at(self, start):
        """Find the unique window covering an epoch.

        Args:
            start (float): Science start in mission days.

        Returns:
            TemporalWindow: Matching window.
        """
        matches = [w for w in self.windows if w.times[0] <= start <= w.times[-1]]
        _require(len(matches) == 1, "Start outside a unique cache window.")
        return matches[0]

    def integrated_snr(self, start, exposure):
        """Integrate per-planet SNR.

        Args:
            start (float): Science start in days.
            exposure (float): Science exposure in days.

        Returns:
            numpy.ndarray: Integrated SNR per planet.
        """
        return np.sqrt(self.window_at(start).information(start, exposure))

    def counts(self, start, exposure, snr):
        """Count threshold crossings in each planning universe.

        Args:
            start (float): Science start in days.
            exposure (float): Science exposure in days.
            snr (float): Detection threshold.

        Returns:
            numpy.ndarray: Per-universe planet counts.
        """
        _require(np.isfinite(snr) and snr > 0, "Invalid SNR threshold.")
        detected = self.integrated_snr(start, exposure) >= snr
        return np.bincount(self.owner_ids[detected], minlength=len(self.universe_ids))


class LIFETemporalDetectionCache:
    """Verify manifest and all checkpoint identities; lazily verify/load shards.

    An expected config hash is mandatory. This verifies the selected cache,
    not by itself the compatibility of an arbitrary live mission. Schema 1
    is retained for archive inspection; live missions require schema 2.
    """

    def __init__(self, directory, *, expected_config_hash, max_loaded_stars=16):
        self.directory = Path(directory).expanduser().resolve()
        _require(
            isinstance(max_loaded_stars, int) and max_loaded_stars > 0,
            "Invalid LRU capacity.",
        )
        self.max_loaded_stars = max_loaded_stars
        self._loaded = OrderedDict()
        m = _json(self.directory / "manifest.json")
        p = m["provenance"]
        encoded = json.dumps(
            p, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        config_hash = hashlib.sha256(encoded).hexdigest()
        _require(
            m["status"] == "passed"
            and m["config_hash"] == config_hash
            and config_hash == expected_config_hash,
            "Cache provenance mismatch.",
        )
        _require(
            p["schema"] in (1, 2) and p["planet_geometry"] == "fixed",
            "Unsupported temporal cache schema or geometry.",
        )
        self.config_hash = config_hash
        self.provenance = p
        self.n_universes = int(p["universes"])
        self.n_stars = int(p["stars"])
        self.nodes = int(p["nodes_per_window"])
        _require(
            self.n_universes > 0 and self.n_stars > 0 and self.nodes >= 2,
            "Invalid manifest dimensions.",
        )
        inputs = p["inputs"]
        self.population_sha256 = inputs["specs.completeness_specs.ppop_catalog"][
            "sha256"
        ]
        self.catalog_sha256 = inputs["specs.catalogpath"]["sha256"]
        _require(
            file_sha256(self.directory / "input_specs.json")
            == inputs["mission_specs"]["sha256"],
            "Mission specs hash mismatch.",
        )
        self._index = {}
        totals = {"planets": 0, "windows": 0, "observable_stars": 0}
        for index in range(self.n_stars):
            c = _json(self.directory / "checkpoints" / f"star_{index:03d}.json")
            _require(
                c["config_hash"] == config_hash
                and c["star_index"] == index
                and c["population_sha256"] == self.population_sha256
                and c["universes"] == self.n_universes
                and c["nodes"] == self.nodes
                and c["quality_pass"] is True
                and c["population_planets"] == m["summary"]["planets"]
                and c["planets"] >= 0
                and c["windows"] >= 0,
                f"Invalid checkpoint for star {index}.",
            )
            sid = int(c["ppop_star_id"])
            _require(sid >= 0 and sid not in self._index, "Duplicate P-Pop star ID.")
            self._index[sid] = c
            totals["planets"] += c["planets"]
            totals["windows"] += c["windows"]
            totals["observable_stars"] += int(c["windows"] > 0)
        summary = m["summary"]
        _require(
            summary["completed_stars"] == self.n_stars
            and summary["total_stars"] == self.n_stars
            and all(summary[k] == v for k, v in totals.items())
            and not summary["failed_accuracy_stars"]
            and summary["max_error_pct"] <= p["accuracy_gate_pct"],
            "Incomplete or inconsistent cache summary.",
        )

    def validate_physics(self):
        """Require a portable manifest and matching installed physical code."""
        _require(
            self.provenance["schema"] == 2,
            "Legacy temporal cache: verify and migrate outside EXOSIMS first.",
        )
        expected = self.provenance.get("physics_sha256")
        _require(
            isinstance(expected, dict)
            and bool(expected)
            and expected == temporal_physics_hashes(),
            "Temporal cache physical implementation or bundled data differs.",
        )

    def geometry_support(self, names, horizon):
        """Validate portable geometry coverage for the selected targets.

        Args:
            names (array-like): Unique live target names.
            horizon (float): Mission duration in days.
        """
        geometry = self.provenance["inputs"].get("geometry", {})
        path = Path(geometry.get("path", ""))
        _require(not path.is_absolute(), "Temporal geometry path must be relative.")
        path = (self.directory / path).resolve()
        _require(
            path.is_relative_to(self.directory)
            and path.is_file()
            and file_sha256(path) == geometry.get("sha256"),
            "Temporal cache geometry file is unavailable or changed.",
        )
        with np.load(path, allow_pickle=False) as data:
            days = np.asarray(data["days"], dtype=float)
            cached = np.asarray(data["names"], dtype=str)
        names = np.asarray(names, dtype=str)
        _require(
            days.ndim == cached.ndim == names.ndim == 1
            and days.size >= 2
            and np.all(np.isfinite(days))
            and np.all(np.diff(days) > 0)
            and np.isfinite(horizon)
            and horizon > 0
            and days[0] <= 1e-9
            and days[-1] >= horizon - 1e-9
            and len(set(cached)) == cached.size
            and len(set(names)) == names.size
            and set(names) <= set(cached)
            and {c["star"] for c in self._index.values()} <= set(cached),
            "Mission outside validated temporal geometry support.",
        )

    @property
    def star_ids(self):
        """Return the tuple of cached P-Pop star IDs."""
        return tuple(self._index)

    def load(self, ppop_star_id, *, name=None):
        """Verify and load one temporal shard without altering cache files.

        Args:
            ppop_star_id (int): P-Pop star identifier.
            name (str or None): Optional expected target name.

        Returns:
            TemporalStar: Read-only temporal planning information.
        """
        sid = int(ppop_star_id)
        c = self._index[sid]
        if name is not None:
            _require(str(name) == c["star"], "Star name does not match cache.")
        if sid in self._loaded:
            self._loaded.move_to_end(sid)
            return self._loaded[sid]
        index = c["star_index"]
        path = self.directory / "cache" / f"star_{index:03d}_nodes_{self.nodes}.npz"
        _require(
            path.stat().st_size == c["bytes"] and file_sha256(path) == c["sha256"],
            f"Corrupt temporal shard {index}.",
        )
        with np.load(path, allow_pickle=False) as data:
            expected = {
                "star_index",
                "ppop_star_id",
                "star_name",
                "window_count",
                "universe_ids",
                "offsets",
                "owner_ids",
                "planet_slots",
            }
            for j in range(c["windows"]):
                expected.update((f"times_{j}", f"rates_{j}"))
            _require(set(data.files) == expected, "Unexpected shard fields.")
            for key, value in (
                ("star_index", index),
                ("ppop_star_id", sid),
                ("star_name", c["star"]),
                ("window_count", c["windows"]),
            ):
                _require(
                    data[key].shape == () and data[key].item() == value,
                    f"Shard metadata mismatch: {key}.",
                )
            ids, offsets, owners, slots = (
                data[k]
                for k in ("universe_ids", "offsets", "owner_ids", "planet_slots")
            )
            n, size = self.n_universes, c["planets"]
            _require(
                all(a.dtype == np.int64 for a in (ids, offsets, owners, slots))
                and np.array_equal(ids, np.arange(n))
                and offsets.shape == (n + 1,)
                and offsets[0] == 0
                and offsets[-1] == size
                and np.all(np.diff(offsets) >= 0)
                and owners.shape == slots.shape == (size,),
                "Invalid universe offsets or IDs.",
            )
            _require(
                np.array_equal(owners, np.repeat(ids, np.diff(offsets)))
                and np.array_equal(
                    slots, np.arange(size) - np.repeat(offsets[:-1], np.diff(offsets))
                ),
                "Universe ownership or slot order mismatch.",
            )
            windows = []
            for j in range(c["windows"]):
                t, r = data[f"times_{j}"], data[f"rates_{j}"]
                _require(
                    t.dtype == r.dtype == np.float64
                    and t.shape == (self.nodes,)
                    and r.shape == (self.nodes, size)
                    and np.all(np.isfinite(t))
                    and t[0] >= 0
                    and np.all(np.diff(t) > 0)
                    and np.all(np.isfinite(r))
                    and np.all(r >= 0)
                    and (not windows or t[0] > windows[-1].times[-1]),
                    "Invalid temporal window or information rates.",
                )
                t.setflags(write=False)
                r.setflags(write=False)
                windows.append(TemporalWindow(t, r))
        for a in (ids, offsets, owners, slots):
            a.setflags(write=False)
        result = TemporalStar(
            index, sid, c["star"], ids, offsets, owners, slots, tuple(windows)
        )
        self._loaded[sid] = result
        if len(self._loaded) > self.max_loaded_stars:
            self._loaded.popitem(last=False)
        return result
