"""Persistent storage for LIFE population detection-time matrices."""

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
