"""LIFE observatory with a Sun--Earth L2 halo orbit and ideal array geometry."""

from numbers import Real

import astropy.units as u
import numpy as np

from EXOSIMS.Observatory.ObservatoryL2Halo import ObservatoryL2Halo


class LIFEObservatory(ObservatoryL2Halo):
    """Model an L2 observatory with a configurable projected LIFE X-array.

    Collector coordinates lie in the target's tangent sky plane. They describe
    ideal projected geometry, not the three-dimensional spacecraft formation.
    Collector ordering matches the double-Bracewell phase convention:
    (-x, -y), (-x, +y), (+x, -y), (+x, +y).

    Inherited constructor options and attributes are documented in the parent class.

    Args:
        nulling_baseline (float or astropy.units.Quantity):
            Default short baseline; unitless inputs are metres.
        baseline_ratio (float):
            Default imaging-to-nulling baseline ratio.
        nulling_baseline_range (tuple or None):
            Inclusive short-baseline bounds, metres for unitless inputs; None
            disables the constraint.
        imaging_baseline_range (tuple or None):
            Inclusive imaging-baseline bounds, metres for unitless inputs; None
            disables the constraint.
        **specs (dict):
            Parent ObservatoryL2Halo configuration; settling time defaults to zero
            pending calibration.

    Attributes:
        nulling_baseline (astropy.units.Quantity):
            Default short baseline in metres.
        baseline_ratio (float):
            Imaging-to-nulling baseline ratio.
        imaging_baseline (astropy.units.Quantity):
            Default long baseline in metres.
        nulling_baseline_range (tuple or None):
            Validated short-baseline bounds.
        imaging_baseline_range (tuple or None):
            Validated long-baseline bounds.
    """

    @staticmethod
    def _positive_length(value: float | u.Quantity, name: str) -> u.Quantity:
        """Convert a scalar length to metres and require a finite positive value.

        Args:
            value (float or astropy.units.Quantity):
                Scalar length, metres for unitless input.
            name (str):
                Parameter name for error messages.

        Returns:
            astropy.units.Quantity:
                Finite positive length in metres.
        """
        if isinstance(value, u.Quantity):
            try:
                length = value.to(u.m)
            except u.UnitConversionError as exc:
                raise ValueError(f"{name} must have length units.") from exc
        elif isinstance(value, Real) and not isinstance(value, bool):
            length = float(value) * u.m
        else:
            raise TypeError(f"{name} must be a real scalar or length Quantity.")

        if (
            not length.isscalar
            or not np.isfinite(length.to_value(u.m))
            or length <= 0 * u.m
        ):
            raise ValueError(f"{name} must be finite, scalar, and positive.")
        return length

    @staticmethod
    def _positive_ratio(value: float) -> float:
        """Validate a positive, dimensionless baseline ratio.

        Args:
            value (float):
                Dimensionless ratio.

        Returns:
            float:
                Finite positive ratio.
        """
        if not isinstance(value, Real) or isinstance(value, bool):
            raise TypeError("baseline_ratio must be a real scalar.")
        ratio = float(value)
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("baseline_ratio must be finite and positive.")
        return ratio

    @classmethod
    def _length_range(
        cls,
        bounds: tuple[float | u.Quantity, float | u.Quantity] | None,
        name: str,
    ) -> tuple[u.Quantity, u.Quantity] | None:
        """Validate an optional inclusive interval of physical lengths.

        Args:
            bounds (tuple or None):
                Inclusive length endpoints, or None.
            name (str):
                Parameter name for error messages.

        Returns:
            tuple or None:
                Validated lower and upper lengths in metres, or None.
        """
        if bounds is None:
            return None
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise TypeError(f"{name} must be a pair (minimum, maximum) or None.")
        minimum = cls._positive_length(bounds[0], f"{name} minimum")
        maximum = cls._positive_length(bounds[1], f"{name} maximum")
        if minimum > maximum:
            raise ValueError(f"{name} minimum cannot exceed its maximum.")
        return minimum, maximum

    @classmethod
    def _validate_baselines(
        cls,
        nulling_baseline,
        baseline_ratio,
        nulling_baseline_range,
        imaging_baseline_range,
        *,
        default=False,
    ):
        """Validate the shared array configuration and its inclusive bounds.

        Args:
            nulling_baseline (float or astropy.units.Quantity): Short baseline.
            baseline_ratio (float): Imaging-to-nulling ratio.
            nulling_baseline_range (tuple or None): Allowed short baselines.
            imaging_baseline_range (tuple or None): Allowed imaging baselines.
            default (bool): Use constructor-specific error messages.

        Returns:
            tuple: Nulling length, ratio, imaging length, and validated ranges.
        """
        baseline = cls._positive_length(nulling_baseline, "nulling_baseline")
        ratio = cls._positive_ratio(baseline_ratio)
        imaging_baseline = baseline * ratio
        nulling_range = cls._length_range(
            nulling_baseline_range, "nulling_baseline_range"
        )
        imaging_range = cls._length_range(
            imaging_baseline_range, "imaging_baseline_range"
        )
        for name, length, bounds in (
            ("nulling", baseline, nulling_range),
            ("imaging", imaging_baseline, imaging_range),
        ):
            if bounds is not None and not bounds[0] <= length <= bounds[1]:
                label = (
                    f"Default {name}_baseline"
                    if default
                    else f"Requested {name} baseline"
                )
                raise ValueError(f"{label} is outside its allowed range.")
        return baseline, ratio, imaging_baseline, nulling_range, imaging_range

    def __init__(
        self,
        nulling_baseline: float | u.Quantity = 14.5,
        baseline_ratio: float = 6.0,
        nulling_baseline_range: tuple[float | u.Quantity, float | u.Quantity] | None = (
            10.0,
            100.0,
        ),
        imaging_baseline_range: (
            tuple[float | u.Quantity, float | u.Quantity] | None
        ) = None,
        **specs,
    ) -> None:
        """Configure the array, validate allowed baselines, and initialize L2.

        Args:
            nulling_baseline (float or astropy.units.Quantity):
                Default short baseline; unitless inputs are metres.
            baseline_ratio (float):
                Default imaging-to-nulling baseline ratio.
            nulling_baseline_range (tuple or None):
                Inclusive short-baseline bounds, metres for unitless inputs; None
                disables the constraint.
            imaging_baseline_range (tuple or None):
                Inclusive imaging-baseline bounds, metres for unitless inputs; None
                disables the constraint.
            **specs (dict):
                Parent ObservatoryL2Halo configuration; settling time defaults to zero
                pending calibration.
        """
        baseline, ratio, imaging_baseline, nulling_range, imaging_range = (
            self._validate_baselines(
                nulling_baseline,
                baseline_ratio,
                nulling_baseline_range,
                imaging_baseline_range,
                default=True,
            )
        )

        specs.setdefault("settlingTime", 0.0)
        super().__init__(**specs)

        self.nulling_baseline = baseline
        self.baseline_ratio = ratio
        self.imaging_baseline = imaging_baseline
        self.nulling_baseline_range = nulling_range
        self.imaging_baseline_range = imaging_range

        self._outspec["haloStartTime"] = self.haloStartTime.to_value(u.day)
        self._outspec["nulling_baseline"] = baseline.to_value(u.m)
        self._outspec["baseline_ratio"] = ratio
        self._outspec["nulling_baseline_range"] = (
            None
            if nulling_range is None
            else [limit.to_value(u.m) for limit in nulling_range]
        )
        self._outspec["imaging_baseline_range"] = (
            None
            if imaging_range is None
            else [limit.to_value(u.m) for limit in imaging_range]
        )

    def get_collector_positions(
        self,
        rotation_angles: u.Quantity = 0.0 * u.deg,
        *,
        nulling_baseline: float | u.Quantity | None = None,
        baseline_ratio: float | None = None,
    ) -> u.Quantity:
        """Return ordered four-collector coordinates for requested configurations.

        Coordinates are projected onto the target tangent sky plane. The origin
        is the array centroid. Positive rotations are counterclockwise about
        the line of sight. The x-axis spans the nulling baseline; the y-axis
        spans the imaging baseline. No physical maneuver time is calculated.

        Args:
            rotation_angles (astropy.units.Quantity):
                Scalar or nonempty 1D array of rotation angles.
            nulling_baseline (float or astropy.units.Quantity, optional):
                Baseline used in this calculation, or the configured default.
            baseline_ratio (float, optional):
                Imaging-to-nulling ratio used in this calculation, or default.

        Returns:
            astropy.units.Quantity:
                Collector positions with shape (n_rotations, 4, 2), in metres.

        Raises:
            TypeError:
                If arguments have unsupported types.
            ValueError:
                If arguments are invalid or requested baselines exceed limits.
        """
        return self.calculate_collector_positions(
            rotation_angles,
            nulling_baseline=(
                self.nulling_baseline if nulling_baseline is None else nulling_baseline
            ),
            baseline_ratio=(
                self.baseline_ratio if baseline_ratio is None else baseline_ratio
            ),
            nulling_baseline_range=self.nulling_baseline_range,
            imaging_baseline_range=self.imaging_baseline_range,
        )

    @classmethod
    def calculate_collector_positions(
        cls,
        rotation_angles: u.Quantity,
        *,
        nulling_baseline: float | u.Quantity,
        baseline_ratio: float,
        nulling_baseline_range: tuple[float | u.Quantity, float | u.Quantity] | None,
        imaging_baseline_range: tuple[float | u.Quantity, float | u.Quantity] | None,
    ) -> u.Quantity:
        """Calculate projected X-array geometry without observatory state.

        The array centroid is the origin. The x-axis spans the nulling
        baseline and the y-axis spans the imaging baseline before rotation.
        Positive rotations are counterclockwise about the line of sight.

        Args:
            rotation_angles (astropy.units.Quantity):
                Scalar or nonempty 1D array of rotation angles.
            nulling_baseline (float or astropy.units.Quantity):
                Short baseline, in metres for unitless inputs.
            baseline_ratio (float):
                Imaging-to-nulling baseline ratio.
            nulling_baseline_range (tuple or None):
                Inclusive short-baseline bounds, in metres for unitless
                inputs. None disables the constraint.
            imaging_baseline_range (tuple or None):
                Inclusive imaging-baseline bounds, in metres for unitless
                inputs. None disables the constraint.

        Returns:
            astropy.units.Quantity:
                Collector positions with shape (n_rotations, 4, 2),
                in metres.

        Raises:
            TypeError:
                If arguments have unsupported types.
            ValueError:
                If arguments are invalid or requested baselines exceed limits.

        Notes:
            All geometry parameters are explicit so that reference
            calculations can be performed before Observatory initialization
            without introducing independent configuration defaults.
        """
        if not isinstance(rotation_angles, u.Quantity):
            raise TypeError("rotation_angles must be an Astropy Quantity.")
        try:
            angles = np.atleast_1d(rotation_angles.to_value(u.rad))
        except u.UnitConversionError as exc:
            raise ValueError("rotation_angles must have angular units.") from exc
        if angles.ndim != 1 or angles.size == 0 or not np.all(np.isfinite(angles)):
            raise ValueError("rotation_angles must be a nonempty, finite 1D array.")

        baseline, _, imaging_baseline, _, _ = cls._validate_baselines(
            nulling_baseline,
            baseline_ratio,
            nulling_baseline_range,
            imaging_baseline_range,
        )

        half_null = baseline.to_value(u.m) / 2.0
        half_imaging = imaging_baseline.to_value(u.m) / 2.0
        reference = np.array(
            [
                [-half_null, -half_imaging],
                [-half_null, half_imaging],
                [half_null, -half_imaging],
                [half_null, half_imaging],
            ],
            dtype=float,
        )

        cosine = np.cos(angles)[:, None]
        sine = np.sin(angles)[:, None]
        x = reference[None, :, 0]
        y = reference[None, :, 1]
        positions = np.stack((cosine * x - sine * y, sine * x + cosine * y), axis=-1)
        return positions * u.m
