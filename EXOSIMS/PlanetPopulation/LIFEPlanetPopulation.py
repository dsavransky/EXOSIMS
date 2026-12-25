"""EXOSIMS PlanetPopulation adapter for fixed P-Pop catalogs.

Provides catalog metadata and physical planetary-system snapshots without
implementing the Kammerer-Quanz P-Pop generator or occurrence-rate PDFs.
"""

import csv
import hashlib
from pathlib import Path

import astropy.units as u
import numpy as np

from EXOSIMS.Prototypes.PlanetPopulation import PlanetPopulation
from EXOSIMS.util.LIFEPopulationCatalog import (
    get_population_preset,
    resolve_ppop_catalog,
)


def ppop_sky_positions(radius_au, inclination, node, argument, distance_pc):
    """Project P-Pop orbital coordinates onto the sky.

    Args:
        radius_au (numpy.ndarray): Orbital radii in AU.
        inclination (numpy.ndarray): Inclinations in radians.
        node (numpy.ndarray): Ascending-node longitudes in radians.
        argument (numpy.ndarray): Periapsis argument plus anomaly in radians.
        distance_pc (numpy.ndarray): Host distances in parsecs.

    Returns:
        astropy.units.Quantity: Sky positions in radians, shape (n_planets, 2).
    """
    ci = np.cos(inclination)
    x = radius_au * (
        np.cos(node) * np.cos(argument) - np.sin(node) * np.sin(argument) * ci
    )
    y = radius_au * (
        np.sin(node) * np.cos(argument) + np.cos(node) * np.sin(argument) * ci
    )
    return (np.column_stack((x / distance_pc, y / distance_pc)) * u.arcsec).to(u.rad)


class LIFEPlanetPopulation(PlanetPopulation):
    """Expose fixed-catalog metadata and planetary systems to EXOSIMS.

    Physical planetary data are loaded on demand and indexed by original
    P-Pop universe and stellar identifiers.

    Inherited constructor options and attributes are documented in the parent class.

    Args:
        ppop_catalog (str or pathlib.Path):
            Path to the original P-Pop text catalog used by LIFESimulatedUniverse.
        ppop_total_universes (int):
            Number of generated universes, including empty ones.
        ppop_nstars (int):
            Number of generating stars per universe, before target filtering.
        ppop_star_names (list of str or None):
            Original generating-star names, ordered by P-Pop Nstar identifier.
            Required to identify generating stars without any planet records.
        **specs (dict):
            Configuration passed to the inherited EXOSIMS module.

    Attributes:
        ppop_catalog (str):
            Absolute catalog path.
        ppop_total_universes (int):
            Total universe count.
        ppop_nstars (int):
            Original generating star count.
        ppop_planet_count (int):
            Number of catalog planet records.
        ppop_nonempty_universes (int):
            Number of universe identifiers containing planet records.
        ppop_empirical_eta (float):
            Planet records divided by total universes and generating stars.
        ppop_sha256 (str):
            SHA-256 checksum of the source catalog.

    Notes:
        The reported eta is the *empirical* mean planet count per generating
        star, not an estimate of the underlying P-Pop occurrence-rate PDF.
        Reported parameter ranges are observed minima/maxima, not sampling priors.
        Generation and distribution methods are explicitly unsupported.
    """

    _modtype = "PlanetPopulation"

    def __init__(
        self,
        ppop_catalog=None,
        ppop_total_universes=None,
        ppop_nstars=None,
        ppop_star_names=None,
        **specs,
    ):
        """Initialize fixed P-Pop catalog metadata without resampling.

        Args:
            ppop_catalog (str or pathlib.Path):
                Path to the original P-Pop text catalog used by LIFESimulatedUniverse.
            ppop_total_universes (int):
                Number of generated universes, including empty ones.
            ppop_nstars (int):
                Number of generating stars per universe, before target filtering.
            ppop_star_names (list of str or None):
                Original generating-star names, indexed by P-Pop Nstar.
            **specs (dict):
                Configuration passed to the inherited EXOSIMS module.
        """
        if ppop_catalog is None:
            raise ValueError("ppop_catalog is required.")

        preset = get_population_preset(ppop_catalog)
        if preset is not None:
            if ppop_total_universes is None:
                ppop_total_universes = preset.total_universes
            if ppop_nstars is None:
                ppop_nstars = preset.nstars

        for name, number in (
            ("ppop_total_universes", ppop_total_universes),
            ("ppop_nstars", ppop_nstars),
        ):
            if (
                isinstance(number, (bool, np.bool_))
                or not isinstance(number, (int, np.integer))
                or number < 1
            ):
                raise ValueError(f"{name} must be a positive integer.")

        if preset is not None and (
            ppop_total_universes != preset.total_universes
            or ppop_nstars != preset.nstars
        ):
            raise ValueError("P-Pop counts disagree with the population preset.")

        # Avoid silently replacing catalog statistics with a different
        # model's occurrence rate, sampling ranges or orbit scaling.
        forbidden = {
            "eta",
            "arange",
            "erange",
            "Irange",
            "Orange",
            "wrange",
            "prange",
            "Rprange",
            "Mprange",
            "scaleOrbits",
            "constrainOrbits",
        }
        collision = forbidden.intersection(specs)
        if collision:
            raise ValueError(
                "Catalog-driven LIFEPlanetPopulation does not accept "
                f"sampling overrides: {sorted(collision)}"
            )

        path = resolve_ppop_catalog(ppop_catalog, specs.get("downloadsdir"))

        self.ppop_catalog = str(path)
        self._ppop_catalog_identifier = ppop_catalog if preset is not None else None
        self.ppop_total_universes = int(ppop_total_universes)
        self.ppop_nstars = int(ppop_nstars)

        self.ppop_star_names = None

        if ppop_star_names is not None:
            if not isinstance(ppop_star_names, (list, tuple, np.ndarray)):
                raise TypeError("ppop_star_names must be a sequence of names.")

            if len(ppop_star_names) != self.ppop_nstars:
                raise ValueError(
                    "ppop_star_names must contain one name per generating star."
                )

            self.ppop_star_names = list(ppop_star_names)

            normalized_names = [
                self._normalize_star_name(name) for name in self.ppop_star_names
            ]

            if len(set(normalized_names)) != self.ppop_nstars:
                raise ValueError("Duplicate normalized P-Pop generating-star names.")

        columns = {
            "Nuniverse",
            "Nstar",
            "name",
            "ap",
            "ep",
            "ip",
            "Omegap",
            "omegap",
            "AgeomVIS",
            "Rp",
            "Mp",
        }
        observed = {
            column: [np.inf, -np.inf]
            for column in ("ap", "ep", "ip", "Omegap", "omegap", "AgeomVIS", "Rp", "Mp")
        }
        source_names = {}
        count = 0
        seen_universes = set()

        digest = hashlib.sha256()
        for row in LIFEPlanetPopulation._read_ppop_rows(
            path,
            required=columns,
            missing_header="Missing first P-Pop header line.",
            digest=digest,
        ):
            universe_id = int(row["Nuniverse"])
            star_id = int(row["Nstar"])
            if not 0 <= universe_id < self.ppop_total_universes:
                raise ValueError("P-Pop universe ID outside configured range.")
            if not 0 <= star_id < self.ppop_nstars:
                raise ValueError("P-Pop star index outside configured range.")
            star_name = self._normalize_star_name(row["name"])

            if star_id in source_names and source_names[star_id] != star_name:
                raise ValueError("Inconsistent P-Pop Nstar-to-name mapping.")

            source_names[star_id] = star_name

            for column, bounds in observed.items():
                value = float(row[column])
                if not np.isfinite(value):
                    raise ValueError(f"Invalid P-Pop {column} value.")
                if column in ("ap", "Rp", "Mp") and value <= 0:
                    raise ValueError(f"Nonphysical P-Pop {column} value.")
                if column == "ep" and not 0 <= value < 1:
                    raise ValueError("Nonphysical P-Pop eccentricity.")
                if column == "AgeomVIS" and not 0 <= value <= 1:
                    raise ValueError("Nonphysical visible geometric albedo.")
                bounds[0] = min(bounds[0], value)
                bounds[1] = max(bounds[1], value)
            count += 1
            seen_universes.add(universe_id)

        if count == 0:
            raise ValueError("Catalog contains no planets; eta cannot be derived.")

        if len(set(source_names.values())) != len(source_names):
            raise ValueError("One P-Pop star name maps to multiple Nstar identifiers.")

        if preset is not None and (
            count != preset.planet_count or len(source_names) != preset.nstars
        ):
            raise ValueError("P-Pop records disagree with the population preset.")

        if self.ppop_star_names is not None:
            for star_id, name in source_names.items():
                if normalized_names[star_id] != name:
                    raise ValueError(
                        "Explicit generating-star mapping disagrees with "
                        f"P-Pop records for Nstar={star_id}."
                    )

            source_names = dict(enumerate(normalized_names))

        self._ppop_star_names_by_id = dict(source_names)
        self._ppop_star_ids_by_name = {
            name: star_id for star_id, name in source_names.items()
        }

        self.ppop_planet_count = count
        self.ppop_nonempty_universes = len(seen_universes)
        self.ppop_empirical_eta = count / (self.ppop_total_universes * self.ppop_nstars)

        self.ppop_sha256 = digest.hexdigest()
        if preset is not None and self.ppop_sha256 != preset.sha256:
            raise ValueError("P-Pop population preset SHA-256 mismatch.")

        # Constructor values are observed catalog bounds, not a P-Pop PDF.
        # Do not call the inherited distribution methods: overridden below.
        super().__init__(
            arange=observed["ap"],
            erange=observed["ep"],
            Irange=np.rad2deg(observed["ip"]),
            Orange=np.rad2deg(observed["Omegap"]),
            wrange=np.rad2deg(observed["omegap"]),
            prange=observed["AgeomVIS"],
            Rprange=observed["Rp"],
            Mprange=observed["Mp"],
            eta=self.ppop_empirical_eta,
            scaleOrbits=False,
            constrainOrbits=False,
            **specs,
        )
        # Preserve catalog-derived population parameters as metadata
        # rather than independent sampling inputs.
        self._outspec["ppop_empirical_parameters"] = {
            name: self._outspec.pop(name) for name in sorted(forbidden)
        }

        self._outspec["ppop_sha256"] = self.ppop_sha256
        self._outspec["ppop_planet_count"] = self.ppop_planet_count
        self._outspec["ppop_nonempty_universes"] = self.ppop_nonempty_universes
        self._outspec["ppop_empirical_eta"] = self.ppop_empirical_eta
        self._outspec["ppop_ranges_are_empirical"] = True
        self._outspec["ppop_verified_star_count"] = len(self._ppop_star_names_by_id)

    @staticmethod
    def _normalize_star_name(name):
        """Normalize a stellar identifier for catalog matching.

        Args:
            name (str):
                Original stellar identifier.

        Returns:
            str:
                Case-insensitive identifier without whitespace.
        """
        if not isinstance(name, str):
            raise TypeError("Stellar identifiers must be strings.")

        normalized = "".join(name.split()).casefold()

        if not normalized:
            raise ValueError("Empty P-Pop host-star name.")

        return normalized

    def get_ppop_star_id(self, name):
        """Resolve a stellar name to its original P-Pop identifier.

        Args:
            name (str):
                Stellar identifier from the EXOSIMS TargetList.

        Returns:
            int:
                Original P-Pop Nstar identifier.

        Raises:
            ValueError:
                The stellar identifier cannot be verified against the
                planetary catalog or explicit generating-star mapping.
        """
        normalized = self._normalize_star_name(name)

        if normalized not in self._ppop_star_ids_by_name:
            raise ValueError(
                f"Unverified P-Pop stellar identifier: {name!r}. "
                "Provide the original generating-star mapping if required."
            )

        return self._ppop_star_ids_by_name[normalized]

    @staticmethod
    def _read_ppop_rows(
        catalog_path,
        *,
        required=None,
        missing_header="P-Pop catalog has no first header.",
        digest=None,
    ):
        """Read planetary records from a complete P-Pop catalog.

        Args:
            catalog_path (str or pathlib.Path):
                Original P-Pop text catalog.
            required (set of str or None):
                Required columns; None requests the full physical catalog.
            missing_header (str):
                Error message for a missing first header line.
            digest (hashlib hash object or None):
                Hash updated with the exact UTF-8 bytes consumed by the parser.

        Yields:
            dict:
                One original planetary record.

        Raises:
            ValueError:
                The catalog header is missing required planetary properties.
        """
        if required is None:
            required = {
                "Nuniverse",
                "Nstar",
                "name",
                "Rp",
                "Mp",
                "Porb",
                "ap",
                "ep",
                "ip",
                "Omegap",
                "omegap",
                "thetap",
                "rp",
                "AngSep",
                "Abond",
                "AgeomVIS",
                "AgeomMIR",
                "Tp",
                "Ds",
                "z",
            }

        path = Path(catalog_path).expanduser()

        # Disable newline translation so the UTF-8 round trip preserves the
        # original bytes, including CRLF and the final newline (if present).
        with path.open(encoding="utf-8", newline="") as stream:

            def hashed_lines():
                for line in stream:
                    if digest is not None:
                        digest.update(line.encode("utf-8"))
                    yield line

            lines = hashed_lines()
            if not next(lines, ""):
                raise ValueError(missing_header)

            header = next(lines, "").rstrip("\r\n\t").split("\t")
            missing = required.difference(header)
            if missing:
                raise ValueError(f"Missing P-Pop columns: {sorted(missing)}")

            for row in csv.DictReader(lines, fieldnames=header, delimiter="\t"):
                if row and row["Nuniverse"]:
                    yield row

    @staticmethod
    def _decode_ppop_rows(rows):
        """Convert P-Pop planetary records into physical arrays.

        Args:
            rows (list of dict):
                Original planetary records.

        Returns:
            dict:
                Per-planet arrays containing original stellar identifiers,
                physical properties, orbital elements and projected angular
                positions. Physical quantities use Astropy units.
                The angular positions have shape (n_planets, 2).
        """

        def numeric(column):
            """Read finite numerical values from the selected rows.

            Args:
                column (str):
                    Name of the source catalog column.

            Returns:
                numpy.ndarray:
                    Finite numerical values from selected rows.
            """
            data = np.array([float(row[column]) for row in rows])
            if not np.all(np.isfinite(data)):
                raise ValueError(f"Invalid P-Pop values in {column}.")
            return data

        nstar = np.array([int(row["Nstar"]) for row in rows], dtype=int)
        if np.any(nstar < 0):
            raise ValueError("Negative P-Pop star index.")

        radius = numeric("Rp")
        mass = numeric("Mp")
        period = numeric("Porb")
        a = numeric("ap")
        e = numeric("ep")
        i = numeric("ip")
        omega_node = numeric("Omegap")
        omega_peri = numeric("omegap")
        true_anomaly = numeric("thetap")
        orbital_radius = numeric("rp")
        distance_pc = numeric("Ds")
        temperature = numeric("Tp")
        zodi = numeric("z")
        bond_albedo = numeric("Abond")
        visible_albedo = numeric("AgeomVIS")
        mir_albedo = numeric("AgeomMIR")

        if (
            np.any(radius <= 0)
            or np.any(mass <= 0)
            or np.any(period <= 0)
            or np.any(a <= 0)
            or np.any((e < 0) | (e >= 1))
            or np.any(orbital_radius <= 0)
            or np.any(distance_pc <= 0)
            or np.any(temperature <= 0)
            or np.any(zodi < 0)
            or np.any((bond_albedo < 0) | (bond_albedo > 1))
            or np.any((visible_albedo < 0) | (visible_albedo > 1))
            or np.any((mir_albedo < 0) | (mir_albedo > 1))
        ):
            raise ValueError("Nonphysical P-Pop planetary properties.")

        sky_positions = ppop_sky_positions(
            orbital_radius, i, omega_node, omega_peri + true_anomaly, distance_pc
        )

        return {
            "Nstar": nstar,
            "name": np.array([row["name"] for row in rows], dtype=str),
            "Rp": radius * u.earthRad,
            "Mp": mass * u.earthMass,
            "Porb": period * u.day,
            "a": a * u.AU,
            "e": e,
            "I": i * u.rad,
            "O": omega_node * u.rad,
            "w": omega_peri * u.rad,
            "nu": true_anomaly * u.rad,
            "r_orbit": orbital_radius * u.AU,
            "AngSep": numeric("AngSep") * u.arcsec,
            "Abond": bond_albedo,
            "p": visible_albedo,
            "AgeomMIR": mir_albedo,
            "Tp": temperature * u.K,
            "nEZ": zodi,
            "star_distance": distance_pc * u.pc,
            "planet_sky_positions": sky_positions,
        }

    @staticmethod
    def load_ppop_universe(catalog_path, universe_id, total_universes=None):
        """Read one universe directly from a P-Pop catalog.

        Args:
            catalog_path (str or pathlib.Path):
                Original P-Pop text catalog.
            universe_id (int):
                Zero-based universe identifier.
            total_universes (int or None):
                Explicit universe count, including empty universes.

        Returns:
            dict:
                Universe identifier and physical planetary arrays.
        """
        if isinstance(universe_id, (bool, np.bool_)) or not isinstance(
            universe_id, (int, np.integer)
        ):
            raise TypeError("universe_id must be an integer.")
        if universe_id < 0:
            raise ValueError("universe_id must be nonnegative.")

        if total_universes is not None:
            if (
                isinstance(total_universes, (bool, np.bool_))
                or not isinstance(total_universes, (int, np.integer))
                or total_universes <= universe_id
            ):
                raise ValueError("Invalid total_universes.")

        rows = [
            row
            for row in LIFEPlanetPopulation._read_ppop_rows(catalog_path)
            if int(row["Nuniverse"]) == universe_id
        ]

        if not rows and total_universes is None:
            raise ValueError(
                "No planet records for this universe. Provide "
                "total_universes to permit an empty universe."
            )

        return {
            "universe_id": int(universe_id),
            **LIFEPlanetPopulation._decode_ppop_rows(rows),
        }

    def _load_ppop_data(self):
        """Load physical catalog data once and index planetary records.

        The indices preserve original P-Pop identifiers and source row order.
        Subsequent population queries do not reopen the catalog.
        """
        if hasattr(self, "_ppop_data"):
            return

        digest = hashlib.sha256()
        rows = list(self._read_ppop_rows(self.ppop_catalog, digest=digest))
        if digest.hexdigest() != self.ppop_sha256:
            raise ValueError("P-Pop catalog SHA-256 changed since initialization.")
        universe_ids = np.array(
            [int(row["Nuniverse"]) for row in rows],
            dtype=int,
        )
        data = self._decode_ppop_rows(rows)

        if len(rows) != self.ppop_planet_count:
            raise ValueError("P-Pop planet count differs from catalog metadata.")

        if np.any((universe_ids < 0) | (universe_ids >= self.ppop_total_universes)):
            raise ValueError("P-Pop universe ID outside configured range.")

        if np.any(data["Nstar"] >= self.ppop_nstars):
            raise ValueError("P-Pop star index outside configured range.")

        universe_rows = {}
        star_rows = {}

        for index, (universe_id, star_id) in enumerate(
            zip(universe_ids, data["Nstar"])
        ):
            universe_rows.setdefault(int(universe_id), []).append(index)
            star_rows.setdefault(int(star_id), []).append(index)

        self._ppop_universe_ids = universe_ids
        self._ppop_universe_rows = {
            key: np.asarray(indices, dtype=int)
            for key, indices in universe_rows.items()
        }
        self._ppop_star_rows = {
            key: np.asarray(indices, dtype=int) for key, indices in star_rows.items()
        }
        self._ppop_data = data

    def _select_ppop_rows(self, universe_id, indices):
        """Return independent copies of selected planetary records.

        Args:
            universe_id (int):
                Original P-Pop universe identifier.
            indices (array-like):
                Row indices within the stored planetary arrays.

        Returns:
            dict:
                Universe identifier and selected physical planetary arrays.
        """
        indices = np.asarray(indices, dtype=int)

        return {
            "universe_id": int(universe_id),
            **{name: values[indices] for name, values in self._ppop_data.items()},
        }

    def get_ppop_universe(self, universe_id):
        """Return all planets in one generated universe.

        Args:
            universe_id (int):
                Original zero-based P-Pop universe identifier.

        Returns:
            dict:
                Universe identifier and physical planetary arrays,
                including empty arrays for a universe without planets.
        """
        if isinstance(universe_id, (bool, np.bool_)) or not isinstance(
            universe_id, (int, np.integer)
        ):
            raise TypeError("universe_id must be an integer.")

        if not 0 <= universe_id < self.ppop_total_universes:
            raise ValueError("P-Pop universe ID outside configured range.")

        self._load_ppop_data()

        indices = self._ppop_universe_rows.get(int(universe_id), [])

        return self._select_ppop_rows(universe_id, indices)

    def get_ppop_systems(self, star_id):
        """Return one star's planetary systems across all generated universes.

        Args:
            star_id (int):
                Original zero-based P-Pop Nstar identifier, not a filtered
                EXOSIMS TargetList index.

        Returns:
            list of dict:
                One planetary-system record per generated universe, ordered
                by universe identifier. Systems without planets contain
                empty planetary arrays.
        """
        if isinstance(star_id, (bool, np.bool_)) or not isinstance(
            star_id, (int, np.integer)
        ):
            raise TypeError("star_id must be an integer.")

        if not 0 <= star_id < self.ppop_nstars:
            raise ValueError("P-Pop star index outside configured range.")

        self._load_ppop_data()

        indices = self._ppop_star_rows.get(
            int(star_id),
            np.empty(0, dtype=int),
        )
        system_rows = {}

        for index in indices:
            universe_id = int(self._ppop_universe_ids[index])
            system_rows.setdefault(universe_id, []).append(index)

        return [
            self._select_ppop_rows(
                universe_id,
                system_rows.get(universe_id, []),
            )
            for universe_id in range(self.ppop_total_universes)
        ]

    @staticmethod
    def _unsupported():
        """Reject independent population sampling or density evaluation.

        Raises:
            NotImplementedError:
                Independent population generation is not supported.
        """
        raise NotImplementedError(
            "Catalog-driven LIFEPlanetPopulation has no independent sampler "
            "or analytic occurrence-rate density. Use fixed P-Pop catalogs."
        )

    def gen_plan_params(self, n):
        """Reject independent generation of planetary orbital and physical parameters.

        Args:
            n (int):
                Number of requested planets.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        return self._unsupported()

    def gen_angles(self, n, commonSystemPlane=False, commonSystemPlaneParams=None):
        """Reject resampling of P-Pop orbital orientation angles.

        Args:
            n (int):
                Number of requested planet orientations.
            commonSystemPlane (bool):
                Whether to request a common orbital plane.
            commonSystemPlaneParams (array-like or None):
                Parameters for common-plane sampling.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        return self._unsupported()

    def gen_mass(self, n):
        """Reject independent sampling of planetary masses.

        Args:
            n (int):
                Number of requested planet masses.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        return self._unsupported()

    def dist_sma(self, a):
        """Reject evaluation of an unavailable semi-major-axis density.

        Args:
            a (array-like):
                Semi-major axes in AU.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        return self._unsupported()

    def dist_eccen(self, e):
        """Reject evaluation of an unavailable eccentricity density.

        Args:
            e (array-like):
                Orbital eccentricities.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        return self._unsupported()

    def dist_eccen_from_sma(self, e, a):
        """Reject evaluation of an unavailable conditional eccentricity density.

        Args:
            e (array-like):
                Orbital eccentricities.
            a (array-like):
                Semi-major axes in AU.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        return self._unsupported()

    def dist_albedo(self, p):
        """Reject evaluation of an unavailable geometric-albedo density.

        Args:
            p (array-like):
                Geometric albedos.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        return self._unsupported()

    def dist_radius(self, Rp):
        """Reject evaluation of an unavailable planet-radius density.

        Args:
            Rp (array-like):
                Planet radii in Earth radii.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        return self._unsupported()

    def dist_mass(self, Mp):
        """Reject evaluation of an unavailable planet-mass density.

        Args:
            Mp (array-like):
                Planet masses in Earth masses.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        return self._unsupported()
