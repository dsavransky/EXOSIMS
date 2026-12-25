"""Physical fingerprints for persistent LIFE detection-time caching."""

import inspect
import platform
import sys
from functools import lru_cache

import astropy
import astropy.units as u
from astropy.coordinates import BarycentricMeanEcliptic
import numpy as np
import scipy
import synphot

from EXOSIMS.Observatory.LIFEObservatory import LIFEObservatory
from EXOSIMS.PlanetPhysicalModel.LIFEPlanetPhysicalModel import LIFEPlanetPhysicalModel
from EXOSIMS.util.LIFEDetectionCache import LIFEDetectionCache


def canonical(value):
    """Convert physical inputs into deterministic JSON-compatible values.

    Args:
        value (object): Supported scalar, sequence, mapping, array, or quantity.

    Returns:
        object: Canonical JSON-compatible representation, including quantity units.
    """
    if isinstance(value, u.Quantity):
        return {
            "unit": str(value.unit),
            "value": canonical(value.value),
        }

    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return canonical(value.item())

        return {
            "shape": list(value.shape),
            "values": value.tolist(),
        }

    if isinstance(value, np.generic):
        return canonical(value.item())

    if isinstance(value, dict):
        return {str(key): canonical(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [canonical(item) for item in value]

    if value is None or isinstance(value, (str, bool, int, float)):
        return value

    raise TypeError(f"Unsupported fingerprint input: {type(value).__name__}")


@lru_cache(maxsize=None)
def source_hash(cls):
    """Hash implementation source once per Python process.

    Args:
        cls (type): Implementation class whose source file is hashed.

    Returns:
        str: SHA-256 digest of the implementation source.
    """
    path = inspect.getsourcefile(cls)

    if path is None:
        raise ValueError(f"No source file for {cls}")

    return LIFEDetectionCache.sha256_file(path)


def implementation_hashes(*classes):
    """Include relevant implementations and inherited code.

    Args:
        *classes (type):
            Implementation classes whose EXOSIMS inheritance chains are
            included.

    Returns:
        dict: Qualified class names and corresponding source hashes.
    """
    result = {}

    for cls in classes:
        for base in cls.__mro__:
            if base.__module__.startswith("EXOSIMS."):
                name = f"{base.__module__}.{base.__qualname__}"
                result[name] = source_hash(base)

    result[__name__] = LIFEDetectionCache.sha256_file(__file__)

    return result


def physical_inputs(comp, tl, sInd, mode):
    """Identify the fixed-reference physical detection calculation.

    Args:
        comp (LIFECompleteness): Planning completeness module.
        tl (LIFETargetList):
            Target list providing the stellar and optical properties.
        sInd (int): Target index.
        mode (dict): Detection observing mode.

    Returns:
        dict: Canonical physical inputs for a reference detection-time calculation.
    """
    pop = comp.PlanetPopulation
    osys = tl.OpticalSystem
    zodi = tl.ZodiacalLight
    inst = mode["inst"]

    star_id = pop.get_ppop_star_id(tl.Name[sInd])
    coords = tl.coords[sInd].icrs

    wavelengths, widths = osys.get_spectral_bins_from_mode(mode)

    context = dict(tl.life_reference_context(tl, sInd, None, None, mode, None))

    # These hypothetical reference-planet properties are not
    # used in the physical planning population calculation.
    for key in ("temperature", "position_angle", "nEZ"):
        context.pop(key)

    positions = context["collector_positions"].to_value(u.m)

    nulling = np.linalg.norm(positions[0, 2] - positions[0, 0])

    imaging = np.linalg.norm(positions[0, 1] - positions[0, 0])

    catalog = getattr(tl, "StarCatalog", None)
    catalog_spec = getattr(catalog, "_outspec", {})

    local_model = mode.get("LIFE_local_zodi_model", "mennesson")

    local_arguments = {
        "wavelengths": wavelengths,
        "longitude": context["local_zodi_longitude"],
        "latitude": context["local_zodi_latitude"],
        "model": local_model,
    }

    external_data = {}

    if local_model == "jwst":
        ecliptic = coords.transform_to(BarycentricMeanEcliptic())

        local_arguments["absolute_longitude"] = ecliptic.lon
        local_arguments["latitude"] = ecliptic.lat

        external_data["jwst_local_zodi"] = LIFEDetectionCache.sha256_file(
            zodi.jwst_local_zodi_path
        )

    local_spectrum = zodi.get_local_zodi_spectral_radiance(**local_arguments)

    background = osys.get_life_background_configuration(mode)

    classes = [
        type(comp),
        type(pop),
        type(comp.PlanetPhysicalModel),
        LIFEPlanetPhysicalModel,
        type(tl),
        type(osys),
        type(zodi),
        LIFEObservatory,
    ]

    if catalog is not None:
        classes.append(type(catalog))

    inputs = {
        "population": {
            "sha256": pop.ppop_sha256,
            "universes": pop.ppop_total_universes,
            "stars": pop.ppop_nstars,
            "mapping": pop._ppop_star_names_by_id,
        },
        "star": {
            "id": star_id,
            "catalog_sha256": catalog_spec.get("catalog_sha256"),
            "temperature_K": tl.Teff[sInd].to_value(u.K),
            "radius_m": tl.radius[sInd].to_value(u.m),
            "distance_pc": tl.dist[sInd].to_value(u.pc),
            "diameter_rad": tl.diameter[sInd].to_value(u.rad),
            "luminosity": tl.L[sInd],
            "ra_rad": coords.ra.to_value(u.rad),
            "dec_rad": coords.dec.to_value(u.rad),
        },
        "geometry": {
            "nulling_baseline_m": nulling,
            "imaging_baseline_m": imaging,
            "reference_context": context,
        },
        "instrument": {
            "pupil_diameter_m": osys.pupilDiam.to_value(u.m),
            "collecting_area_m2": (osys.total_collecting_area.to_value(u.m**2)),
            "wavelengths_um": wavelengths.to_value(u.um),
            "bin_widths_um": widths.to_value(u.um),
            "quantum_efficiency": inst["QE"](wavelengths),
            "throughput": mode["attenuation"],
            "dark_current": inst["idark"],
            "exposure_time": inst["texp"],
            "read_variance": inst["sread"],
            "snr_threshold": float(mode["SNR"]),
        },
        "background": {
            "configuration": background,
            "local_method": osys.get_life_local_zodi_method(mode, background[0]),
            "mode": {
                key: value for key, value in mode.items() if key.startswith("LIFE_")
            },
            "local_spectrum": local_spectrum,
            "external_data": external_data,
        },
        "implementation": implementation_hashes(*classes),
        "dependencies": {
            "python": list(sys.version_info[:3]),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "astropy": astropy.__version__,
            "synphot": synphot.__version__,
            "architecture": platform.machine(),
        },
    }

    return canonical(inputs)
