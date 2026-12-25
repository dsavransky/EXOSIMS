"""Atomic, trusted-local LIFE mission checkpoints."""

import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import random
import sys
import tempfile

import astropy.units as u
import numpy as np

from EXOSIMS.util.LIFEDetectionCache import LIFEDetectionCache
from EXOSIMS.util.LIFEDetectionFingerprint import canonical

SURVEY_FIELDS = (
    "DRM",
    "starVisits",
    "lastObsTimes",
    "propagTimes",
    "lastDetected",
    "starRevisit",
    "_life_snr_squared",
    "_life_last_visit_snr",
    "koMaps",
    "koTimes",
    "koTimes_mjd",
)
ORBIT_FIELDS = ("r", "v", "d", "s", "WA", "nu", "planet_sky_positions")
TIME_FIELDS = ("currentTimeNorm", "currentTimeAbs", "exoplanetObsTime", "OBnumber")


def fingerprint(survey, specs):
    """Fingerprint the input configuration, catalogs and installed Python code.

    Args:
        survey (LIFESurveySimulation):
            Initialized survey whose physical inputs define checkpoint
            compatibility.
        specs (dict): Mission configuration used for checkpoint identity.

    Returns:
        str: SHA-256 digest of the checkpoint inputs.
    """
    digest = hashlib.sha256()
    digest.update(json.dumps(specs, sort_keys=True, default=str).encode())
    for population in (
        survey.SimulatedUniverse.PlanetPopulation,
        survey.Completeness.PlanetPopulation,
    ):
        digest.update(population.ppop_sha256.encode())
    digest.update(str(survey.SimulatedUniverse._outspec["ppop_universe_id"]).encode())
    digest.update(str(survey.seed).encode())
    tl = survey.TargetList
    coords = tl.coords.icrs
    catalog = {
        "sha256": tl.StarCatalog._outspec.get("catalog_sha256"),
        "names": tl.Name,
        "mass_true": tl.MsTrue,
        "mass_estimated": tl.MsEst,
        "distance": tl.dist,
        "temperature": tl.Teff,
        "radius": tl.radius,
        "diameter": tl.diameter,
        "luminosity": tl.L,
        "ra": coords.ra.to(u.rad),
        "dec": coords.dec.to(u.rad),
    }
    digest.update(json.dumps(canonical(catalog), sort_keys=True).encode())
    observatory = survey.Observatory
    external = {"jpl_ephemeris": None, "jwst_local_zodi": None}
    if observatory.havejplephem:
        external["jpl_ephemeris"] = LIFEDetectionCache.sha256_file(observatory.spkpath)
    if tl.filter_mode.get("LIFE_local_zodi_model") == "jwst":
        external["jwst_local_zodi"] = LIFEDetectionCache.sha256_file(
            survey.ZodiacalLight.jwst_local_zodi_path
        )
    digest.update(json.dumps(external, sort_keys=True).encode())
    dependencies = {
        name: version(name)
        for name in ("numpy", "scipy", "astropy", "synphot", "ortools", "jplephem")
    }
    dependencies["python"] = list(sys.version_info[:3])
    digest.update(json.dumps(dependencies, sort_keys=True).encode())
    root = Path(__file__).resolve().parents[1]
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def save(path, survey, identity, complete=False):
    """Publish a complete observation-boundary snapshot atomically.

    Args:
        path (pathlib.Path): Destination checkpoint file.
        survey (LIFESurveySimulation): Survey at an observation boundary.
        identity (str): Expected checkpoint compatibility fingerprint.
        complete (bool, optional):
            Whether the mission has completed. Defaults to False.
    """
    config = survey._life_scheduling_config
    state = {
        "version": 1,
        "identity": identity,
        "complete": complete,
        "survey": {name: getattr(survey, name) for name in SURVEY_FIELDS},
        "orbit": {
            name: getattr(survey.SimulatedUniverse, name) for name in ORBIT_FIELDS
        },
        "time": {name: getattr(survey.TimeKeeping, name) for name in TIME_FIELDS},
        "config": (
            None
            if config is None
            else {key: value for key, value in config.items() if key != "mode"}
        ),
        "numpy_random": np.random.get_state(),
        "python_random": random.getstate(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            pickle.dump(state, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def restore(path, survey, identity, mode):
    """Restore a trusted local snapshot; never load untrusted pickle files.

    Args:
        path (pathlib.Path): Trusted local checkpoint file.
        survey (LIFESurveySimulation): Fresh survey receiving the saved state.
        identity (str): Expected checkpoint compatibility fingerprint.
        mode (dict):
            Initialized observing mode to restore into the scheduler
            configuration.

    Returns:
        bool: Whether the saved mission was already complete.
    """
    with path.open("rb") as stream:
        state = pickle.load(stream)
    if state["version"] != 1 or state["identity"] != identity:
        raise ValueError("Incompatible LIFE checkpoint configuration or code.")
    for owner, key, fields in (
        (survey, "survey", SURVEY_FIELDS),
        (survey.SimulatedUniverse, "orbit", ORBIT_FIELDS),
        (survey.TimeKeeping, "time", TIME_FIELDS),
    ):
        if set(state[key]) != set(fields):
            raise ValueError("Invalid LIFE checkpoint fields.")
        for name in fields:
            setattr(owner, name, state[key][name])
    config = state["config"]
    if config is not None:
        config["mode"] = mode
    survey._life_scheduling_config = config
    np.random.set_state(state["numpy_random"])
    random.setstate(state["python_random"])
    return state["complete"]
