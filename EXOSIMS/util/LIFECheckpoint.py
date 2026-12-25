"""Atomic, trusted-local LIFE mission checkpoints."""

import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import tempfile

import numpy as np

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
    """Fingerprint the input configuration, catalogs and installed Python code."""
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
    digest.update(json.dumps(tl.Name.tolist()).encode())
    for values in (tl.MsTrue, tl.MsEst, tl.dist):
        digest.update(np.asarray(values.value).tobytes())
    root = Path(__file__).resolve().parents[1]
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def save(path, survey, identity, complete=False):
    """Publish a complete observation-boundary snapshot atomically."""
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
    """Restore a trusted local snapshot; never load untrusted pickle files."""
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
