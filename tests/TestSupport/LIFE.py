"""Shared synthetic catalogs and mission configurations for LIFE tests."""

import json
import tempfile
from pathlib import Path

import pandas as pd

from tests.TestSupport.Info import resource_path


def make_full_life_mission_specs(
    test_case,
    empty_mission_star=None,
    multiple_mission_universes=False,
):
    """Construct physical LIFE integration-test catalogs and configuration.

    Args:
        test_case (unittest.TestCase):
            Test instance responsible for temporary-directory cleanup.
        empty_mission_star (str or None):
            Optional star without planets in the mission realization.
            The independent planning population remains unchanged.
        multiple_mission_universes (bool):
            Include two additional mission realizations, one empty.

    Returns:
        dict:
            Complete LIFE mission specifications with independent
            planning and mission planetary catalogs.
    """
    temp = tempfile.TemporaryDirectory()
    test_case.addCleanup(temp.cleanup)

    directory = Path(temp.name)

    catalogpath = directory / "LTC4.csv"
    planning_path = directory / "planning_population.txt"
    mission_path = directory / "mission_population.txt"

    # Deliberately use a different order from the generating-star IDs.
    pd.DataFrame(
        {
            "main_id": ["STAR_B", "STAR_C", "STAR_A"],
            "coo_ra": [10.0, 30.0, 45.0],
            "coo_dec": [-20.0, 0.0, 20.0],
            "plx_value": [100.0, 100.0, 100.0],
            "dist_st_value": [10.0, 10.0, 10.0],
            "sptype_string": ["G2V", "G2V", "G2V"],
            "teff": [5772.0, 5772.0, 5772.0],
            "mass_st_value": [1.0, 1.0, 1.0],
            "radius_st_value": [1.0, 1.0, 1.0],
            "binary_flag": [False, False, False],
        }
    ).to_csv(catalogpath, index=False)

    columns = (
        "Nuniverse Nstar name Rp Mp Porb ap ep ip Omegap "
        "omegap thetap rp AngSep Abond AgeomVIS AgeomMIR Tp Ds z"
    ).split()

    def planet(universe_id, star_id, name, radius):
        """Create a planet on a circular face-on orbit at 1 AU."""
        return (
            universe_id,
            star_id,
            name,
            radius,
            radius**3,
            365.25,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.1,
            0.3,
            0.2,
            0.05,
            288.0,
            10.0,
            1.0,
        )

    def write_population(path, rows):
        """Write a fixed P-Pop planetary catalog."""
        with path.open("w", encoding="utf-8") as stream:
            stream.write("P-Pop test catalog\n")
            stream.write("\t".join(columns) + "\n")

            for row in rows:
                stream.write("\t".join(map(str, row)) + "\n")

    write_population(
        planning_path,
        [
            planet(0, 0, "STAR_A", 3.0),
            planet(2, 0, "STAR_A", 4.0),
            planet(0, 2, "STAR_C", 3.0),
        ],
    )

    mission_rows = [
        planet(0, 1, "STAR_B", 3.0),
        planet(0, 2, "STAR_C", 2.0),
        planet(0, 0, "STAR_A", 1.0),
    ]

    if multiple_mission_universes:
        mission_rows.append(planet(1, 0, "STAR_A", 4.0))

    write_population(
        mission_path,
        [row for row in mission_rows if row[2] != empty_mission_star],
    )

    generating_names = ["STAR_A", "STAR_B", "STAR_C"]

    template = Path(resource_path("test-scripts/template_minimal.json"))

    specs = json.loads(template.read_text(encoding="utf-8"))

    for key in ("arange", "erange", "prange", "Rprange"):
        specs.pop(key, None)

    specs["modules"].update(
        {
            "StarCatalog": "LIFEStarCatalog",
            "TargetList": "LIFETargetList",
            "PlanetPopulation": "LIFEPlanetPopulation",
            "PlanetPhysicalModel": "LIFEPlanetPhysicalModel",
            "SimulatedUniverse": "LIFESimulatedUniverse",
            "OpticalSystem": "LIFEOpticalSystem",
            "ZodiacalLight": "LIFEZodiacalLight",
            "Completeness": "LIFECompleteness",
            "Observatory": "LIFEObservatory",
            "SurveySimulation": "LIFESurveySimulation",
        }
    )

    specs["scienceInstruments"] = [
        {
            "name": "LIFE-spectrometer",
            "Rs": 33.3,
            "QE": 0.7,
            "optics": 0.8,
        }
    ]

    specs["starlightSuppressionSystems"] = [
        {
            "name": "nuller",
            "lam": 10000,
            "optics": 0.75,
        }
    ]

    specs["observingModes"] = [
        {
            "instName": "LIFE-spectrometer",
            "systName": "nuller",
            "detectionMode": True,
            "SNR": 5.0,
            "LIFE_lambda_min": 10000,
            "LIFE_lambda_max": 12000,
            "LIFE_background_method": "fourier",
            "LIFE_exozodi_method": "hankel_log",
            "LIFE_local_zodi_method": "analytic",
            "LIFE_fov_boundary": "circle",
            "LIFE_fov_taper": "none",
        }
    ]

    specs.update(
        catalogpath=str(catalogpath),
        ppop_catalog=str(mission_path),
        ppop_universe_id=0,
        ppop_total_universes=3 if multiple_mission_universes else 1,
        ppop_nstars=3,
        ppop_star_names=generating_names,
        completeness_specs={
            "ppop_catalog": str(planning_path),
            "ppop_total_universes": 3,
            "ppop_nstars": 3,
            "ppop_star_names": generating_names,
            "cachedir": temp.name,
            "verbose": False,
        },
        catalog_only=False,
        cherryPickStars=["STAR_A", "STAR_B"],
        fillPhotometry=False,
        fillMissingBandMags=False,
        filterBinaries=False,
        getKnownPlanets=False,
        skipSaturationCalcs=True,
        scaleWAdMag=False,
        optional_filters={},
        pupilDiam=3.0,
        obscurFac=0.0,
        int_dMag=20.0,
        int_WA=0.1,
        intCutoff=100.0,
        minComp=0.1,
        nulling_baseline=20.0,
        baseline_ratio=6.0,
        nulling_baseline_range=[10.0, 100.0],
        imaging_baseline_range=None,
        life_reference_observation={
            "rotation_angles_deg": [0.0, 60.0, 120.0],
            "temperature_K": 288.0,
            "position_angle_deg": 0.0,
            "nEZ": 3.0,
            "local_zodi_longitude_deg": 135.0,
            "detector_pixels_per_output": 3.0,
        },
        cachedir=temp.name,
        verbose=False,
    )

    return specs


def make_life_completeness_case(test_case):
    """Construct a physical target list and its planning completeness module."""
    from EXOSIMS.TargetList.LIFETargetList import LIFETargetList

    tl = LIFETargetList(**make_full_life_mission_specs(test_case))

    return tl.Completeness, tl
