"""Serial mission ensembles over fixed LIFE P-Pop realizations."""

from copy import deepcopy
from numbers import Integral

from EXOSIMS.Prototypes.SurveyEnsemble import SurveyEnsemble


class LIFESurveyEnsemble(SurveyEnsemble):
    """Execute LIFE missions over predefined planetary realizations.

    The EXOSIMS ensemble result format is retained.
    Universe identifiers are stored separately so that missions
    without observation records remain identifiable.

    Args:
        cachedir (str or None, optional):
            Cache directory passed to the prototype; None uses the EXOSIMS
            default. Defaults to None.
        **specs (dict): Configuration passed to the inherited EXOSIMS module.

    Attributes:
        ppop_universe_ids (list):
            Universe identifiers for completed runs, in result order;
            initialized when an ensemble starts.
    """

    def run_ensemble(
        self,
        sim,
        nb_run_sim,
        run_one=None,
        genNewPlanets=True,
        rewindPlanets=True,
        kwargs={},
    ):
        """Execute a serial ensemble of fixed P-Pop realizations.

        Args:
            sim (MissionSim):
                Initialized LIFE mission.
            nb_run_sim (int):
                Number of mission executions.
            run_one (callable or None):
                Custom execution callbacks are not yet supported.
            genNewPlanets (bool):
                Advance sequentially after the first realization.
            rewindPlanets (bool):
                Restore orbital positions when retaining a realization.
            kwargs (dict):
                Additional execution options; currently unsupported.

        Returns:
            list:
                One independent DRM list per mission execution.

        Raises:
            ValueError:
                If the requested ensemble exceeds the catalog range.
            NotImplementedError:
                If custom execution callbacks or options are supplied.
        """
        if (
            isinstance(nb_run_sim, bool)
            or not isinstance(nb_run_sim, Integral)
            or nb_run_sim < 0
        ):
            raise ValueError("nb_run_sim must be a nonnegative integer.")

        if run_one is not None or kwargs:
            raise NotImplementedError(
                "Custom LIFE ensemble execution is not yet supported."
            )

        su = sim.SimulatedUniverse

        start_id = su._outspec["ppop_universe_id"]
        total = su.PlanetPopulation.ppop_total_universes

        if genNewPlanets and start_id + nb_run_sim > total:
            raise ValueError(
                "Requested ensemble exceeds the remaining P-Pop universes."
            )

        results = []
        self.ppop_universe_ids = []

        for index in range(nb_run_sim):
            self.vprint(f"LIFE survey simulation {index + 1}/{nb_run_sim}")

            sim.reset_sim(
                genNewPlanets=genNewPlanets and index > 0,
                rewindPlanets=genNewPlanets or rewindPlanets,
            )

            sim.run_sim()

            universe_id = su._outspec["ppop_universe_id"]

            drm = deepcopy(sim.SurveySimulation.DRM)

            for record in drm:
                record["ppop_universe_id"] = universe_id

            results.append(drm)
            self.ppop_universe_ids.append(universe_id)

        return results
