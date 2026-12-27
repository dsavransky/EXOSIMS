import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
from astropy.table import MaskedColumn, Table

from EXOSIMS.StarCatalog.HIPfromSimbad import _fill_missing_photometry


class TestMissingPhotometry(unittest.TestCase):
    """Exercise the VizieR fallback without depending on either service."""

    def test_missing_bands(self):
        """Use HIP IDs even for reordered, repeated or missing results."""
        stars = pd.DataFrame(
            {
                "user_specified_id": ["HIP 8", "HIP 45 ", "HIP 8", "HIP 10", "HIP 1"],
                "V": [np.nan, np.nan, 4.0, np.nan, 2.0],
                "B": [1.0, np.nan, np.nan, np.nan, 3.0],
            }
        )
        vizier = Mock()
        vizier.query_constraints.return_value = {
            "I/239/hip_main": Table(
                {
                    "HIP": [45, 8],
                    "Vmag": [9.59, 5.0],
                    "B-V": MaskedColumn([99.0, 0.5], mask=[True, False]),
                }
            )
        }

        _fill_missing_photometry(stars, vizier)

        vizier.query_constraints.assert_called_once_with(HIP="8,45,10")
        np.testing.assert_allclose(stars.V, [5.0, 9.59, 4.0, np.nan, 2.0])
        np.testing.assert_allclose(stars.B, [1.0, np.nan, 4.5, np.nan, 3.0])

    def test_no_matches(self):
        """A query without any results leaves the SIMBAD data alone."""
        stars = pd.DataFrame(
            {"user_specified_id": ["HIP 1"], "V": [1.0], "B": [np.nan]}
        )
        original = stars.copy()
        vizier = Mock()
        vizier.query_constraints.return_value = []

        _fill_missing_photometry(stars, vizier)

        pd.testing.assert_frame_equal(stars, original)

    def test_complete_photometry(self):
        """Do not query VizieR when both magnitudes are available."""
        stars = pd.DataFrame({"user_specified_id": ["HIP 1"], "V": [1.0], "B": [1.5]})
        vizier = Mock()
        _fill_missing_photometry(stars, vizier)
        vizier.query_constraints.assert_not_called()
