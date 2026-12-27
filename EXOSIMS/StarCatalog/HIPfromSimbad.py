# -*- coding: utf-8 -*-
from functools import cache

import numpy as np
import pandas
import astropy.units as u
from astropy.coordinates import SkyCoord, Distance
from EXOSIMS.Prototypes.StarCatalog import StarCatalog
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier
from pyvo.dal.exceptions import DALServiceError

HIP_CATALOG = "I/239/hip_main"


@cache
def _get_clients():
    """Configure the catalog services on first use, including the CfA fallback.

    Returns:
        tuple: The configured SIMBAD and VizieR clients.
    """
    simbad = Simbad()
    vizier = Vizier(columns=["HIP", "Vmag", "B-V"], catalog=HIP_CATALOG, row_limit=-1)
    fields = ("pmra", "pmdec", "plx_value", "rvz_radvel", "V", "B", "sp_type")
    try:
        simbad.add_votable_fields(*fields)
    except DALServiceError:
        print("Simbad server unreachable. Attempting CfA fallback.")
        simbad.server = "simbad.harvard.edu"
        simbad.add_votable_fields(*fields)
        vizier.VIZIER_SERVER = "vizier.cfa.harvard.edu"
    return simbad, vizier


def _fill_missing_photometry(stars, vizier):
    """Fill missing Johnson magnitudes in place, matching by Hipparcos ID.

    Args:
        stars (pandas.DataFrame): SIMBAD results with user IDs and B and V bands.
        vizier (VizierClass): VizieR client for the Hipparcos main catalog.
    """
    missing = stars["B"].isna() | stars["V"].isna()
    if not missing.any():
        return

    ids = (
        stars.loc[missing, "user_specified_id"]
        .str.extract(r"^\s*HIP\s*(\d+)\s*$", expand=False)
        .dropna()
    )
    if ids.empty:
        return

    # I/311/hip2 has Hipparcos Hp, which is a different passband from Johnson V.
    result = vizier.query_constraints(HIP=",".join(ids.unique()))
    if not result:
        return

    hip = result[HIP_CATALOG].to_pandas().set_index("HIP")
    ids = ids.astype(int)
    stars["V"] = stars["V"].fillna(ids.map(hip["Vmag"]))
    stars["B"] = stars["B"].fillna(stars["V"] + ids.map(hip["B-V"]))


class HIPfromSimbad(StarCatalog):
    """
    Catalog generator class that uses astroquery to get stellar properties from SIMBAD

    Args:
        HIP (list or string):
            List of Hipparcos identifiers (HIP numbers) or path to text file.
        **specs:
            :ref:`sec:inputspec`

    Example file format:

        ```HIP 37279```
        ```HIP 97649```


    """

    def __init__(self, catalogpath=None, **specs):

        if catalogpath is None:
            raise ValueError("catalogpath keyword must be specified for HIPfromSimbad")
            # classpath = os.path.split(inspect.getfile(self.__class__))[0]
            # filename = 'hip.csv'
            # catalogpath = os.path.join(classpath, filename)

        if isinstance(catalogpath, str):
            HIP = np.loadtxt(catalogpath, delimiter=",", dtype="str")

            if HIP[0][:3] != "HIP":
                raise ValueError(
                    "First value in list is not explicitly an HIP Identifier"
                )
            HIP_names = [HIP[i] for i in range(len(HIP))]
        elif isinstance(catalogpath, list):
            HIP_names = ["HIP " + str(catalogpath[i]) for i in range(len(catalogpath))]
        else:
            raise ValueError(
                (
                    "Input is neither a list of integers nor a path to a list of "
                    "HIP identifier strings"
                )
            )

        StarCatalog.__init__(self, ntargs=len(HIP_names), **specs)
        simbad, vizier = _get_clients()
        try:
            simbad_query = simbad.query_objects(HIP_names)
        except:  # noqa
            print("Initial query failed. Trying again.")
            simbad_query = simbad.query_objects(HIP_names)
        simbad_list = simbad_query.to_pandas()

        assert np.all(
            simbad_list["user_specified_id"].str.strip().values == np.array(HIP_names)
        ), "Simbad query returned unexpected number of objects."

        _fill_missing_photometry(simbad_list, vizier)

        # Distance and coordinates
        dist = Distance(
            parallax=simbad_list["plx_value"].values * simbad_query["plx_value"].unit
        )
        self.dist = (dist.value * dist.unit).to(u.pc)

        self.coords = SkyCoord(
            ra=simbad_list["ra"].values * simbad_query["ra"].unit,
            dec=simbad_list["dec"].values * simbad_query["dec"].unit,
            distance=self.dist,
            pm_ra_cosdec=simbad_list["pmra"].values * simbad_query["pmra"].unit,
            pm_dec=simbad_list["pmdec"].values * simbad_query["pmdec"].unit,
            radial_velocity=np.zeros(self.ntargs) * u.km / u.s,
            obstime=self.catalog_epoch,
        )

        # allow TargetList to fill in luminosities
        self.L = np.zeros(len(HIP_names)) * np.nan

        # target Name
        self.Name = np.array(HIP_names)
        # convert to numpy array first (pandas may return a StringArray with nan
        # values for missing entries), then force type to string
        self.Spec = np.array(simbad_list["sp_type"].values, dtype=object)
        self.Spec[pandas.isna(self.Spec)] = ""
        self.Spec = self.Spec.astype(str)
        self.Vmag = simbad_list["V"].values
        self.Bmag = simbad_list["B"].values
        self.BV = self.Bmag - self.Vmag

        # absolute V mag
        self.MV = self.Vmag - 5.0 * (np.log10(self.dist.to("pc").value) - 1.0)

        # save original data
        self.data = simbad_list
