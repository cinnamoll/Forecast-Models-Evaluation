"""Per-dataset ERA5 sampling site.

The covariate set itself (calendar + weather, plus soc / day-ahead price for
Belgium) is built in ``utils/covariates.py``.
"""

#: Coordinates are coarse on purpose: a 50 km error sits below the noise measured
#: here.  Belgium is exact (VUB Etterbeek); the rest are regional approximations.
SITES = {
    "belgium": {
        "site_id": "brussels",
        "latitude": 50.8225,
        "longitude": 4.3922,
        "country": "BE",
        "subdivision": None,
        "timezone": "Europe/Brussels",
        "approx": False,
    },
    "germany": {
        "site_id": "lower_saxony_approx",
        "latitude": 52.3759,
        "longitude": 9.7320,
        "country": "DE",
        "subdivision": "DE-NI",
        "timezone": "Europe/Berlin",
        "approx": True,
    },
    "london": {
        "site_id": "london",
        "latitude": 51.5072,
        "longitude": -0.1276,
        "country": "GB",
        "subdivision": "GB-ENG",
        "timezone": "Europe/London",
        "approx": True,
    },
    "zonnedael": {
        "site_id": "zonnedael_approx",
        "latitude": 52.1300,
        "longitude": 5.2900,
        "country": "NL",
        "subdivision": "NL-NH",
        "timezone": "Europe/Amsterdam",
        "approx": True,
    },
}


def site_for(dataset_name):
    key = str(dataset_name).strip().lower()
    if key not in SITES:
        raise ValueError(f"Unknown dataset {dataset_name!r}. Known: {sorted(SITES)}")
    return SITES[key]
