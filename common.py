"""Data loading, features, train/test split and error metrics."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MATLAB = ROOT.parent / "matlab"      # the MATLAB folder, if it sits next to this one
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

NAMES = {
    "VAR78": "cloud_liquid", "VAR79": "cloud_ice", "VAR134": "pressure",
    "VAR157": "humidity", "VAR164": "cloud_cover", "VAR165": "wind_u",
    "VAR166": "wind_v", "VAR167": "temp_K", "VAR169": "ghi",
    "VAR175": "thermal", "VAR178": "toa_net_solar", "VAR228": "rain",
}
TEST_START = pd.Timestamp("2013-07-01")
TEST_END = pd.Timestamp("2014-06-30 23:00")


def load_zone(zone):
    """One site, hourly, with engineered features. POWER is per unit of capacity."""
    d = pd.read_csv(ROOT / "data" / "solar_new.csv", parse_dates=["TIMESTAMP"])
    d = d[d[f"ZONE_{zone}"] == 1].drop(columns=["ZONE_1", "ZONE_2", "ZONE_3"])
    d = d.rename(columns=NAMES).set_index("TIMESTAMP").sort_index()
    # Neighbouring hours of the *weather forecast* are known when the forecast is issued.
    for v in ("ghi", "toa_net_solar", "cloud_cover"):
        d[v + "_prev"] = d[v].shift(1)
        d[v + "_next"] = d[v].shift(-1)
    h, doy = d.index.hour, d.index.dayofyear
    d["hour_sin"], d["hour_cos"] = np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24)
    d["doy_sin"], d["doy_cos"] = np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)
    d["persistence"] = d["POWER"].shift(24)   # same hour yesterday
    d["daylight"] = d[["toa_net_solar_prev", "toa_net_solar", "toa_net_solar_next"]].max(axis=1) > 1.0
    return d.dropna()


def feature_names(d):
    return [c for c in d.columns if c not in ("POWER", "persistence", "daylight")]


def split(d):
    train = d[d.index < TEST_START]
    test = d[(d.index >= TEST_START) & (d.index <= TEST_END)]
    return train, test


def load_demand(index):
    """GEFCom2014 utility load (normalised), shifted 26 weeks so that northern-hemisphere
    seasons line up with the Australian PV sites; the weekday is preserved."""
    l = pd.read_csv(ROOT / "data" / "load.csv", parse_dates=["TIMESTAMP"]).set_index("TIMESTAMP")["LOAD"]
    return l.reindex(index - pd.Timedelta(weeks=26)).to_numpy()


def metrics(y, p):
    e = np.asarray(p) - np.asarray(y)
    return dict(RMSE=float(np.sqrt(np.mean(e**2))), MAE=float(np.mean(np.abs(e))),
                bias=float(e.mean()), R2=float(1 - np.sum(e**2)/np.sum((y - np.mean(y))**2)))
