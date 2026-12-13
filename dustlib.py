"""منطق النموذج والبيانات لتطبيق التنبؤ بالغبار في المملكة العربية السعودية.

- يقرأ النموذج (Gradient Boosting) المُصدَّر من المستودع الأصلي ويشغّله بلغة بايثون فقط.
- يقرأ بيانات NASA POWER اليومية (series.json) وبيانات MODIS (fds.json).
- يجلب توقعات الطقس والهباء الجوي من Open-Meteo للتنبؤ المباشر.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA = Path(__file__).parent / "data"

FEATURES = ["WS10M_MAX", "WS10M", "WS10M_MAX_LAG1", "WD_NW", "T2M_MAX", "RH2M", "PS_CHG",
            "PRECIP_3D", "GWETTOP", "AOD_LAG1", "DOY_SIN", "DOY_COS", "LAT", "LON"]

CITY_AR = {"Riyadh": "الرياض", "Buraidah": "بريدة", "Hail": "حائل", "Sakaka": "سكاكا",
           "Tabuk": "تبوك", "Dammam": "الدمام", "Al-Ahsa": "الأحساء", "Jeddah": "جدة",
           "Najran": "نجران", "Madinah": "المدينة المنورة", "Makkah": "مكة المكرمة", "Taif": "الطائف",
           "Abha": "أبها", "Jazan": "جازان", "Yanbu": "ينبع", "Al-Wajh": "الوجه", "Qaisumah": "القيصومة",
           "Arar": "عرعر", "Qurayyat": "القريات", "Jubail": "الجبيل", "Khafji": "الخفجي", "Kharj": "الخرج",
           "Kuwait": "الكويت"}
MONTHS_AR = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو",
             "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]

FEATURE_AR = {
    "WS10M_MAX": "أقصى سرعة رياح (م/ث)",
    "WS10M": "متوسط سرعة الرياح (م/ث)",
    "WS10M_MAX_LAG1": "أقصى رياح أمس (م/ث)",
    "WD_NW": "مركّبة الرياح الشمالية الغربية (الشمال)",
    "T2M_MAX": "أعلى حرارة (°م)",
    "RH2M": "الرطوبة النسبية (%)",
    "PS_CHG": "تغيّر الضغط عن أمس (كيلوباسكال)",
    "PRECIP_3D": "أمطار آخر 3 أيام (مم)",
    "GWETTOP": "رطوبة التربة السطحية (0–1)",
    "AOD_LAG1": "عكارة الجو أمس (AOD)",
    "DOY_SIN": "الموسم (جيب)",
    "DOY_COS": "الموسم (جيب تمام)",
    "LAT": "خط العرض",
    "LON": "خط الطول",
}

# مستويات الخطر: (الحد الأدنى للاحتمال، الاسم، اللون)
RISK_LEVELS = [
    (0.00, "منخفض", "#2e9e5b"),
    (0.05, "متوسط", "#e0a800"),
    (0.18, "مرتفع", "#e8590c"),
    (0.50, "مرتفع جداً", "#c92a2a"),
]


def risk_level(p: float):
    name, color = RISK_LEVELS[0][1], RISK_LEVELS[0][2]
    for lo, n, c in RISK_LEVELS:
        if p >= lo:
            name, color = n, c
    return name, color


# ---------------------------------------------------------------- تحميل البيانات
def load_model() -> dict:
    return json.loads((DATA / "model.json").read_text(encoding="utf-8"))


def load_fds() -> dict:
    return json.loads((DATA / "fds.json").read_text(encoding="utf-8"))


def load_series() -> pd.DataFrame:
    raw = json.loads((DATA / "series.json").read_text(encoding="utf-8"))
    frames = []
    for city, d in raw.items():
        df = pd.DataFrame(d)
        df["city"] = city
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    out["dust"] = out["aod"] >= 1.0
    return out


def modis_grid(fds: dict, threshold: str, month: int):
    """يعيد (lats, lons, Z) لتكرار العواصف الغبارية (% من الأيام) في شهر محدد."""
    g = fds["grid"]
    ny, nx = g["ny"], g["nx"]
    arr = np.frombuffer(base64.b64decode(g["data"][threshold]), dtype=np.uint8)
    arr = arr.reshape(12, ny, nx).astype(float)
    z = np.where(arr == g["fill"], np.nan, arr * g["scale"])[month - 1]
    lats = g["lat0"] + g["step"] * np.arange(ny)
    lons = g["lon0"] + g["step"] * np.arange(nx)
    return lats, lons, z


# ---------------------------------------------------------------- النموذج
def gb_predict(model: dict, X: np.ndarray) -> np.ndarray:
    """يشغّل أشجار Gradient Boosting المُصدَّرة. X: مصفوفة (n, 14) بترتيب FEATURES."""
    gb = model["models"]["gradient_boosting"]
    X = np.atleast_2d(np.asarray(X, dtype=np.float32)).astype(np.float64)
    out = np.full(len(X), gb["init"], dtype=float)
    for tr in gb["trees"]:
        f, t, left, right, v = tr["f"], tr["t"], tr["l"], tr["r"], tr["v"]
        for i, x in enumerate(X):
            n = 0
            while left[n] != -1:
                n = left[n] if x[f[n]] <= t[n] else right[n]
            out[i] += gb["lr"] * v[n]
    return 1.0 / (1.0 + np.exp(-out))


def make_features(*, ws_max, ws_mean, ws_max_lag1, wd_deg, t_max, rh, ps_chg, precip3,
                  gwet, aod_lag1, doy, lat, lon) -> list[float]:
    wd_nw = float(np.cos(np.deg2rad(wd_deg - 315.0)))
    return [ws_max, ws_mean, ws_max_lag1, wd_nw, t_max, rh, ps_chg, precip3, gwet, aod_lag1,
            float(np.sin(2 * np.pi * doy / 365.25)), float(np.cos(2 * np.pi * doy / 365.25)), lat, lon]


def city_info(model: dict) -> dict:
    return {l["name"]: l for l in model["locations"]}


# ---------------------------------------------------------------- التنبؤ المباشر (Open-Meteo)
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


def _get(url, params):
    """طلب GET مع إعادة محاولة قصيرة عند تجاوز حد الطلبات (429)."""
    import time
    for wait in (0, 3, 8):
        time.sleep(wait)
        r = requests.get(url, params=params, timeout=30)
        if r.status_code != 429:
            break
    r.raise_for_status()
    return r


def fetch_live(cities: dict, model: dict, days: int = 5) -> pd.DataFrame:
    """يجلب توقعات الطقس وعكارة الجو من Open-Meteo ويحسب احتمال الغبار لكل مدينة ويوم.

    cities: {name: {"lat":..., "lon":...}}.  يعيد جدولاً بأعمدة city/date/prob/inputs.
    ملاحظة: رطوبة التربة غير متاحة بنفس تعريف NASA فنستخدم وسيطها المناخي للمدينة والشهر.
    """
    names = list(cities)
    lat = ",".join(str(cities[n]["lat"]) for n in names)
    lon = ",".join(str(cities[n]["lon"]) for n in names)
    common = {"latitude": lat, "longitude": lon, "timezone": "Asia/Riyadh", "past_days": 3}

    w = _get(WEATHER_URL, {
        **common, "forecast_days": days + 1, "wind_speed_unit": "ms",
        "daily": "wind_speed_10m_max,temperature_2m_max,wind_direction_10m_dominant,precipitation_sum",
        "hourly": "wind_speed_10m,relative_humidity_2m,surface_pressure"})
    w = w.json()
    try:
        a = _get(AIR_URL, {
            **common, "forecast_days": min(days, 5), "hourly": "aerosol_optical_depth"}).json()
    except requests.RequestException:
        a = None  # بدون عكارة الجو نستخدم المتوسط المناخي للمدينة (أقل دقة)
    if isinstance(w, dict):
        w = [w]
        a = [a] if a is not None else None
    if a is None:
        a = [None] * len(w)

    clim = model["climatology"]
    rows = []
    for name, wj, aj in zip(names, w, a):
        d = pd.DataFrame(wj["daily"]).assign(date=lambda x: pd.to_datetime(x["time"])).set_index("date")
        h = pd.DataFrame(wj["hourly"])
        h["date"] = pd.to_datetime(h["time"]).dt.normalize()
        hd = h.groupby("date").agg(ws_mean=("wind_speed_10m", "mean"), rh=("relative_humidity_2m", "mean"),
                                   ps=("surface_pressure", "mean"))
        d = d.join(hd)
        d["aod"] = np.nan
        if aj is not None:
            ha = pd.DataFrame(aj["hourly"])
            ha["date"] = pd.to_datetime(ha["time"]).dt.normalize()
            d["aod"] = ha.groupby("date")["aerosol_optical_depth"].mean().reindex(d.index)
        d["ps_chg"] = d["ps"].diff() / 10.0  # hPa -> kPa
        d["precip3"] = d["precipitation_sum"].rolling(3, min_periods=1).sum()
        d["ws_lag1"] = d["wind_speed_10m_max"].shift(1)
        d["aod_lag1"] = d["aod"].shift(1)

        today = pd.Timestamp.now(tz="Asia/Riyadh").tz_localize(None).normalize()
        for date, r in d.loc[today:].head(days).iterrows():
            c = clim[name][str(date.month)]
            aod_lag = r["aod_lag1"] if pd.notna(r["aod_lag1"]) else c["AOD_LAG1"]
            ws_lag = r["ws_lag1"] if pd.notna(r["ws_lag1"]) else c["WS10M_MAX_LAG1"]
            ps_chg = r["ps_chg"] if pd.notna(r["ps_chg"]) else 0.0
            x = make_features(
                ws_max=r["wind_speed_10m_max"], ws_mean=r["ws_mean"], ws_max_lag1=ws_lag,
                wd_deg=r["wind_direction_10m_dominant"], t_max=r["temperature_2m_max"], rh=r["rh"],
                ps_chg=ps_chg, precip3=r["precip3"], gwet=c["GWETTOP"], aod_lag1=aod_lag,
                doy=date.dayofyear, lat=cities[name]["lat"], lon=cities[name]["lon"])
            rows.append({"city": name, "date": date, "x": x, "aod_today_forecast": r["aod"],
                         "ws_max": r["wind_speed_10m_max"], "aod_lag1": aod_lag,
                         "rh": r["rh"], "t_max": r["temperature_2m_max"]})
    df = pd.DataFrame(rows)
    df.attrs["aod_live"] = a[0] is not None
    df["prob"] = gb_predict(model, np.array(df["x"].tolist()))
    return df
