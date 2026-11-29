"""Traffic dataset generator (Bengaluru, 15-minute resolution, 12 zones).

The dataset is generated with traffic-flow relationships (demand profiles, capacity,
weather, incidents, speed-density relation). Replace data/traffic_data.csv with a real
sensor / GPS-probe export that has the same columns to run the whole pipeline on it.
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

# name: (lat, lon, capacity vehicles/15min, free-flow km/h, zone type)
AREAS = {
    "Silk Board": (12.9170, 77.6230, 1500, 38, "IT"),
    "Marathahalli": (12.9569, 77.7011, 1450, 40, "IT"),
    "Whitefield": (12.9698, 77.7500, 1300, 45, "IT"),
    "Electronic City": (12.8452, 77.6602, 1400, 50, "IT"),
    "KR Puram": (13.0058, 77.6960, 1350, 42, "IT"),
    "Koramangala": (12.9352, 77.6245, 1250, 35, "Commercial"),
    "Indiranagar": (12.9719, 77.6412, 1200, 35, "Commercial"),
    "MG Road": (12.9756, 77.6066, 1300, 32, "Commercial"),
    "Jayanagar": (12.9250, 77.5938, 1100, 36, "Residential"),
    "Banashankari": (12.9255, 77.5468, 1000, 38, "Residential"),
    "Yeshwanthpur": (13.0285, 77.5409, 1150, 40, "Residential"),
    "Hebbal": (13.0358, 77.5970, 1400, 48, "Mixed"),
}
HOLIDAYS = ["2026-10-02", "2026-10-20", "2026-11-01", "2026-11-08"]
WEATHER = ["Clear", "Rain", "Fog"]


def _g(h, m, s):
    return np.exp(-((h - m) ** 2) / (2 * s * s))


def _profile(h, off, zone):
    am, pm = {"IT": (1.0, 1.05), "Commercial": (0.8, 1.0),
              "Residential": (0.95, 0.85), "Mixed": (0.9, 1.0)}[zone]
    wkday = 0.10 + am * _g(h, 9, 1.3) + pm * _g(h, 18.5, 1.6) + 0.35 * _g(h, 13.5, 2.5)
    mult = {"IT": 0.6, "Commercial": 1.1, "Residential": 0.8, "Mixed": 0.85}[zone]
    wkend = (0.10 + 0.55 * _g(h, 12.5, 3.2) + 0.45 * _g(h, 19, 2.0)) * mult
    return np.where(off, wkend, wkday)


def generate_dataset(days=60, end="2026-11-24", seed=42):
    rng = np.random.default_rng(seed)
    ts = pd.date_range(end=pd.Timestamp(end) - pd.Timedelta(minutes=15), periods=days * 96, freq="15min")
    n = len(ts)
    hf = np.asarray(ts.hour + ts.minute / 60)
    dow = np.asarray(ts.dayofweek)
    hol = np.asarray(ts.normalize().isin(pd.to_datetime(HOLIDAYS)))
    off = (dow >= 5) | hol
    wb = rng.choice(3, size=n // 16 + 1, p=[0.72, 0.20, 0.08])
    w = wb[np.arange(n) // 16]
    w = np.where((w == 2) & (hf >= 10), 0, w)
    rain = np.where(w == 1, rng.gamma(2.0, 2.0, n), 0).round(1)
    cn = lfilter([1], [1, -0.92], rng.normal(size=n)) / 2.5
    dayf = np.exp(rng.normal(0, 0.05, days))[np.arange(n) // 96]
    peak = ((hf >= 8) & (hf <= 10.5)) | ((hf >= 17) & (hf <= 20.5))
    night = (hf >= 22) | (hf < 5)
    frames = []
    for name, (lat, lon, cap, ff, zone) in AREAS.items():
        an = lfilter([1], [1, -0.9], rng.normal(size=n)) / 2.3
        demand = _profile(hf, off, zone) * cap * 1.4 * dayf * (1 + 0.05 * cn + 0.07 * an)
        demand = demand * np.where(w == 1, 0.93, np.where(w == 2, 0.95, 1.0))
        veh = np.clip(demand, 15, None)
        inc = np.convolve(rng.random(n) < 0.004, np.ones(4))[:n] > 0
        score = (100 * (1 - np.exp(-1.1 * (veh / cap) ** 2.4)) + np.where(w == 1, 8 + 0.8 * np.minimum(rain, 8), 0)
                 + np.where(w == 2, 5, 0) + inc * 18 + rng.normal(0, 2.5, n))
        score = np.clip(score, 0, 100).round(1)
        speed = np.clip(ff * (1 - 0.78 * score / 100) * (1 + rng.normal(0, 0.04, n)), 4, None).round(1)
        truck = 0.08 * np.where(night, 2.0, np.where(peak, 0.6, 1.0)) * (1.5 if name in ("Electronic City", "Hebbal") else 1)
        bus = 0.06 * np.where(peak, 1.3, 1.0)
        car = 0.32 * np.where(off, 1.15, 1.0)
        two = 0.44 * (1 + rng.normal(0, 0.03, n))
        sh = np.column_stack([two, car * np.ones(n), np.full(n, 0.10), bus * np.ones(n), truck * np.ones(n)])
        cnt = np.floor(veh[:, None] * sh / sh.sum(1, keepdims=True)).astype(int)
        total = cnt.sum(1)
        frames.append(pd.DataFrame({
            "timestamp": ts, "area": name, "latitude": lat, "longitude": lon, "zone": zone,
            "hour": ts.hour, "minute": ts.minute, "day_of_week": dow,
            "day_name": ts.day_name(), "is_weekend": (dow >= 5).astype(int), "is_holiday": hol.astype(int),
            "weather": np.array(WEATHER)[w], "rain_mm": rain,
            "two_wheeler": cnt[:, 0], "car": cnt[:, 1], "auto": cnt[:, 2], "bus": cnt[:, 3], "truck": cnt[:, 4],
            "total_vehicles": total, "avg_speed_kmph": speed,
            "density_veh_per_km": (total * 4 / speed).round(1),
            "congestion_score": score,
            "congestion_level": np.select([score < 35, score < 65], ["Low", "Medium"], "High"),
        }))
    return pd.concat(frames).sort_values(["timestamp", "area"]).reset_index(drop=True)


if __name__ == "__main__":
    d = generate_dataset()
    d.to_csv("data/traffic_data.csv", index=False)
    print(d.shape, d.congestion_level.value_counts(normalize=True).round(3).to_dict())
