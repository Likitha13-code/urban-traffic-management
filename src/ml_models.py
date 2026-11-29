"""Machine-learning layer: congestion classifiers (RF / DT / SVM) and multi-horizon forecasters."""
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             classification_report, mean_absolute_error, mean_squared_error, r2_score)
from .data_generator import AREAS, HOLIDAYS

CLASSES = ["Low", "Medium", "High"]
HORIZONS = {"15 min": 1, "30 min": 2, "60 min": 4}          # in 15-minute steps
HOL = pd.to_datetime(HOLIDAYS)
SVM_TRAIN_CAP = 12000                                        # SVM is O(n^2): train on a stratified-ish sample

CLF_CAT = ["area", "weather"]
CLF_NUM = ["hour_sin", "hour_cos", "day_of_week", "is_weekend", "is_holiday", "rain_mm",
           "two_wheeler", "car", "auto", "bus", "truck", "total_vehicles"]
FC_CAT = ["area", "weather"]
FC_NUM = ["hour_sin", "hour_cos", "day_of_week", "is_weekend", "is_holiday", "rain_mm", "total_vehicles",
          "avg_speed_kmph", "density_veh_per_km", "congestion_score", "score_lag1", "score_lag2",
          "score_lag4", "score_lag8", "score_roll4", "veh_lag4", "score_trend"]
FC_EXTRA = ["t_sin", "t_cos", "t_weekend"]
CAL_CAT = ["area", "weather"]
CAL_NUM = ["hour_sin", "hour_cos", "day_of_week", "is_weekend", "is_holiday"]


def level_from_score(s):
    return np.select([np.asarray(s) < 35, np.asarray(s) < 65], ["Low", "Medium"], "High")


def free_flow(area):
    return AREAS.get(area, (0, 0, 0, 40))[3]


def est_speed(area, score):
    return max(4.0, free_flow(area) * (1 - 0.78 * score / 100))


def add_time(df):
    d = df.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    hf = d["timestamp"].dt.hour + d["timestamp"].dt.minute / 60
    d["hour_sin"], d["hour_cos"] = np.sin(2 * np.pi * hf / 24), np.cos(2 * np.pi * hf / 24)
    return d


def time_split(d, frac=0.8):
    ts = np.sort(d["timestamp"].unique())
    cut = ts[int(len(ts) * frac)]
    return d[d["timestamp"] < cut], d[d["timestamp"] >= cut]


def _pre(cat, num):
    return ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat), ("n", StandardScaler(), num)])


# ----------------------------------------------------------------------------- classifiers
def train_classifiers(d):
    tr, te = time_split(d)
    cols = CLF_CAT + CLF_NUM
    specs = {
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=2, n_jobs=-1, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=42),
        "SVM (RBF)": SVC(kernel="rbf", C=5, gamma="scale", random_state=42),
    }
    out = {"models": {}, "cm": {}, "report": {}, "rows": []}
    for name, est in specs.items():
        Xtr, ytr = tr[cols], tr["congestion_level"]
        if name.startswith("SVM") and len(Xtr) > SVM_TRAIN_CAP:
            idx = Xtr.sample(SVM_TRAIN_CAP, random_state=42).index
            Xtr, ytr = Xtr.loc[idx], ytr.loc[idx]
        pipe = Pipeline([("pre", _pre(CLF_CAT, CLF_NUM)), ("m", est)])
        t0 = time.time()
        pipe.fit(Xtr, ytr)
        fit_s = time.time() - t0
        pred = pipe.predict(te[cols])
        p, r, f, _ = precision_recall_fscore_support(te["congestion_level"], pred, average="weighted", zero_division=0)
        out["rows"].append({"Algorithm": name, "Accuracy": accuracy_score(te["congestion_level"], pred),
                            "Precision": p, "Recall": r, "F1-Score": f, "Train time (s)": fit_s,
                            "Train rows": len(Xtr), "Test rows": len(te)})
        out["cm"][name] = confusion_matrix(te["congestion_level"], pred, labels=CLASSES)
        out["report"][name] = pd.DataFrame(classification_report(
            te["congestion_level"], pred, labels=CLASSES, output_dict=True, zero_division=0)).T.round(3)
        out["models"][name] = pipe
    out["metrics"] = pd.DataFrame(out["rows"])
    rf = out["models"]["Random Forest"]
    names = rf["pre"].get_feature_names_out()
    imp = pd.Series(rf["m"].feature_importances_, index=names)
    grp = imp.groupby(lambda n: "area" if "area_" in n else "weather" if "weather_" in n else n.split("__")[1]).sum()
    out["importance"] = grp.sort_values()
    return out


# ----------------------------------------------------------------------------- forecasters
def build_lag_frame(d):
    d = d.sort_values(["area", "timestamp"]).reset_index(drop=True)
    g = d.groupby("area")
    for k in (1, 2, 4, 8):
        d[f"score_lag{k}"] = g["congestion_score"].shift(k)
    d["score_roll4"] = g["congestion_score"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    d["veh_lag4"] = g["total_vehicles"].shift(4)
    d["score_trend"] = d["congestion_score"] - d["score_lag2"]
    for h, steps in HORIZONS.items():
        d[f"y_score_{h}"] = g["congestion_score"].shift(-steps)
        d[f"y_veh_{h}"] = g["total_vehicles"].shift(-steps)
    return d


def horizon_X(d, steps):
    X = d[FC_CAT + FC_NUM].copy()
    tf = d["timestamp"] + pd.Timedelta(minutes=15 * steps)
    hf = tf.dt.hour + tf.dt.minute / 60
    X["t_sin"], X["t_cos"] = np.sin(2 * np.pi * hf / 24), np.cos(2 * np.pi * hf / 24)
    X["t_weekend"] = ((tf.dt.dayofweek >= 5) | tf.dt.normalize().isin(HOL)).astype(int)
    return X


def _rf_reg(n=40, depth=14):
    return RandomForestRegressor(n_estimators=n, max_depth=depth, min_samples_leaf=5, max_features=0.5,
                                 max_samples=0.5, n_jobs=-1, random_state=42)


def _reg_metrics(ys, ps, yv, pv, baseline=None):
    m = {"Score MAE": mean_absolute_error(ys, ps), "Score RMSE": mean_squared_error(ys, ps) ** 0.5,
         "Score R2": r2_score(ys, ps), "Vehicles MAE": mean_absolute_error(yv, pv), "Vehicles R2": r2_score(yv, pv),
         "Level accuracy": accuracy_score(level_from_score(ys), level_from_score(ps))}
    if baseline is not None:
        m["Persistence MAE (baseline)"] = mean_absolute_error(ys, baseline)
    return m


def train_forecasters(lagf):
    d = add_time(lagf).dropna(subset=FC_NUM)
    tr, te = time_split(d)
    res = {}
    for h, steps in HORIZONS.items():
        tr_h, te_h = tr.dropna(subset=[f"y_score_{h}"]), te.dropna(subset=[f"y_score_{h}"])
        Xtr, Xte = horizon_X(tr_h, steps), horizon_X(te_h, steps)
        cat, num = FC_CAT, FC_NUM + FC_EXTRA
        ms = Pipeline([("pre", _pre(cat, num)), ("m", _rf_reg())]).fit(Xtr, tr_h[f"y_score_{h}"])
        mv = Pipeline([("pre", _pre(cat, num)), ("m", _rf_reg())]).fit(Xtr, tr_h[f"y_veh_{h}"])
        ps, pv = np.clip(ms.predict(Xte), 0, 100), mv.predict(Xte)
        res[h] = {"score": ms, "veh": mv, "metrics": _reg_metrics(
            te_h[f"y_score_{h}"], ps, te_h[f"y_veh_{h}"], pv, te_h["congestion_score"])}
    return res


def train_calendar(d):
    tr, te = time_split(d)
    cols = CAL_CAT + CAL_NUM
    ms = Pipeline([("pre", _pre(CAL_CAT, CAL_NUM)), ("m", _rf_reg(40, 12))]).fit(tr[cols], tr["congestion_score"])
    mv = Pipeline([("pre", _pre(CAL_CAT, CAL_NUM)), ("m", _rf_reg(40, 12))]).fit(tr[cols], tr["total_vehicles"])
    ps, pv = np.clip(ms.predict(te[cols]), 0, 100), mv.predict(te[cols])
    return {"score": ms, "veh": mv, "metrics": _reg_metrics(te["congestion_score"], ps, te["total_vehicles"], pv)}


def train_all(df):
    d = add_time(df)
    lagf = build_lag_frame(df)
    return {"clf": train_classifiers(d), "lagf": add_time(lagf), "fc": train_forecasters(lagf),
            "cal": train_calendar(d)}


def forecast_metrics_table(art):
    rows = [{"Model": f"Next {h}", **v["metrics"]} for h, v in art["fc"].items()]
    rows.append({"Model": "Next 24 hours (calendar model)", **art["cal"]["metrics"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- inference
def _finish(df):
    df["level"] = level_from_score(df["pred_score"])
    df["est_speed"] = [est_speed(a, s) for a, s in zip(df["area"], df["pred_score"])]
    df["density"] = df["pred_vehicles"] * 4 / df["est_speed"]
    return df


def predict_horizons(art, ref_ts):
    cur = art["lagf"][art["lagf"]["timestamp"] == ref_ts].dropna(subset=FC_NUM)
    rows = []
    for h, steps in HORIZONS.items():
        X = horizon_X(cur, steps)
        df = pd.DataFrame({"area": cur["area"].values, "horizon": h, "minutes": steps * 15,
                           "target_time": cur["timestamp"].values + pd.Timedelta(minutes=15 * steps),
                           "current_score": cur["congestion_score"].values,
                           "pred_score": np.clip(art["fc"][h]["score"].predict(X), 0, 100),
                           "pred_vehicles": np.clip(art["fc"][h]["veh"].predict(X), 0, None),
                           "actual_score": cur[f"y_score_{h}"].values})
        rows.append(_finish(df))
    return pd.concat(rows, ignore_index=True)


def predict_24h(art, ref_ts, weather="Clear", areas=None):
    areas = areas or sorted(art["lagf"]["area"].unique())
    hours = pd.date_range(ref_ts.floor("h") + pd.Timedelta(hours=1), periods=24, freq="h")
    g = pd.DataFrame([(a, t) for a in areas for t in hours], columns=["area", "timestamp"])
    g["weather"] = weather
    g["day_of_week"] = g["timestamp"].dt.dayofweek
    g["is_holiday"] = g["timestamp"].dt.normalize().isin(HOL).astype(int)
    g["is_weekend"] = (g["day_of_week"] >= 5).astype(int)
    g = add_time(g)
    X = g[CAL_CAT + CAL_NUM]
    g["pred_score"] = np.clip(art["cal"]["score"].predict(X), 0, 100)
    g["pred_vehicles"] = np.clip(art["cal"]["veh"].predict(X), 0, None)
    return _finish(g)
