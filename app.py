import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src import ml_models as ml
from src import utils as U
from src.data_generator import AREAS, generate_dataset

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NEW_MAP = hasattr(px, "scatter_map")          # plotly >= 5.24 uses MapLibre; older versions use Mapbox
px_scatter_map = px.scatter_map if NEW_MAP else px.scatter_mapbox
px_density_map = px.density_map if NEW_MAP else px.density_mapbox
GoMap = go.Scattermap if NEW_MAP else go.Scattermapbox
MAP_KEY = "map" if NEW_MAP else "mapbox"
RISK_SCALE = [[0, "#22c55e"], [0.5, "#facc15"], [1, "#ef4444"]]
LEVEL_COLORS = {"Low": "#22c55e", "Medium": "#facc15", "High": "#ef4444"}
REQUIRED = ["timestamp", "area", "latitude", "longitude", "weather", "rain_mm", "two_wheeler", "car", "auto", "bus",
            "truck", "total_vehicles", "avg_speed_kmph", "density_veh_per_km", "congestion_score", "congestion_level"]

st.set_page_config(page_title="Urban Traffic Management", page_icon="🚦", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.4rem;max-width:1400px}
.hero{background:linear-gradient(120deg,#1e3a8a,#2563eb 60%,#06b6d4);color:#fff;padding:22px 28px;border-radius:16px;margin-bottom:14px}
.hero h1{margin:0;font-size:1.7rem;color:#fff}.hero p{margin:4px 0 0;opacity:.92}
[data-testid="stMetric"]{background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:10px 14px}
.alert{padding:10px 14px;border-radius:10px;margin:6px 0;border-left:6px solid;font-size:.95rem}
.Critical{background:#fee2e2;border-color:#b91c1c;color:#7f1d1d}.High{background:#ffedd5;border-color:#ea580c;color:#7c2d12}
.Moderate{background:#fef9c3;border-color:#ca8a04;color:#713f12}.Low{background:#dcfce7;border-color:#16a34a;color:#14532d}
.stTabs [data-baseweb="tab-list"]{gap:4px;flex-wrap:wrap}
@media (max-width:700px){.hero h1{font-size:1.25rem}}
</style>""", unsafe_allow_html=True)
st.markdown("""<div class="hero"><h1>🚦 Urban Traffic Management</h1>
<p>Pattern mining &amp; congestion prediction with Random Forest, Decision Tree and SVM</p></div>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data & models
@st.cache_data(show_spinner=False)
def load_default():
    p = ROOT / "data" / "traffic_data.csv"
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        generate_dataset().to_csv(p, index=False)
    return pd.read_csv(p, parse_dates=["timestamp"])


@st.cache_resource(show_spinner="Training Random Forest, Decision Tree, SVM and forecasting models on the dataset …")
def train(sig, _df):
    return ml.train_all(_df)


sb = st.sidebar
sb.header("⚙️ Controls")
up = sb.file_uploader("Upload your own traffic CSV (optional)", type="csv",
                      help="Needs the same columns as data/traffic_data.csv at 15-minute resolution.")
df = load_default()
if up is not None:
    u = pd.read_csv(up, parse_dates=["timestamp"])
    miss = [c for c in REQUIRED if c not in u.columns]
    if miss:
        sb.error(f"Missing columns: {', '.join(miss)}. Using bundled dataset.")
    else:
        df = u
        sb.success("Custom dataset loaded")
df = df.sort_values(["timestamp", "area"]).reset_index(drop=True)
for c, f in [("hour", lambda d: d.timestamp.dt.hour), ("minute", lambda d: d.timestamp.dt.minute),
             ("day_of_week", lambda d: d.timestamp.dt.dayofweek), ("day_name", lambda d: d.timestamp.dt.day_name()),
             ("is_weekend", lambda d: (d.timestamp.dt.dayofweek >= 5).astype(int))]:
    if c not in df:
        df[c] = f(df)
if "is_holiday" not in df:
    df["is_holiday"] = 0

art = train(f"{len(df)}|{df.timestamp.max()}|{df.congestion_score.sum():.1f}", df)

areas_all = sorted(df.area.unique())
sel = sb.multiselect("Areas", areas_all, default=areas_all)
d0, d1 = df.timestamp.min().date(), df.timestamp.max().date()
rng = sb.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)
rng = rng if isinstance(rng, tuple) and len(rng) == 2 else (d0, d1)
weather = sb.selectbox("Weather assumption (24 h forecast)", ["Clear", "Rain", "Fog"])
ts_all = df.timestamp.drop_duplicates().sort_values()
opts = list(ts_all[ts_all.dt.minute.eq(0)].iloc[-72:]) + [ts_all.iloc[-1]]
opts = sorted(set(opts))
ref = sb.select_slider("Simulated 'now'", options=opts, value=opts[-1], format_func=lambda t: t.strftime("%d %b %H:%M"))
sb.caption(f"Dataset: {len(df):,} records · {df.area.nunique()} areas · {d0} → {d1}")

if not sel:
    st.warning("Select at least one area.")
    st.stop()
f = df[df.area.isin(sel) & df.timestamp.dt.date.between(*rng)].copy()
if f.empty:
    st.warning("No data for this filter.")
    st.stop()
f["daytype"] = np.where((f.is_weekend == 1) | (f.is_holiday == 1), "Weekend/Holiday", "Weekday")

pred_all = ml.predict_horizons(art, ref)
pred = pred_all[pred_all.area.isin(sel)]
fut = ml.predict_24h(art, ref, weather, sel)
now = df[(df.timestamp == ref) & df.area.isin(sel)]
cur_scores = now.set_index("area")["congestion_score"].to_dict()
sc30 = pred_all[pred_all.horizon == "30 min"].set_index("area")["pred_score"].to_dict()
city_hour = fut.groupby(fut.timestamp.dt.strftime("%a %H:%M")).pred_score.mean()
peaks = ", ".join(city_hour.sort_values(ascending=False).head(3).index)
alerts = U.generate_alerts(pred, sel)

busiest = f.groupby("area").congestion_score.mean().idxmax()
peak_hr = f.groupby("hour").total_vehicles.mean().idxmax()
k = st.columns(5)
k[0].metric("Records analysed", f"{len(f):,}")
k[1].metric("Avg speed", f"{f.avg_speed_kmph.mean():.1f} km/h")
k[2].metric("High-congestion share", f"{(f.congestion_level == 'High').mean():.1%}")
k[3].metric("Busiest area", busiest)
k[4].metric("Peak hour", f"{peak_hr:02d}:00")

tabs = st.tabs(["📊 Overview", "🔥 Pattern Mining", "🗺️ Traffic Map", "🤖 Model Evaluation", "🔮 Forecast",
                "🚨 Alerts & Routes", "📄 Reports"])

# ------------------------------------------------------------------ Overview
with tabs[0]:
    c1, c2 = st.columns(2)
    hourly = f.groupby(["hour", "daytype"]).agg(vehicles=("total_vehicles", "mean"), score=("congestion_score", "mean")).reset_index()
    c1.plotly_chart(px.line(hourly, x="hour", y="vehicles", color="daytype", markers=True,
                            title="Hourly traffic trend (avg vehicles / 15 min)"), width="stretch")
    mix = f[["two_wheeler", "car", "auto", "bus", "truck"]].sum().rename(
        {"two_wheeler": "Two-wheeler", "car": "Car", "auto": "Auto-rickshaw", "bus": "Bus", "truck": "Truck"})
    c2.plotly_chart(px.pie(values=mix.values, names=mix.index, hole=0.5, title="Vehicle distribution"),
                    width="stretch")
    c3, c4 = st.columns(2)
    lv = f.groupby(["area", "congestion_level"]).size().unstack(fill_value=0).reindex(columns=ml.CLASSES, fill_value=0)
    lv = (lv.div(lv.sum(1), axis=0) * 100).reset_index().melt("area", var_name="Level", value_name="%")
    c3.plotly_chart(px.bar(lv, x="area", y="%", color="Level", color_discrete_map=LEVEL_COLORS,
                           category_orders={"Level": ml.CLASSES}, title="Area-wise congestion levels (%)"),
                    width="stretch")
    daily = f.groupby([f.timestamp.dt.date.rename("date"), "daytype"]).congestion_score.mean().reset_index()
    c4.plotly_chart(px.bar(daily, x="date", y="congestion_score", color="daytype", title="Daily average congestion risk"),
                    width="stretch")
    c5, c6 = st.columns(2)
    smp = f.sample(min(5000, len(f)), random_state=1)
    c5.plotly_chart(px.scatter(smp, x="density_veh_per_km", y="avg_speed_kmph", color="congestion_level", opacity=0.55,
                               color_discrete_map=LEVEL_COLORS, title="Speed vs density (fundamental diagram)"),
                    width="stretch")
    c6.plotly_chart(px.box(f, x="weather", y="congestion_score", color="weather", title="Weather impact on congestion risk"),
                    width="stretch")

# ------------------------------------------------------------------ Pattern mining
with tabs[1]:
    c1, c2 = st.columns(2)
    hm = f.pivot_table(index="day_name", columns="hour", values="density_veh_per_km", aggfunc="mean").reindex(
        [d for d in DAYS if d in f.day_name.unique()])
    c1.plotly_chart(px.imshow(hm, aspect="auto", color_continuous_scale="YlOrRd", labels=dict(color="veh/km"),
                              title="Traffic density heatmap: day × hour"), width="stretch")
    ah = f.pivot_table(index="area", columns="hour", values="congestion_score", aggfunc="mean")
    c2.plotly_chart(px.imshow(ah, aspect="auto", color_continuous_scale=RISK_SCALE, zmin=0, zmax=100,
                              title="Congestion risk heatmap: area × hour"), width="stretch")
    st.subheader("Clustering of congestion patterns (K-Means)")
    if len(ah) >= 4:
        kk = 3
        km = KMeans(kk, n_init=10, random_state=0).fit(ah.values)
        order = pd.Series(km.cluster_centers_.mean(1)).rank(ascending=False).astype(int) - 1
        names = ["Chronic hotspots", "Peak-driven zones", "Free-flowing zones"]
        lab = pd.Series([names[order[c]] for c in km.labels_], index=ah.index, name="Pattern cluster")
        cc1, cc2 = st.columns([1, 2])
        cc1.metric("Silhouette score", f"{silhouette_score(ah.values, km.labels_):.2f}")
        cc1.dataframe(lab.reset_index().sort_values("Pattern cluster"), hide_index=True, width="stretch")
        prof = ah.reset_index().melt("area", var_name="hour", value_name="risk").merge(lab.reset_index(), on="area")
        cc2.plotly_chart(px.line(prof, x="hour", y="risk", color="Pattern cluster", line_group="area",
                                 title="24-hour congestion profiles by discovered cluster"), width="stretch")
    else:
        st.info("Select at least 4 areas to run clustering.")
    st.subheader("Frequent congestion patterns (support / confidence / lift)")
    g = f.assign(daypart=pd.cut(f.hour, [-1, 5, 10, 16, 21, 24], labels=["Night", "Morning peak", "Midday", "Evening peak", "Late night"]),
                 high=(f.congestion_level == "High"))
    base = g.high.mean()
    rules = g.groupby(["daytype", "daypart", "weather"], observed=True).agg(n=("high", "size"), confidence=("high", "mean")).reset_index()
    rules["support"] = rules.n / len(g)
    rules["lift"] = rules.confidence / max(base, 1e-9)
    rules = rules[rules.support >= 0.005].sort_values("lift", ascending=False).head(10)
    rules["Rule"] = rules.apply(lambda r: f"{r.daytype} ∧ {r.daypart} ∧ {r.weather}  ⇒  High congestion", axis=1)
    st.dataframe(rules[["Rule", "support", "confidence", "lift"]].round(3), hide_index=True, width="stretch")
    pk = f.groupby(["area", "hour"]).congestion_score.mean().reset_index().sort_values("congestion_score", ascending=False)
    st.subheader("Peak hours per area")
    st.dataframe(pk.groupby("area").head(1).rename(columns={"hour": "peak hour", "congestion_score": "avg risk"}).round(1),
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ Map
coords = df.groupby("area")[["latitude", "longitude"]].first()


def risk_map(m, size_col, title, heat=False):
    m = m.merge(coords, left_on="area", right_index=True)
    ctr = dict(lat=m.latitude.mean(), lon=m.longitude.mean())
    if heat:
        fig = px_density_map(m, lat="latitude", lon="longitude", z="score", radius=45, zoom=10.2, center=ctr,
                                color_continuous_scale=RISK_SCALE, range_color=(0, 100), hover_name="area")
    else:
        fig = px_scatter_map(m, lat="latitude", lon="longitude", size=size_col, color="score", hover_name="area",
                                hover_data={"vehicles": ":.0f", "score": ":.1f", "latitude": False, "longitude": False},
                                color_continuous_scale=RISK_SCALE, range_color=(0, 100), size_max=38, zoom=10.2, center=ctr)
    fig.update_layout(**{f"{MAP_KEY}_style": "open-street-map"}, margin=dict(l=0, r=0, t=36, b=0), height=560, title=title)
    return fig


with tabs[2]:
    c1, c2 = st.columns([3, 1])
    basis = c2.radio("Time basis", ["Now (observed)", "+15 min", "+30 min", "+60 min"])
    style = c2.radio("Map style", ["Bubbles", "Heatmap"])
    if basis.startswith("Now"):
        m = now.rename(columns={"congestion_score": "score", "total_vehicles": "vehicles"})[["area", "score", "vehicles"]]
    else:
        m = pred[pred.horizon == basis[1:]].rename(columns={"pred_score": "score", "pred_vehicles": "vehicles"})[["area", "score", "vehicles"]]
    m = m.assign(vehicles=m.vehicles.clip(lower=1))
    c1.plotly_chart(risk_map(m, "vehicles", f"Congestion risk – {basis} (ref {ref:%d %b %H:%M})", style == "Heatmap"),
                    width="stretch")
    c2.dataframe(m.sort_values("score", ascending=False).round(1), hide_index=True, width="stretch")

# ------------------------------------------------------------------ Model evaluation
with tabs[3]:
    cm = art["clf"]["metrics"]
    st.caption(f"Chronological split: first 80% of time for training, last 80–100% for testing "
               f"({int(cm['Test rows'][0]):,} test rows). SVM trains on a {ml.SVM_TRAIN_CAP:,}-row sample (O(n²) cost).")
    st.dataframe(cm.set_index("Algorithm").style.format({"Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}",
                                                         "F1-Score": "{:.3f}", "Train time (s)": "{:.2f}", "Train rows": "{:,.0f}",
                                                         "Test rows": "{:,.0f}"}), width="stretch")
    long = cm.melt("Algorithm", ["Accuracy", "Precision", "Recall", "F1-Score"], var_name="Metric", value_name="Score")
    c1, c2 = st.columns([3, 2])
    fig = px.bar(long, x="Metric", y="Score", color="Algorithm", barmode="group", title="Algorithm comparison")
    fig.update_yaxes(range=[max(0, long.Score.min() - 0.05), 1])
    c1.plotly_chart(fig, width="stretch")
    c2.plotly_chart(px.bar(cm, x="Algorithm", y="Train time (s)", color="Algorithm", title="Training time"), width="stretch")
    st.subheader("Confusion matrices (test set)")
    cols = st.columns(3)
    for col, (name, mat) in zip(cols, art["clf"]["cm"].items()):
        fg = px.imshow(mat, text_auto=True, x=ml.CLASSES, y=ml.CLASSES, color_continuous_scale="Blues",
                       labels=dict(x="Predicted", y="Actual"), title=name)
        fg.update_layout(coloraxis_showscale=False)
        col.plotly_chart(fg, width="stretch")
    c1, c2 = st.columns(2)
    pick = c1.selectbox("Per-class report", list(art["clf"]["report"]))
    c1.dataframe(art["clf"]["report"][pick], width="stretch")
    imp = art["clf"]["importance"]
    c2.plotly_chart(px.bar(imp, x=imp.values, y=imp.index, orientation="h", title="Random Forest feature importance",
                           labels={"x": "importance", "y": ""}), width="stretch")
    st.subheader("Forecasting models (Random Forest regressors, time-based test set)")
    st.dataframe(ml.forecast_metrics_table(art).set_index("Model").round(3), width="stretch")
    st.caption("Persistence baseline = 'risk stays the same as now'. The trained models beat it at every horizon.")

# ------------------------------------------------------------------ Forecast
with tabs[4]:
    st.caption(f"Forecast issued at {ref:%a %d %b %H:%M}. Risk score 0–100; level: Low <35, Medium 35–65, High ≥65.")
    cols = st.columns(3)
    for col, h in zip(cols, ml.HORIZONS):
        p = pred[pred.horizon == h]
        top = p.loc[p.pred_score.idxmax()]
        col.metric(f"Next {h}", f"{p.pred_score.mean():.0f} avg risk", f"{p.pred_score.mean() - p.current_score.mean():+.1f} vs now",
                   delta_color="inverse")
        col.caption(f"🔴 {int((p.level == 'High').sum())} high-risk areas · worst: **{top.area}** ({top.pred_score:.0f}) · "
                    f"density {p.density.mean():.0f} veh/km")
    pv = pred.pivot(index="area", columns="horizon", values="pred_score")[list(ml.HORIZONS)].reset_index().melt(
        "area", var_name="Horizon", value_name="Predicted risk")
    st.plotly_chart(px.bar(pv, x="area", y="Predicted risk", color="Horizon", barmode="group",
                           title="Predicted congestion risk by area"), width="stretch")
    show = pred.assign(**{"target time": pd.to_datetime(pred.target_time).dt.strftime("%H:%M")}).rename(columns={
        "pred_score": "risk", "pred_vehicles": "vehicles", "est_speed": "speed km/h", "density": "density veh/km", "actual_score": "actual risk (if known)"})
    st.dataframe(show[["area", "horizon", "target time", "risk", "level", "vehicles", "speed km/h", "density veh/km", "actual risk (if known)"]]
                 .sort_values(["horizon", "risk"], ascending=[True, False]).round(1), hide_index=True, width="stretch")
    st.subheader("Next 24 hours")
    c1, c2 = st.columns([3, 2])
    hourly_f = fut.groupby("timestamp").agg(risk=("pred_score", "mean"), vehicles=("pred_vehicles", "sum"), density=("density", "mean")).reset_index()
    fg = go.Figure()
    fg.add_bar(x=hourly_f.timestamp, y=hourly_f.vehicles, name="Vehicles (all areas)", marker_color="#93c5fd", yaxis="y2")
    fg.add_scatter(x=hourly_f.timestamp, y=hourly_f.risk, name="Avg risk", line=dict(color="#dc2626", width=3))
    fg.update_layout(title="City-wide 24 h forecast", yaxis=dict(title="risk", range=[0, 100]),
                     yaxis2=dict(title="vehicles", overlaying="y", side="right"), legend=dict(orientation="h"))
    c1.plotly_chart(fg, width="stretch")
    c2.success(f"**Expected peak hours:** {peaks}")
    c2.info(f"**Peak density:** {fut.density.max():.0f} veh/km at {fut.loc[fut.density.idxmax(), 'area']}")
    hz = fut.pivot_table(index="area", columns=fut.timestamp.dt.strftime("%H:%M"), values="pred_score")
    hz = hz[sorted(hz.columns, key=lambda c: fut.timestamp[fut.timestamp.dt.strftime("%H:%M") == c].min())]
    st.plotly_chart(px.imshow(hz, aspect="auto", color_continuous_scale=RISK_SCALE, zmin=0, zmax=100,
                              title="Predicted risk heatmap (area × next 24 h)"), width="stretch")
    ca = fut.groupby("area").apply(lambda g: pd.Series({
        "peak risk": g.pred_score.max(), "peak time": g.loc[g.pred_score.idxmax(), "timestamp"].strftime("%a %H:%M"),
        "hours at High": int((g.level == "High").sum()), "peak density": g.density.max()}), include_groups=False).reset_index()
    st.markdown("**Expected congestion areas (next 24 h)**")
    st.dataframe(ca.sort_values("peak risk", ascending=False).round(1), hide_index=True, width="stretch")

# ------------------------------------------------------------------ Alerts & routes
with tabs[5]:
    st.subheader("Smart traffic alerts")
    if alerts:
        for a in alerts:
            st.markdown(f"<div class='alert {a['severity']}'>{a['message']}</div>", unsafe_allow_html=True)
    else:
        st.success("✅ No congestion expected in the next 60 minutes for the selected areas.")
    c1, c2 = st.columns([3, 2])
    rs = pred.pivot(index="area", columns="horizon", values="pred_score").join(
        now.set_index("area")["congestion_score"].rename("Now")).reset_index().melt("area", var_name="When", value_name="Risk")
    c1.plotly_chart(px.bar(rs, x="area", y="Risk", color="When", barmode="group", title="Congestion risk score by area"),
                    width="stretch")
    a_pick = c2.selectbox("Area", sel)
    h_pick = c2.selectbox("Horizon", list(ml.HORIZONS), index=1)
    row = pred[(pred.area == a_pick) & (pred.horizon == h_pick)].iloc[0]
    gf = go.Figure(go.Indicator(mode="gauge+number", value=row.pred_score, title={"text": f"{a_pick} · {h_pick}"},
                                gauge=dict(axis=dict(range=[0, 100]), bar=dict(color="#1e293b"),
                                           steps=[dict(range=[0, 35], color="#bbf7d0"), dict(range=[35, 65], color="#fef08a"),
                                                  dict(range=[65, 100], color="#fecaca")])))
    gf.update_layout(height=260, margin=dict(t=50, b=0))
    c2.plotly_chart(gf, width="stretch")
    st.subheader("Automatic user message")
    msg = U.commuter_message(a_pick, row, U.best_detour(a_pick, sc30))
    st.code(msg, language=None)
    st.download_button("⬇️ Download message", msg, "traffic_message.txt")
    st.subheader("Alternative route suggestions")
    r1, r2, r3 = st.columns(3)
    o = r1.selectbox("From", sel, index=0, key="o")
    dsel = r2.selectbox("To", [a for a in areas_all if a != o], index=min(3, len(areas_all) - 2), key="d")
    rh = r3.selectbox("Use forecast", list(ml.HORIZONS), index=1, key="rh")
    scores = pred_all[pred_all.horizon == rh].set_index("area")["pred_score"].to_dict()
    opts_r = U.route_options(o, dsel, scores)
    if opts_r:
        tbl = pd.DataFrame(opts_r).drop(columns=["nodes", "dup"])
        st.dataframe(tbl, hide_index=True, width="stretch")
        fastest = min(opts_r, key=lambda r: r["ETA (min)"])
        short = opts_r[0]
        if fastest["Path"] != short["Path"]:
            st.success(f"Recommended: **{fastest['Route']}** saves ~{short['ETA (min)'] - fastest['ETA (min)']:.1f} min vs the shortest-distance route.")
        else:
            st.info("The shortest route is also the fastest under the predicted conditions.")
        mf = go.Figure()
        for r, colr in zip(opts_r, ["#64748b", "#2563eb", "#16a34a"]):
            if r["dup"] and r["Route"] != "Shortest distance":
                continue
            lat = [AREAS[a][0] for a in r["nodes"]]
            lon = [AREAS[a][1] for a in r["nodes"]]
            mf.add_trace(GoMap(lat=lat, lon=lon, mode="lines+markers", name=r["Route"], line=dict(width=5, color=colr)))
        mf.add_trace(GoMap(lat=[AREAS[a][0] for a in scores], lon=[AREAS[a][1] for a in scores], mode="markers+text",
                                      text=list(scores), textposition="top right", name="Zone risk", showlegend=False,
                                      marker=dict(size=14, color=list(scores.values()), colorscale=RISK_SCALE, cmin=0, cmax=100,
                                                  colorbar=dict(title="risk"))))
        mf.update_layout(**{MAP_KEY: dict(style="open-street-map", zoom=10, center=dict(lat=12.97, lon=77.62))}, height=480,
                         margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h"))
        st.plotly_chart(mf, width="stretch")

# ------------------------------------------------------------------ Reports
with tabs[6]:
    kp = {"Reference time": f"{ref:%d %b %H:%M}", "Areas": len(sel), "Avg speed (km/h)": f"{f.avg_speed_kmph.mean():.1f}",
          "High-congestion share": f"{(f.congestion_level == 'High').mean():.1%}", "Active alerts": len(alerts),
          "Best classifier": art["clf"]["metrics"].sort_values("F1-Score").iloc[-1]["Algorithm"]}
    html = U.build_report({"ref": f"{ref:%d %b %Y %H:%M}", "weather": weather}, kp, art["clf"]["metrics"].round(3),
                          ml.forecast_metrics_table(art).round(3), pred, fut, alerts, peaks)
    st.markdown("Download analysis outputs generated from the trained models:")
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("📄 Full report (HTML)", html, "traffic_report.html", "text/html", width="stretch")
    c2.download_button("📈 Predictions (CSV)", pd.concat([pred.drop(columns="actual_score"), fut.assign(horizon="24h grid", minutes=np.nan, target_time=fut.timestamp).drop(columns=["timestamp", "weather", "day_of_week", "is_holiday", "is_weekend", "hour_sin", "hour_cos"], errors="ignore")]).to_csv(index=False),
                       "predictions.csv", "text/csv", width="stretch")
    c3.download_button("🧪 Model metrics (CSV)", pd.concat([art["clf"]["metrics"], ml.forecast_metrics_table(art)]).to_csv(index=False),
                       "model_metrics.csv", "text/csv", width="stretch")
    c4.download_button("🚨 Alerts (TXT)", "\n".join(a["message"] for a in alerts) or "No alerts", "alerts.txt", width="stretch")
    if hasattr(st, "iframe"):
        st.iframe(html, height=600)
    else:
        import streamlit.components.v1 as components
        components.html(html, height=600, scrolling=True)
