"""Routing, alerts, messages and report generation."""
import heapq
import math
from datetime import datetime
import pandas as pd
from .data_generator import AREAS
from .ml_models import free_flow

EDGES = [("Silk Board", "Koramangala"), ("Silk Board", "Jayanagar"), ("Silk Board", "Electronic City"),
         ("Silk Board", "Marathahalli"), ("Silk Board", "Banashankari"), ("Koramangala", "Indiranagar"),
         ("Koramangala", "MG Road"), ("Indiranagar", "MG Road"), ("Indiranagar", "Marathahalli"),
         ("Indiranagar", "KR Puram"), ("Marathahalli", "Whitefield"), ("Marathahalli", "KR Puram"),
         ("KR Puram", "Whitefield"), ("KR Puram", "Hebbal"), ("MG Road", "Hebbal"), ("MG Road", "Yeshwanthpur"),
         ("MG Road", "Jayanagar"), ("Jayanagar", "Banashankari"), ("Hebbal", "Yeshwanthpur"),
         ("Banashankari", "Yeshwanthpur")]


def haversine(a, b):
    (la1, lo1), (la2, lo2) = AREAS[a][:2], AREAS[b][:2]
    p1, p2 = math.radians(la1), math.radians(la2)
    x = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(x)) * 1.3          # 1.3 = road-winding factor


GRAPH = {}
for _a, _b in EDGES:
    _d = haversine(_a, _b)
    GRAPH.setdefault(_a, {})[_b] = _d
    GRAPH.setdefault(_b, {})[_a] = _d


def _minutes(u, v, km, scores):
    sp = (free_flow(u) * (1 - 0.78 * scores[u] / 100) + free_flow(v) * (1 - 0.78 * scores[v] / 100)) / 2
    return km / max(sp, 4) * 60 + scores[v] / 100 * 5          # + junction delay


def dijkstra(src, dst, cost, banned=()):
    pq, seen = [(0, src, [src])], set()
    while pq:
        c, u, path = heapq.heappop(pq)
        if u == dst:
            return path
        if u in seen:
            continue
        seen.add(u)
        for v, km in GRAPH.get(u, {}).items():
            if v not in seen and v not in banned:
                heapq.heappush(pq, (c + cost(u, v, km), v, path + [v]))
    return None


def route_options(src, dst, scores):
    """Return up to three routes: shortest distance, fastest (risk-aware), avoiding High-risk zones."""
    cfg = {"Shortest distance": (lambda u, v, km: km, ()),
           "Fastest (risk-aware)": (lambda u, v, km: _minutes(u, v, km, scores), ()),
           "Avoid congested zones": (lambda u, v, km: _minutes(u, v, km, scores),
                                     {a for a, s in scores.items() if s >= 65 and a not in (src, dst)})}
    out, seen = [], set()
    for name, (cost, banned) in cfg.items():
        path = dijkstra(src, dst, cost, banned)
        if not path:
            continue
        km = sum(GRAPH[a][b] for a, b in zip(path, path[1:]))
        mins = sum(_minutes(a, b, GRAPH[a][b], scores) for a, b in zip(path, path[1:]))
        out.append({"Route": name, "Path": " → ".join(path), "nodes": path, "Distance (km)": round(km, 1),
                    "ETA (min)": round(mins, 1), "Avg risk": round(sum(scores[a] for a in path) / len(path), 1),
                    "dup": tuple(path) in seen})
        seen.add(tuple(path))
    return out


def best_detour(area, scores):
    nb = GRAPH.get(area, {})
    if not nb:
        return None
    n = min(nb, key=lambda a: scores.get(a, 100))
    return n, scores.get(n, 0)


def severity(score):
    return "Critical" if score >= 80 else "High" if score >= 65 else "Moderate" if score >= 50 else "Low"


def generate_alerts(pred, areas=None):
    """Alert per area at its first horizon with risk >= 50 (or sharp rise)."""
    alerts = []
    for area, g in pred.groupby("area"):
        if areas is not None and area not in areas:
            continue
        g = g.sort_values("minutes")
        scores = pred[pred["horizon"] == "30 min"].set_index("area")["pred_score"].to_dict()
        hit = g[(g["pred_score"] >= 50) | (g["pred_score"] - g["current_score"] >= 15)]
        if hit.empty:
            continue
        r = hit.iloc[0]
        peak = g.loc[g["pred_score"].idxmax()]
        sev = severity(peak["pred_score"])
        det = best_detour(area, scores)
        advice = f" Suggested diversion via {det[0]} (risk {det[1]:.0f}/100)." if det and peak["pred_score"] >= 50 else ""
        icon = {"Critical": "🚨", "High": "🔴", "Moderate": "🟠", "Low": "🟡"}[sev]
        alerts.append({"area": area, "severity": sev, "minutes": int(r["minutes"]), "score": round(peak["pred_score"], 1),
                       "speed": round(peak["est_speed"], 1),
                       "message": f"{icon} {sev.upper()} congestion expected at {area} in ~{int(r['minutes'])} min "
                                  f"(risk {peak['pred_score']:.0f}/100, est. speed {peak['est_speed']:.0f} km/h).{advice}"})
    return sorted(alerts, key=lambda a: -a["score"])


def commuter_message(area, row, detour):
    lvl = row["level"]
    tip = {"High": "Delay your trip by 30–45 minutes or use public transport.",
           "Medium": "Expect slow-moving traffic; allow 10–15 extra minutes.",
           "Low": "Roads are expected to be clear. Safe travels!"}[lvl]
    alt = f" Alternative: route via {detour[0]}." if detour and lvl != "Low" else ""
    return (f"🚦 Traffic Update – {area}\nAt {pd.Timestamp(row['target_time']).strftime('%H:%M')} congestion is expected to be "
            f"{lvl.upper()} (risk {row['pred_score']:.0f}/100, ~{row['est_speed']:.0f} km/h).\n{tip}{alt}")


def build_report(meta, kpis, clf_metrics, fc_metrics, pred, fut, alerts, peaks):
    css = ("body{font-family:Segoe UI,Arial,sans-serif;margin:32px;color:#0f172a}h1{color:#1d4ed8}"
           "h2{border-bottom:2px solid #e2e8f0;padding-bottom:4px;margin-top:28px}table{border-collapse:collapse;width:100%;"
           "font-size:13px}th,td{border:1px solid #cbd5e1;padding:6px 8px;text-align:right}th{background:#eff6ff}"
           "td:first-child,th:first-child{text-align:left}.k{display:inline-block;background:#f1f5f9;border-radius:8px;"
           "padding:10px 16px;margin:4px 8px 4px 0}.k b{display:block;font-size:20px;color:#1d4ed8}")
    t = lambda d: d.to_html(index=False, float_format=lambda x: f"{x:.3f}" if abs(x) < 10 else f"{x:.1f}")
    ksp = "".join(f"<div class='k'>{k}<b>{v}</b></div>" for k, v in kpis.items())
    al = "".join(f"<li>{a['message']}</li>" for a in alerts) or "<li>No alerts.</li>"
    top = (fut.groupby("area").agg(peak_risk=("pred_score", "max"), peak_density=("density", "max"),
                                   high_hours=("level", lambda s: int((s == "High").sum()))).reset_index()
           .sort_values("peak_risk", ascending=False).head(8))
    near = pred.pivot(index="area", columns="horizon", values="pred_score").reset_index()
    return f"""<html><head><meta charset='utf-8'><title>Traffic Report</title><style>{css}</style></head><body>
<h1>Urban Traffic Management – Congestion Report</h1>
<p>Generated {datetime.now():%d %b %Y %H:%M} · Reference time {meta['ref']} · Weather assumption {meta['weather']}</p>
{ksp}
<h2>Smart alerts</h2><ul>{al}</ul>
<h2>Near-term risk forecast (0–100)</h2>{t(near.round(1))}
<h2>Next 24 hours – expected congestion areas</h2>{t(top.round(1))}
<p><b>Expected city-wide peak hours:</b> {peaks}</p>
<h2>Congestion classifiers (test set)</h2>{t(clf_metrics)}
<h2>Forecasting models (time-based test set)</h2>{t(fc_metrics)}
</body></html>"""
