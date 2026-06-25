from pathlib import Path
from datetime import datetime, UTC
import json
import numpy as np
import pandas as pd

base_dir = Path(__file__).resolve().parent
data_path = base_dir / "music_streaming_habits_2026.csv"
output_path = base_dir / "music_dashboard.html"

df = pd.read_csv(data_path)
str_cols = df.select_dtypes(include=["object", "string"]).columns
df[str_cols] = df[str_cols].apply(lambda s: s.astype("string").str.strip())
df = df.drop_duplicates().drop_duplicates(subset=["listener_id"]).reset_index(drop=True)
df["behavior_cluster"] = df["uses_offline_mode"].map({True: "Offline", False: "Online"}) + " + " + df["podcasts_too"].map({True: "Podcasts", False: "No Podcasts"})
df["age_group"] = pd.cut(df["age"], bins=[12, 17, 24, 34, 44, 100], labels=["13-17", "18-24", "25-34", "35-44", "45+"], include_lowest=True).astype("string")
score = 0.45 * ((df["daily_listening_minutes"] - df["daily_listening_minutes"].mean()) / df["daily_listening_minutes"].std(ddof=0))
score += 0.30 * ((df["songs_per_day"] - df["songs_per_day"].mean()) / df["songs_per_day"].std(ddof=0))
score += 0.20 * ((df["playlists_count"] - df["playlists_count"].mean()) / df["playlists_count"].std(ddof=0))
score -= 0.25 * ((df["skip_rate_pct"] - df["skip_rate_pct"].mean()) / df["skip_rate_pct"].std(ddof=0))
df["persona_cluster"] = pd.qcut(score.rank(method="first"), 4, labels=["C0 low", "C1 casual", "C2 regular", "C3 power"]).astype("string")
m90 = df["daily_listening_minutes"].quantile(0.9)
s90 = df["songs_per_day"].quantile(0.9)
df["power_user"] = (df["daily_listening_minutes"] >= m90) & (df["songs_per_day"] >= s90)

rng = np.random.default_rng(42)
idx = np.arange(len(df))
rng.shuffle(idx)
split = int(len(df) * 0.8)
tr, te = idx[:split], idx[split:]
features = ["age", "country", "platform", "subscription", "top_genre", "top_artist", "songs_per_day", "playlists_count", "discover_weekly_user", "top_mood", "uses_offline_mode", "podcasts_too"]
Xdf = pd.get_dummies(df[features], drop_first=True, dtype=float)
X = np.column_stack([np.ones(len(Xdf)), Xdf.to_numpy(dtype=float)])


def fit_metrics(target):
    y = np.asarray(df[target], dtype=float)
    ytr, yte = y[tr], y[te]
    beta = np.linalg.lstsq(X[tr], ytr, rcond=None)[0]
    pred = X[te] @ beta
    sst = float(np.sum((yte - yte.mean()) ** 2))
    rmse = float(np.sqrt(np.mean((yte - pred) ** 2)))
    r2 = float(1 - (np.sum((yte - pred) ** 2) / sst if sst > 0 else 0))
    base = np.full_like(yte, ytr.mean())
    base_rmse = float(np.sqrt(np.mean((yte - base) ** 2)))
    base_r2 = float(1 - (np.sum((yte - base) ** 2) / sst if sst > 0 else 0))
    return {"rmse": rmse, "r2": r2, "base_rmse": base_rmse, "base_r2": base_r2}


model_metrics = {
    "minutes": fit_metrics("daily_listening_minutes"),
    "skip": fit_metrics("skip_rate_pct")
}

records = df[[
    "listener_id", "age", "country", "platform", "subscription", "top_genre", "top_artist",
    "daily_listening_minutes", "songs_per_day", "playlists_count", "skip_rate_pct",
    "discover_weekly_user", "top_mood", "uses_offline_mode", "podcasts_too",
    "behavior_cluster", "age_group", "persona_cluster", "power_user"
]].to_dict(orient="records")

countries = sorted(df["country"].dropna().astype(str).unique().tolist())
platforms = sorted(df["platform"].dropna().astype(str).unique().tolist())
subscriptions = ["Free", "Premium", "Family", "Student"]

template = """<!doctype html>
<html>
<head>
<meta charset=\"utf-8\" />
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
<title>Interactive Music Streaming Dashboard</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;background:#f5f7fb;margin:0;padding:22px;color:#1f2937}
h1{margin:0 0 6px 0;font-size:28px}
.sub{margin:0 0 16px 0;color:#5b6472}
.topbar{display:flex;flex-wrap:wrap;gap:10px;align-items:end;margin-bottom:16px}
.filter{background:#fff;border:1px solid #d8e0ea;border-radius:10px;padding:10px 12px;min-width:180px}
.filter label{display:block;font-size:12px;color:#64748b;margin-bottom:6px}
.filter select{width:100%;border:1px solid #d8e0ea;border-radius:8px;padding:8px;background:#fff}
.btn{height:40px;padding:0 16px;border:1px solid #d8e0ea;background:#fff;border-radius:10px;cursor:pointer}
.badge{height:40px;display:flex;align-items:center;padding:0 14px;border-radius:10px;background:#eef2ff;color:#3730a3;border:1px solid #c7d2fe;font-weight:600}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin-bottom:16px}
.kpi{background:#fff;border:1px solid #d8e0ea;border-radius:10px;padding:12px}
.k1{font-size:12px;color:#6b7280;text-transform:uppercase;letter-spacing:.3px}
.k2{font-size:24px;font-weight:700;margin-top:6px}
.panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:14px}
.panel{background:#fff;border:1px solid #d8e0ea;border-radius:10px;padding:12px}
.panel h3{margin:0 0 10px 0;font-size:16px}
.rows{display:grid;gap:8px}
.row{display:grid;grid-template-columns:130px 1fr 94px;gap:10px;align-items:center}
.lbl{font-size:12px;color:#334155;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.track{height:16px;background:#edf2f7;border-radius:6px;position:relative;overflow:hidden}
.bar{height:100%;border-radius:6px}
.bar.neg{background:#e45756}
.val{text-align:right;font-weight:600;font-size:12px;color:#334155}
.subval{grid-column:2 / 4;font-size:11px;color:#64748b;margin-top:-4px}
.center-note{font-size:11px;color:#64748b;margin-top:6px}
.model-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.model-cell{border:1px solid #e2e8f0;border-radius:8px;padding:8px}
.model-title{font-size:12px;color:#64748b;margin-bottom:4px}
.model-val{font-size:20px;font-weight:700;color:#111827}
.model-sub{font-size:11px;color:#64748b}
.empty{padding:24px;border:1px dashed #cbd5e1;border-radius:10px;color:#64748b;text-align:center}
</style>
</head>
<body>
<h1>Interactive Music Streaming Dashboard</h1>
<p class=\"sub\">Generated __GENERATED_AT__ from cleaned data</p>
<div class=\"topbar\">
  <div class=\"filter\"><label>Country</label><select id=\"countryFilter\"></select></div>
  <div class=\"filter\"><label>Platform</label><select id=\"platformFilter\"></select></div>
  <div class=\"filter\"><label>Subscription</label><select id=\"subscriptionFilter\"></select></div>
  <button class=\"btn\" id=\"resetBtn\">Reset filters</button>
  <div class=\"badge\" id=\"activeSample\"></div>
</div>
<div class=\"kpis\" id=\"kpis\"></div>
<div class=\"panels\">
  <div class=\"panel\"><h3>1) Subscription vs Engagement and Skip</h3><div id=\"chart1\"></div></div>
  <div class=\"panel\"><h3>2) Platform Avg Daily Listening Minutes</h3><div id=\"chart2\"></div></div>
  <div class=\"panel\"><h3>3) Discover Weekly Effect by Genre (minutes)</h3><div id=\"chart3\"></div></div>
  <div class=\"panel\"><h3>4) Offline + Podcasts Segments</h3><div id=\"chart4\"></div></div>
  <div class=\"panel\"><h3>5) Country-Level Avg Minutes</h3><div id=\"chart5\"></div></div>
  <div class=\"panel\"><h3>6) Age Cohorts: Minutes and Skip</h3><div id=\"chart6\"></div></div>
  <div class=\"panel\"><h3>7) Mood-Driven Avg Minutes</h3><div id=\"chart7\"></div></div>
  <div class=\"panel\"><h3>8) Power Users vs Others</h3><div id=\"chart8\"></div></div>
  <div class=\"panel\"><h3>9) Predictive Model Performance (Global)</h3><div id=\"chart9\"></div></div>
  <div class=\"panel\"><h3>10) Persona Clusters: Minutes and Skip</h3><div id=\"chart10\"></div></div>
</div>
<script>
const rawData = __RAW_DATA__;
const modelMetrics = __MODEL_METRICS__;
const countries = __COUNTRIES__;
const platforms = __PLATFORMS__;
const subscriptions = __SUBSCRIPTIONS__;
const ageOrder = ["13-17", "18-24", "25-34", "35-44", "45+"];
const subscriptionOrder = ["Free", "Premium", "Family", "Student"];
const personaOrder = ["C0 low", "C1 casual", "C2 regular", "C3 power"];

const countryFilter = document.getElementById("countryFilter");
const platformFilter = document.getElementById("platformFilter");
const subscriptionFilter = document.getElementById("subscriptionFilter");
const resetBtn = document.getElementById("resetBtn");

function withAll(list){ return ["All", ...list]; }
function fillSelect(el, options){ el.innerHTML = options.map(o => `<option value=\"${o}\">${o}</option>`).join(""); }
fillSelect(countryFilter, withAll(countries));
fillSelect(platformFilter, withAll(platforms));
fillSelect(subscriptionFilter, withAll(subscriptions));

function fmtNum(v, d=1){ return Number(v).toLocaleString(undefined, {minimumFractionDigits:d, maximumFractionDigits:d}); }
function fmtPct(v, d=1){ return `${fmtNum(v, d)}%`; }
function avg(list, key){ if(!list.length) return 0; return list.reduce((s,r)=>s + Number(r[key]),0) / list.length; }

function filteredData(){
  const c = countryFilter.value;
  const p = platformFilter.value;
  const s = subscriptionFilter.value;
  return rawData.filter(r => (c === "All" || r.country === c) && (p === "All" || r.platform === p) && (s === "All" || r.subscription === s));
}

function groupMean(data, key, value){
  const map = new Map();
  data.forEach(r => {
    const k = r[key];
    if(k === null || k === undefined || k === "") return;
    const cur = map.get(k) || {sum:0,count:0};
    cur.sum += Number(r[value]);
    cur.count += 1;
    map.set(k, cur);
  });
  return Array.from(map.entries()).map(([label,v]) => ({label, value: v.count ? v.sum / v.count : 0, count: v.count}));
}

function groupDual(data, key, val1, val2){
  const map = new Map();
  data.forEach(r => {
    const k = r[key];
    if(k === null || k === undefined || k === "") return;
    const cur = map.get(k) || {s1:0,s2:0,count:0};
    cur.s1 += Number(r[val1]);
    cur.s2 += Number(r[val2]);
    cur.count += 1;
    map.set(k, cur);
  });
  return Array.from(map.entries()).map(([label,v]) => ({label, value: v.count ? v.s1 / v.count : 0, secondary: v.count ? v.s2 / v.count : 0, count: v.count}));
}

function ordered(rows, order){
  const by = new Map(rows.map(r => [r.label, r]));
  return order.map(label => by.get(label) || {label, value:0, secondary:0, count:0});
}

function renderRows(targetId, rows, options={}){
  const target = document.getElementById(targetId);
  if(!rows.length){
    target.innerHTML = `<div class=\"empty\">No data for current filters.</div>`;
    return;
  }
  const decimals = options.decimals ?? 1;
  const maxAbs = Math.max(...rows.map(r => Math.abs(r.value)), 1);
  const color = options.color || "#4c78a8";
  const showSecondary = options.showSecondary || false;
  const secondaryLabel = options.secondaryLabel || "";
  const secondaryFormatter = options.secondaryFormatter || (v => fmtNum(v, decimals));
  const valueFormatter = options.valueFormatter || (v => fmtNum(v, decimals));
  const html = rows.map(r => {
    const w = Math.max(0, Math.min(100, (Math.abs(r.value) / maxAbs) * 100));
    const barClass = r.value < 0 ? "bar neg" : "bar";
    const barColor = r.value < 0 ? "" : `background:${color};`;
    return `
      <div class=\"rows\">
        <div class=\"row\">
          <div class=\"lbl\">${r.label}</div>
          <div class=\"track\"><div class=\"${barClass}\" style=\"width:${w}%;${barColor}\"></div></div>
          <div class=\"val\">${valueFormatter(r.value)}</div>
          ${showSecondary ? `<div class=\"subval\">${secondaryLabel}: ${secondaryFormatter(r.secondary)}</div>` : ""}
        </div>
      </div>
    `;
  }).join("");
  target.innerHTML = html;
}

function renderKpis(data){
  const kpis = [
    {k:"Listeners", v:data.length.toLocaleString()},
    {k:"Avg Minutes/Day", v:fmtNum(avg(data,"daily_listening_minutes"),1)},
    {k:"Avg Skip Rate", v:fmtPct(avg(data,"skip_rate_pct"),2)},
    {k:"Discover Weekly Users", v:fmtPct(avg(data,"discover_weekly_user") * 100,1)},
    {k:"Power Users", v:fmtPct(avg(data,"power_user") * 100,1)},
    {k:"Podcasts + Music", v:fmtPct(avg(data,"podcasts_too") * 100,1)}
  ];
  document.getElementById("kpis").innerHTML = kpis.map(x => `<div class=\"kpi\"><div class=\"k1\">${x.k}</div><div class=\"k2\">${x.v}</div></div>`).join("");
}

function renderDiscoverEffect(data){
  const map = new Map();
  data.forEach(r => {
    const g = r.top_genre;
    if(!map.has(g)) map.set(g, {t:0,tc:0,f:0,fc:0});
    const cur = map.get(g);
    if(r.discover_weekly_user){ cur.t += Number(r.daily_listening_minutes); cur.tc += 1; }
    else { cur.f += Number(r.daily_listening_minutes); cur.fc += 1; }
  });
  let rows = Array.from(map.entries()).map(([label,v]) => {
    const m1 = v.tc ? v.t / v.tc : 0;
    const m0 = v.fc ? v.f / v.fc : 0;
    return {label, value: m1 - m0};
  });
  rows.sort((a,b) => b.value - a.value);
  renderRows("chart3", rows, {decimals:1, valueFormatter:v => (v >= 0 ? "+" : "") + fmtNum(v,1), color:"#54a24b"});
  document.getElementById("chart3").insertAdjacentHTML("beforeend", `<div class=\"center-note\">Positive means Discover Weekly users listen more minutes than non-users in that genre.</div>`);
}

function renderModelPanel(){
  const m = modelMetrics.minutes;
  const s = modelMetrics.skip;
  document.getElementById("chart9").innerHTML = `
    <div class=\"model-grid\">
      <div class=\"model-cell\"><div class=\"model-title\">Minutes Model R²</div><div class=\"model-val\">${fmtNum(m.r2,3)}</div><div class=\"model-sub\">Baseline R²: ${fmtNum(m.base_r2,3)}</div></div>
      <div class=\"model-cell\"><div class=\"model-title\">Minutes Model RMSE</div><div class=\"model-val\">${fmtNum(m.rmse,2)}</div><div class=\"model-sub\">Baseline RMSE: ${fmtNum(m.base_rmse,2)}</div></div>
      <div class=\"model-cell\"><div class=\"model-title\">Skip Model R²</div><div class=\"model-val\">${fmtNum(s.r2,3)}</div><div class=\"model-sub\">Baseline R²: ${fmtNum(s.base_r2,3)}</div></div>
      <div class=\"model-cell\"><div class=\"model-title\">Skip Model RMSE</div><div class=\"model-val\">${fmtNum(s.rmse,2)}</div><div class=\"model-sub\">Baseline RMSE: ${fmtNum(s.base_rmse,2)}</div></div>
    </div>
  `;
}

function updateDashboard(){
  const data = filteredData();
  document.getElementById("activeSample").textContent = `${data.length.toLocaleString()} listeners in current view`;
  if(!data.length){
    document.getElementById("kpis").innerHTML = "";
    for(let i=1;i<=10;i++) document.getElementById(`chart${i}`).innerHTML = `<div class=\"empty\">No data for current filters.</div>`;
    return;
  }
  renderKpis(data);
  renderRows("chart1", ordered(groupDual(data, "subscription", "daily_listening_minutes", "skip_rate_pct"), subscriptionOrder), {decimals:1, showSecondary:true, secondaryLabel:"Skip", secondaryFormatter:v => fmtPct(v,2), color:"#4c78a8"});
  renderRows("chart2", groupMean(data, "platform", "daily_listening_minutes").sort((a,b)=>b.value-a.value), {decimals:1, color:"#72b7b2"});
  renderDiscoverEffect(data);
  renderRows("chart4", groupMean(data, "behavior_cluster", "daily_listening_minutes").sort((a,b)=>b.value-a.value), {decimals:1, color:"#b279a2"});
  renderRows("chart5", groupMean(data, "country", "daily_listening_minutes").sort((a,b)=>b.value-a.value), {decimals:1, color:"#ff9da6"});
  renderRows("chart6", ordered(groupDual(data, "age_group", "daily_listening_minutes", "skip_rate_pct"), ageOrder), {decimals:1, showSecondary:true, secondaryLabel:"Skip", secondaryFormatter:v => fmtPct(v,2), color:"#9c755f"});
  renderRows("chart7", groupMean(data, "top_mood", "daily_listening_minutes").sort((a,b)=>b.value-a.value), {decimals:1, color:"#7a8999"});
  const powerRows = ordered(groupDual(data, "power_user", "daily_listening_minutes", "skip_rate_pct").map(r => ({...r, label: r.label ? "Power" : "Non-power"})), ["Non-power", "Power"]);
  renderRows("chart8", powerRows, {decimals:1, showSecondary:true, secondaryLabel:"Skip", secondaryFormatter:v => fmtPct(v,2), color:"#1f77b4"});
  renderModelPanel();
  renderRows("chart10", ordered(groupDual(data, "persona_cluster", "daily_listening_minutes", "skip_rate_pct"), personaOrder), {decimals:1, showSecondary:true, secondaryLabel:"Skip", secondaryFormatter:v => fmtPct(v,2), color:"#59a14f"});
}

[countryFilter, platformFilter, subscriptionFilter].forEach(el => el.addEventListener("change", updateDashboard));
resetBtn.addEventListener("click", () => {
  countryFilter.value = "All";
  platformFilter.value = "All";
  subscriptionFilter.value = "All";
  updateDashboard();
});

updateDashboard();
</script>
</body>
</html>
"""

html = template
html = html.replace("__RAW_DATA__", json.dumps(records, ensure_ascii=False))
html = html.replace("__MODEL_METRICS__", json.dumps(model_metrics, ensure_ascii=False))
html = html.replace("__COUNTRIES__", json.dumps(countries, ensure_ascii=False))
html = html.replace("__PLATFORMS__", json.dumps(platforms, ensure_ascii=False))
html = html.replace("__SUBSCRIPTIONS__", json.dumps(subscriptions, ensure_ascii=False))
html = html.replace("__GENERATED_AT__", datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"))

output_path.write_text(html, encoding="utf-8")
print(f"Dashboard created: {output_path}")