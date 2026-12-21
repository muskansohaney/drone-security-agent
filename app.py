"""Streamlit dashboard for the Drone Security Analyst Agent.

    streamlit run app.py
"""
from __future__ import annotations

import copy
import json
import math
import os
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agent.agent import SecurityAgent
from agent.config import RULES, ZONES, SEVERITY_ORDER
from agent.qa import QAAgent, llm_summary
from agent.rules import zone_label
from agent.simulator import scripted_day, parse_custom_feed, random_frames, sec_to_clock

st.set_page_config(page_title="Drone Security Analyst Agent", page_icon="🛰️", layout="wide")

SEV_COLOR = {"CRITICAL": "#ff4d4f", "HIGH": "#ff9f1a", "MEDIUM": "#f5d142", "LOW": "#6cc3ff"}
CLASS_COLOR = {"person": "#ff7b72", "truck": "#58a6ff", "car": "#7ee787", "van": "#d2a8ff",
               "motorcycle": "#ffa657", "package": "#e3b341", "animal": "#a5d6ff", "hazard": "#ff4d4f"}

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.kpi {background: #11161f; border: 1px solid #222b38; border-radius: 12px; padding: 14px 16px;}
.kpi .v {font-size: 1.7rem; font-weight: 700; line-height: 1.1;}
.kpi .l {color: #8b98a9; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em;}
.summary {background: linear-gradient(90deg,#0f2338,#111a26); border: 1px solid #1f3b5c; border-radius: 12px;
          padding: 14px 18px; font-size: 1.02rem; margin: 6px 0 14px;}
.summary b {color:#79c0ff}
.alert {border-left: 4px solid; background: #11161f; border-radius: 8px; padding: 9px 12px; margin-bottom: 8px;}
.alert .m {font-weight: 600;}
.alert .r {color: #8b98a9; font-size: .86rem; margin-top: 2px;}
.tag {display:inline-block; font-size:.7rem; font-weight:700; padding:1px 7px; border-radius: 10px; margin-right:6px; color:#0d1117}
.frame {background:#0d1117; border:1px solid #222b38; border-radius:10px; padding:12px 14px; font-family: ui-monospace, monospace; font-size:.9rem}
.small {color:#8b98a9; font-size:.82rem}
</style>
""", unsafe_allow_html=True)


# ---------------- LLM client (optional) ----------------
def get_llm():
    key = None
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        pass
    key = key or os.environ.get("GROQ_API_KEY")
    if not key:
        return None
    try:
        from groq import Groq
        return Groq(api_key=key)
    except Exception:
        return None


LLM = get_llm()

# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown("### 🛰️ Feed")
    source = st.radio("Data source", ["Scripted day (demo)", "Paste your own frames", "Stress test (synthetic)"],
                      label_visibility="collapsed")
    custom_text, n_synth = "", 0
    if source == "Paste your own frames":
        custom_text = st.text_area(
            "Frames (assignment format)", height=220,
            value="Frame 1: blue truck at gate\nTime 00:01, location: gate\n"
                  "Frame 2: person in red jacket standing near garage\nTime 00:02, location: garage\n"
                  "Frame 3: person in red jacket still standing near garage\nTime 00:04, location: garage\n"
                  "Frame 4: person in red jacket trying the garage door\nTime 00:05, location: garage\n"
                  "Frame 5: blue truck leaving through main gate\nTime 00:07, location: gate")
        st.caption("Also accepts one line per frame: `00:01 | gate | blue truck at gate`")
    elif source == "Stress test (synthetic)":
        n_synth = st.select_slider("Frames", [1000, 5000, 10000, 25000, 50000], value=10000)

    st.markdown("### ⚙️ Rules")
    rules = copy.deepcopy(RULES)
    rules["loitering_min_seconds"] = st.slider("Loitering after (min)", 1, 10, RULES["loitering_min_seconds"] // 60) * 60
    c1, c2 = st.columns(2)
    rules["after_hours"]["start"] = c1.text_input("After hours from", RULES["after_hours"]["start"])
    rules["after_hours"]["end"] = c2.text_input("until", RULES["after_hours"]["end"])
    rules["repeat_vehicle_entries"] = st.slider("Repeat-vehicle alert at entries", 2, 5, RULES["repeat_vehicle_entries"])
    rules["battery_low_pct"] = st.slider("Low battery (%)", 10, 40, RULES["battery_low_pct"])
    rules["wind_max_mps"] = st.slider("Max wind (m/s)", 6, 20, RULES["wind_max_mps"])

    st.markdown("### 🤖 Language model")
    use_llm = st.toggle("Use LLM for answers & summary", value=LLM is not None, disabled=LLM is None)
    st.caption("Groq · Llama 3.3 70B with tool calling" if LLM else
               "No API key set, so the agent answers with its offline tool router. Add GROQ_API_KEY in secrets to enable.")


# ---------------- run agent ----------------
@st.cache_resource(show_spinner="Agent processing the feed…")
def run_agent(source: str, custom_text: str, n_synth: int, rules_json: str):
    rules = json.loads(rules_json)
    if source.startswith("Scripted"):
        frames = scripted_day()
    elif source.startswith("Paste"):
        frames = parse_custom_feed(custom_text)
    else:
        frames = random_frames(n_synth)
    agent = SecurityAgent(rules=rules)
    t0 = time.perf_counter()
    results = agent.run(frames)
    return agent, results, time.perf_counter() - t0


agent, results, run_secs = run_agent(source, custom_text, n_synth, json.dumps(rules, sort_keys=True))
qa = QAAgent(agent, llm_client=LLM if use_llm else None)

if not agent.frames:
    st.warning("No frames parsed. Check the format in the sidebar.")
    st.stop()


@st.cache_data(show_spinner=False)
def ai_summary(key: str, _use_llm: bool) -> tuple[str, str]:
    if _use_llm and LLM is not None:
        try:
            return llm_summary(agent, LLM), "LLM"
        except Exception:
            pass
    return agent.summary(), "memory"


summary, summary_src = ai_summary(f"{source}{custom_text}{n_synth}{json.dumps(rules, sort_keys=True)}", use_llm)

# ---------------- header ----------------
st.markdown("## Drone Security Analyst Agent")
st.markdown(f'<div class="summary">🎥 <b>Video summary</b> <span class="small">({summary_src})</span><br>{summary}</div>',
            unsafe_allow_html=True)

counts = {s: sum(1 for a in agent.alerts if a.severity == s) for s in SEVERITY_ORDER}
k = st.columns(6)
tiles = [("Frames", f"{len(agent.frames):,}", "#e6edf3"), ("Objects tracked", len(agent.memory.entities), "#e6edf3"),
         ("Critical", counts["CRITICAL"], SEV_COLOR["CRITICAL"]), ("High", counts["HIGH"], SEV_COLOR["HIGH"]),
         ("Medium", counts["MEDIUM"], SEV_COLOR["MEDIUM"]),
         ("Throughput", f"{len(agent.frames) / max(run_secs, 1e-9):,.0f} fps", "#79c0ff")]
for col, (l, v, c) in zip(k, tiles):
    col.markdown(f'<div class="kpi"><div class="l">{l}</div><div class="v" style="color:{c}">{v}</div></div>',
                 unsafe_allow_html=True)
st.write("")


# ---------------- helpers ----------------
def alert_card(a) -> str:
    c = SEV_COLOR[a.severity]
    return (f'<div class="alert" style="border-color:{c}"><span class="tag" style="background:{c}">{a.severity}</span>'
            f'<span class="small">{a.clock} · {a.category} · {a.rule.replace("_", " ")}</span>'
            f'<div class="m">{a.message}</div><div class="r">→ {a.recommendation}</div></div>')


def property_map(upto: int | None = None) -> go.Figure:
    frames = agent.frames if upto is None else agent.frames[:upto + 1]
    fig = go.Figure()
    r = rules["geofence_radius_m"]
    th = [i * 2 * math.pi / 120 for i in range(121)]
    fig.add_trace(go.Scatter(x=[r * math.cos(t) for t in th], y=[r * math.sin(t) for t in th], mode="lines",
                             line=dict(color="#30363d", dash="dot"), name="Geofence", hoverinfo="skip"))
    fig.add_shape(type="rect", x0=-60, y0=-10, x1=80, y1=125, line=dict(color="#3d4b5c"), fillcolor="rgba(46,160,67,0.04)")
    zx = [z["x"] for z in ZONES.values()]
    zy = [z["y"] for z in ZONES.values()]
    fig.add_trace(go.Scatter(x=zx, y=zy, mode="markers+text", text=[z["label"] for z in ZONES.values()],
                             textposition=["bottom center" if k in ("dock", "house", "garage") else "top center" for k in ZONES], marker=dict(size=14, symbol="square", color="#21262d",
                                                                     line=dict(color="#58a6ff", width=1)),
                             textfont=dict(color="#c9d1d9", size=11), name="Zones", hoverinfo="text"))
    xs = [f.telemetry.x for f in frames[-60:]]
    ys = [f.telemetry.y for f in frames[-60:]]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#79c0ff", width=1.5), name="Drone path",
                             opacity=.6, hoverinfo="skip"))
    if frames:
        cur = frames[-1]
        fig.add_trace(go.Scatter(x=[cur.telemetry.x], y=[cur.telemetry.y], mode="markers", name="Drone",
                                 marker=dict(size=16, color="#79c0ff", symbol="diamond", line=dict(color="white", width=1)),
                                 hovertext=f"{cur.clock} alt {cur.telemetry.altitude} m, battery {cur.telemetry.battery}%"))
    t_max = frames[-1].t if frames else 0
    shown = [a for a in agent.alerts if a.t <= t_max and a.zone in ZONES][-12:]
    if shown:
        fig.add_trace(go.Scatter(
            x=[ZONES[a.zone]["x"] + (i % 3 - 1) * 4 for i, a in enumerate(shown)],
            y=[ZONES[a.zone]["y"] - 7 - (i % 2) * 4 for i, a in enumerate(shown)], mode="markers",
            marker=dict(size=11, color=[SEV_COLOR[a.severity] for a in shown], symbol="triangle-up"),
            hovertext=[f"{a.clock} {a.message}" for a in shown], hoverinfo="text", name="Alerts"))
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=True,
                      legend=dict(orientation="h", y=-0.05, font=dict(color="#8b98a9")),
                      xaxis=dict(visible=False, range=[-80, 185], scaleanchor="y"), yaxis=dict(visible=False, range=[-15, 128]))
    return fig


# ---------------- tabs ----------------
tab_live, tab_alerts, tab_log, tab_index, tab_entities, tab_ask, tab_how = st.tabs(
    ["▶ Live replay", "🚨 Alerts", "📜 Event log", "🗂 Frame index", "🧠 Memory", "💬 Ask the agent", "🛠 How it works"])

with tab_live:
    n = len(agent.frames)
    c1, c2 = st.columns([3, 1])
    pos = c1.slider("Replay position (frame)", 0, n - 1, min(n - 1, 4) if n > 5 else n - 1, key="pos")
    play = c2.button("▶ Play from here", width="stretch")
    left, right = st.columns([1.35, 1])
    map_ph, frame_ph = left.empty(), left.empty()
    right.markdown("**Alerts as they arrive**")
    feed_ph = right.empty()

    def render(i: int):
        f = agent.frames[i]
        res = results[i]
        dets = ", ".join(f"{d.entity_label} [{d.entity_id}]" + (f" · {d.action}" if d.action else "") for d in res.detections) or "—"
        map_ph.plotly_chart(property_map(i), width="stretch", key=f"map{i}{time.time()}")
        frame_ph.markdown(
            f'<div class="frame"><b>Frame {f.frame_id}</b> · {f.clock} · over {zone_label(f.telemetry.zone)}<br>'
            f'📷 {f.description}<br>📡 alt {f.telemetry.altitude} m · battery {f.telemetry.battery}% · wind {f.telemetry.wind_mps} m/s · '
            f'pos ({f.telemetry.x}, {f.telemetry.y})<br>🔎 {dets}<br>⏱ {res.latency_ms:.2f} ms</div>', unsafe_allow_html=True)
        so_far = [a for a in agent.alerts if a.t <= f.t][::-1][:8]
        feed_ph.markdown("".join(alert_card(a) for a in so_far) or '<span class="small">No alerts yet.</span>',
                         unsafe_allow_html=True)

    if play:
        for i in range(pos, n):
            render(i)
            time.sleep(0.45 if n < 200 else 0.02)
    else:
        render(pos)

with tab_alerts:
    c1, c2, c3 = st.columns(3)
    sev = c1.multiselect("Severity", list(SEVERITY_ORDER)[::-1], default=list(SEVERITY_ORDER)[::-1])
    cat = c2.multiselect("Category", ["security", "safety"], default=["security", "safety"])
    rule_opts = sorted({a.rule for a in agent.alerts})
    rl = c3.multiselect("Rule", rule_opts, default=rule_opts)
    shown = [a for a in agent.alerts if a.severity in sev and a.category in cat and a.rule in rl]
    st.caption(f"{len(shown)} of {len(agent.alerts)} alerts")
    st.markdown("".join(alert_card(a) for a in shown[:300]), unsafe_allow_html=True)

with tab_log:
    kinds = st.multiselect("Show", ["object", "scene", "system"], default=["object", "scene"])
    df = pd.DataFrame([e.to_dict() for e in agent.events if e.kind in kinds])
    if not df.empty:
        st.dataframe(df[["clock", "message", "entity_id", "kind", "frame_id"]].rename(columns={"clock": "time"}),
                     hide_index=True, width="stretch", height=520)

with tab_index:
    st.markdown("Every frame is stored in SQLite with its telemetry and detections. "
                "Query it by **object**, **time**, **zone** or **free text**.")
    c1, c2, c3, c4 = st.columns(4)
    obj = c1.text_input("Object", "truck", help="truck, person, car, van, motorcycle, package, dog, vehicle, F150, Honda…")
    zone_opt = c2.selectbox("Zone", ["any"] + [z["label"] for z in ZONES.values()])
    t_start = c3.text_input("From (HH:MM)", "")
    t_end = c4.text_input("To (HH:MM)", "")
    text_q = st.text_input("Full-text search over captions (optional)", "", placeholder="e.g. hoodie, smoke, lock")
    zone_id = next((k for k, v in ZONES.items() if v["label"] == zone_opt), None)
    try:
        if text_q.strip():
            rows = agent.index.search_text(text_q)
            st.caption(f"{len(rows)} frames · FTS5 full-text index")
            st.dataframe(pd.DataFrame(rows)[["clock", "zone", "description", "battery"]] if rows else pd.DataFrame(),
                         hide_index=True, width="stretch")
        else:
            rows = agent.index.events_for(obj or None, t_start or None, t_end or None, zone_id)
            st.caption(f"{len(rows)} detections")
            if rows:
                d = pd.DataFrame(rows)
                d["zone"] = d["zone"].map(zone_label)
                st.dataframe(d[["clock", "label", "action", "zone", "entity_id", "frame_id", "description"]]
                             .rename(columns={"clock": "time", "label": "object", "description": "caption"}),
                             hide_index=True, width="stretch", height=380)
    except Exception as exc:
        st.error(f"Query error: {exc}")
    with st.expander("Query plan (proves the index is used)"):
        st.code("\n".join(agent.index.explain("SELECT * FROM detections WHERE cls=? AND t BETWEEN ? AND ?", ("truck", 0, 86400))))
        st.code("\n".join(agent.index.explain("SELECT * FROM frames WHERE t BETWEEN ? AND ?", (0, 600))))

with tab_entities:
    ents = list(agent.memory.entities.values())
    st.markdown(f"The agent resolved **{sum(len(e.sightings) for e in ents):,} detections** into "
                f"**{len(ents)} entities**, keeping each one's history across the whole feed.")
    if len(ents) <= 60:
        fig = go.Figure()
        for e in ents:
            fig.add_trace(go.Scatter(x=[s[0] / 3600 for s in e.sightings], y=[f"{e.entity_id} · {e.label()}"] * len(e.sightings),
                                     mode="markers+lines", marker=dict(size=9, color=CLASS_COLOR.get(e.cls, "#ccc")),
                                     line=dict(color=CLASS_COLOR.get(e.cls, "#ccc"), width=1), name=e.entity_id,
                                     hovertext=[f"{sec_to_clock(s[0])} {zone_label(s[2])} {s[3] or ''}" for s in e.sightings],
                                     hoverinfo="text", showlegend=False))
        for a in agent.alerts:
            if a.severity == "CRITICAL":
                fig.add_vline(x=a.t / 3600, line=dict(color=SEV_COLOR["CRITICAL"], width=1, dash="dot"))
        fig.update_layout(height=max(320, 28 * len(ents)), margin=dict(l=0, r=0, t=10, b=0),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          xaxis=dict(title="hour of day", range=[0, 24], dtick=2, gridcolor="#21262d", color="#8b98a9"),
                          yaxis=dict(autorange="reversed", color="#c9d1d9"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Dotted red lines: critical alerts.")
    st.dataframe(pd.DataFrame([e.summary() for e in ents]).assign(
        first_seen=lambda d: d.first_seen.map(sec_to_clock), last_seen=lambda d: d.last_seen.map(sec_to_clock)),
        hide_index=True, width="stretch")

with tab_ask:
    st.markdown("Ask follow-up questions about the footage. The agent calls tools on its memory and index, and shows which.")
    examples = ["What objects were in the video?", "Show all truck events", "How many times did the blue F150 enter?",
                "Who was at the main gate at midnight?", "Any critical alerts?", "What happened between 02:25 and 02:40?"]
    cols = st.columns(3)
    clicked = None
    for i, ex in enumerate(examples):
        if cols[i % 3].button(ex, width="stretch", key=f"ex{i}"):
            clicked = ex
    st.session_state.setdefault("chat", [])
    q = st.chat_input("Ask about the footage…") or clicked
    if q:
        r = qa.ask(q)
        st.session_state.chat.append((q, r))
    for q_, r_ in st.session_state.chat[::-1]:
        with st.chat_message("user"):
            st.write(q_)
        with st.chat_message("assistant"):
            st.write(r_["answer"])
            calls = " → ".join(f"`{c['tool']}({', '.join(f'{k}={v}' for k, v in c['args'].items() if v)})` · {c['results']} rows"
                               for c in r_["tool_calls"])
            st.caption(f"{r_['mode']} · {calls}" + (f" · {r_['note']}" if r_.get("note") else ""))
            if r_["rows"]:
                with st.expander(f"Evidence ({len(r_['rows'])} rows)"):
                    st.dataframe(pd.DataFrame(r_["rows"]), hide_index=True, width="stretch")

with tab_how:
    st.markdown("#### Pipeline")
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent";
 node [shape=box style="rounded,filled" fillcolor="#161b22" color="#30363d" fontcolor="#e6edf3" fontname="Helvetica" fontsize=11];
 edge [color="#58a6ff" fontcolor="#8b98a9" fontsize=9];
 feed [label="Drone feed\\nvideo frames + telemetry"];
 per [label="Perception\\ncaption → objects,\\nattributes, actions, zone"];
 mem [label="Entity memory\\nresolve to V1/P1…\\nvisits, dwell, links"];
 rules [label="Rule engine\\nsecurity + safety\\nthresholds in config"];
 am [label="Alert manager\\ncooldown, dedupe,\\nseverity, advice"];
 idx [label="Frame index (SQLite)\\nB-tree time/object\\nFTS5 captions"];
 qa [label="Q&A agent\\nLLM tool calling\\n(offline router fallback)"];
 ui [label="Dashboard"];
 feed -> per -> mem -> rules -> am -> ui;
 per -> idx; mem -> idx; am -> idx;
 idx -> qa; mem -> qa; qa -> ui;
}""")
    st.markdown("""
- **Perception** turns each frame's description into objects with colour, make/model, clothing, action and zone. In production this is a detector or vision-language model on pixels; the interface stays the same.
- **Entity memory** is what gives the agent context across the whole video: "blue truck" at 10:15 is resolved to the same *Blue Ford F150* (V2) seen at 10:11, so a second entry at 11:58 becomes *entered twice today*.
- **Rules** read memory, not single frames: loitering is dwell time, repeat vehicles are entry counts, and a hoodie seen climbing the fence at 02:30 is linked to the loiterer from 00:01.
- **Index**: every frame, detection and alert goes into SQLite with B-tree indexes on time, class and entity, and an FTS5 full-text index on captions.
- **Q&A**: an LLM gets six tools over the index and memory and must answer from their results. Without an API key, a deterministic router calls the same tools.
""")
    st.markdown("#### Active rule thresholds")
    st.json(rules, expanded=False)
