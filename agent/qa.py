"""Follow-up questions over the agent's memory and index.

Two modes behind one interface:
  * LLM mode: an LLM (Groq, Llama 3.3 70B) gets a small set of tools that
    run real queries against the index and memory, and must answer from
    the tool results. It can chain calls ("when did the truck come?" ->
    entity_history -> events).
  * Offline mode: a deterministic intent router calls the same tools.
    Used when no API key is set, and in tests.
"""
from __future__ import annotations

import json
import re

from .config import ZONES
from .perception import zone_from_text
from .rules import zone_label
from .simulator import sec_to_clock

TIME_RE = r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)"


def _norm_time(s: str) -> str:
    s = s.strip().lower().replace(" ", "")
    pm, am = s.endswith("pm"), s.endswith("am")
    s = s.rstrip("apm")
    h, _, m = s.partition(":")
    h, m = int(h), int(m or 0)
    if pm and h < 12:
        h += 12
    if am and h == 12:
        h = 0
    return f"{h:02d}:{m:02d}"


class AgentTools:
    """Plain Python functions the LLM (or the router) can call."""

    def __init__(self, agent):
        self.agent = agent
        self.ix = agent.index

    def search_events(self, object: str | None = None, color: str | None = None, zone: str | None = None,
                      start: str | None = None, end: str | None = None) -> list[dict]:
        z = zone_from_text(zone) if zone and zone not in ZONES else zone
        rows = self.ix.events_for(object, start, end, z, color)
        return [{"time": r["clock"], "object": r["label"], "action": r["action"], "zone": zone_label(r["zone"]),
                 "entity": r["entity_id"], "frame": r["frame_id"], "caption": r["description"]} for r in rows]

    def get_alerts(self, severity: str | None = None, zone: str | None = None,
                   start: str | None = None, end: str | None = None) -> list[dict]:
        z = zone_from_text(zone) if zone and zone not in ZONES else zone
        return [{"time": a["clock"], "severity": a["severity"], "rule": a["rule"], "message": a["message"],
                 "recommendation": a["recommendation"]} for a in self.ix.alerts(severity, start, end, z)]

    def frames_between(self, start: str | None = None, end: str | None = None, zone: str | None = None) -> list[dict]:
        z = zone_from_text(zone) if zone and zone not in ZONES else zone
        return [{"time": f["clock"], "frame": f["frame_id"], "zone": zone_label(f["zone"]),
                 "caption": f["description"], "battery": f["battery"]} for f in self.ix.frames_between(start, end, z)]

    def entity_history(self, query: str) -> list[dict]:
        out = []
        for e in self.agent.memory.find(query):
            out.append({"entity": e.entity_id, "label": e.label(), "visits": e.visits, "entries": e.entries,
                        "first_seen": sec_to_clock(e.first_seen), "last_seen": sec_to_clock(e.last_seen),
                        "zones": ", ".join(zone_label(z) for z in dict.fromkeys(e.zones)),
                        "entry_times": ", ".join(sec_to_clock(s[0]) for s in e.sightings if s[3] == "enter"),
                        "possibly_same_as": ", ".join(sorted(e.linked_to))})
        return out

    def object_overview(self) -> list[dict]:
        out = []
        for e in self.agent.memory.entities.values():
            out.append({"entity": e.entity_id, "object": e.label(), "class": e.cls,
                        "first_seen": sec_to_clock(e.first_seen), "sightings": len(e.sightings),
                        "known": "yes" if e.known else "no"})
        return out

    def search_captions(self, text: str) -> list[dict]:
        return [{"time": f["clock"], "frame": f["frame_id"], "zone": zone_label(f["zone"]),
                 "caption": f["description"]} for f in self.ix.search_text(text)]

    def day_summary(self) -> list[dict]:
        return [{"summary": self.agent.summary()}]


TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "search_events", "description": "Object sightings from the frame index. Filter by object (class like truck/person/car/van/motorcycle/package/dog/vehicle, or a make/model like F150), colour, zone, and time range HH:MM.",
        "parameters": {"type": "object", "properties": {
            "object": {"type": "string"}, "color": {"type": "string"}, "zone": {"type": "string"},
            "start": {"type": "string"}, "end": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "get_alerts", "description": "Alerts raised, optionally by severity (CRITICAL/HIGH/MEDIUM/LOW), zone, time range.",
        "parameters": {"type": "object", "properties": {
            "severity": {"type": "string"}, "zone": {"type": "string"},
            "start": {"type": "string"}, "end": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "frames_between", "description": "Raw frames (caption + telemetry) in a time range HH:MM, optionally one zone.",
        "parameters": {"type": "object", "properties": {
            "start": {"type": "string"}, "end": {"type": "string"}, "zone": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "entity_history", "description": "Memory of a tracked entity: visits, entry times, zones, possible links to earlier sightings. Query by description e.g. 'blue F150' or 'hoodie' or an id like P1.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "object_overview", "description": "Every distinct object/entity seen in the video.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "search_captions", "description": "Full-text search over frame captions.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
]

SYSTEM_PROMPT = """You are a drone security analyst for one property. You answer the owner's
questions about today's drone footage. Use the tools to look things up; never invent times,
objects or alerts that the tools did not return. Times are HH:MM, 24-hour. Be concise: lead
with the direct answer, then the key evidence (times, zones). If something is a security
concern, say what you recommend. Context for the whole day:
{context}"""


class QAAgent:
    def __init__(self, agent, llm_client=None, model: str = "llama-3.3-70b-versatile"):
        self.agent, self.tools = agent, AgentTools(agent)
        self.client, self.model = llm_client, model

    def ask(self, question: str) -> dict:
        if self.client is not None:
            try:
                return self._ask_llm(question)
            except Exception as exc:  # network, quota, bad tool call -> fall back
                res = self._ask_offline(question)
                res["note"] = f"LLM unavailable ({type(exc).__name__}); answered offline."
                return res
        return self._ask_offline(question)

    # ---------- LLM mode ----------
    def _ask_llm(self, question: str) -> dict:
        snap = self.agent.context_snapshot()
        ctx = json.dumps({"time_range": snap["time_range"], "frames": snap["frames"],
                          "alert_counts": snap["alert_counts"],
                          "entities": [{k: v for k, v in e.items() if k in ("id", "label", "visits", "entries", "linked_to")}
                                       for e in snap["entities"]],
                          "summary": self.agent.summary()})
        msgs = [{"role": "system", "content": SYSTEM_PROMPT.format(context=ctx)},
                {"role": "user", "content": question}]
        calls, rows = [], []
        for _ in range(4):
            resp = self.client.chat.completions.create(model=self.model, messages=msgs, tools=TOOL_SPECS,
                                                       tool_choice="auto", temperature=0)
            msg = resp.choices[0].message
            if not msg.tool_calls:
                return {"answer": msg.content, "rows": rows, "tool_calls": calls, "mode": "llm"}
            msgs.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                fn = getattr(self.tools, tc.function.name, None)
                args = json.loads(tc.function.arguments or "{}")
                result = fn(**args) if fn else [{"error": "unknown tool"}]
                calls.append({"tool": tc.function.name, "args": args, "results": len(result)})
                rows = result
                msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result[:40])})
        return {"answer": "I could not finish that lookup in a few steps.", "rows": rows, "tool_calls": calls, "mode": "llm"}

    # ---------- offline mode ----------
    def _ask_offline(self, q: str) -> dict:
        ql = q.lower()
        T = self.tools
        start = end = None
        m = re.search(r"between\s+" + TIME_RE + r"\s+(?:and|to|-)\s+" + TIME_RE, ql)
        if m:
            start, end = _norm_time(m.group(1)), _norm_time(m.group(2))
        else:
            m = re.search(r"\b(after|since)\s+" + TIME_RE, ql)
            if m:
                start = _norm_time(m.group(2))
            m2 = re.search(r"\bbefore\s+" + TIME_RE, ql)
            if m2:
                end = _norm_time(m2.group(1))
            m3 = re.search(r"\bat\s+(\d{1,2}:\d{2}|\d{1,2}\s*(?:am|pm))", ql)
            if m3 and not (m or m2):
                c = _norm_time(m3.group(1))
                h, mi = map(int, c.split(":"))
                start, end = c, f"{h:02d}:{min(mi + 10, 59):02d}"
        if "midnight" in ql and not start:
            start, end = "00:00", "01:00"
        elif re.search(r"\b(night|overnight)\b", ql) and not start:
            start, end = "00:00", "06:00"
        zone = zone_from_text(ql)
        obj = None
        for w, o in [("f150", "f150"), ("f-150", "f150"), ("truck", "truck"), ("pickup", "truck"), ("car", "car"),
                     ("vehicle", "vehicle"), ("van", "van"), ("motorcycle", "motorcycle"), ("bike", "motorcycle"),
                     ("people", "person"), ("person", "person"), ("someone", "person"), ("who", "person"),
                     ("package", "package"), ("parcel", "package"), ("dog", "dog"), ("animal", "animal"),
                     ("smoke", "hazard"), ("fire", "hazard")]:
            if re.search(r"\b" + re.escape(w) + r"s?\b", ql):
                obj = o
                break
        color = next((c for c in ("blue", "red", "white", "black", "yellow", "grey", "silver") if c in ql), None)

        def done(answer, rows, tool, args):
            return {"answer": answer, "rows": rows, "tool_calls": [{"tool": tool, "args": args, "results": len(rows)}],
                    "mode": "offline"}

        if re.search(r"summar|what happened today|overview of the day|recap", ql):
            return done(self.agent.summary(), [], "day_summary", {})

        if re.search(r"what objects|which objects|what (did|do) you see|everything (you )?saw|list (all )?objects", ql):
            rows = T.object_overview()
            groups = {}
            for r in rows:
                groups.setdefault(r["class"], []).append(r["object"])
            parts = [f"{len(v)} {k}{'s' if len(v) > 1 else ''} ({', '.join(dict.fromkeys(v))})" for k, v in groups.items()]
            return done(f"I tracked {len(rows)} distinct objects: " + "; ".join(parts) + ".", rows, "object_overview", {})

        if re.search(r"how many times|how often|how many visits|did .* come back|when did .* (come|enter|arrive)", ql) and (obj or color):
            query = " ".join(filter(None, [color, "f150" if obj == "f150" else obj if obj not in (None, "vehicle") else None]))
            rows = T.entity_history(query)
            if not rows:
                return done(f"I have no record of a {query}.", rows, "entity_history", {"query": query})
            r = rows[0]
            word = {1: "once", 2: "twice"}.get(r["entries"], f"{r['entries']} times")
            ans = f"The {r['label']} ({r['entity']}) entered {word} today" + \
                  (f", at {r['entry_times']}" if r["entry_times"] else "") + \
                  f". Seen between {r['first_seen']} and {r['last_seen']} at {r['zones']}."
            return done(ans, rows, "entity_history", {"query": query})

        if re.search(r"alert|alarm|incident|suspicious|threat|concern|danger|unsafe", ql):
            sev = next((s for s in ("critical", "high", "medium", "low") if s in ql), None)
            rows = T.get_alerts(sev, zone, start, end)
            if not rows:
                return done("No alerts match that.", rows, "get_alerts", {"severity": sev, "zone": zone, "start": start, "end": end})
            top = rows[:5]
            ans = f"{len(rows)} alert{'s' if len(rows) != 1 else ''}" + (f" ({sev.upper()})" if sev else "") + ". " + \
                  " ".join(f"{a['time']} [{a['severity']}] {a['message'].rstrip('.')}." for a in top)
            if len(rows) > 5:
                ans += f" …and {len(rows) - 5} more in the table."
            return done(ans, rows, "get_alerts", {"severity": sev, "zone": zone, "start": start, "end": end})

        if obj or color or zone:
            o = None if obj in ("person",) and "who" in ql and not re.search(r"person|people|someone", ql) else obj
            rows = T.search_events(o if o != "hazard" else "hazard", color, zone, start, end)
            if not rows and (start or end):
                rows = T.frames_between(start, end, zone)
                return done(f"No {obj or 'object'} sightings there; here are the {len(rows)} frames in that window.",
                            rows, "frames_between", {"start": start, "end": end, "zone": zone})
            if not rows:
                return done("Nothing matching that was seen.", rows, "search_events", {"object": o, "color": color, "zone": zone})
            ents = list(dict.fromkeys(r["object"] for r in rows))
            where = f" at {zone_label(zone)}" if zone else ""
            when = f" between {start or 'start'} and {end or 'end'}" if (start or end) else ""
            ans = (f"{len(rows)} {(obj or 'object') if obj != 'hazard' else 'hazard'} events{where}{when}, "
                   f"from {rows[0]['time']} to {rows[-1]['time']}, involving: {', '.join(ents[:6])}.")
            return done(ans, rows, "search_events", {"object": o, "color": color, "zone": zone, "start": start, "end": end})

        if start or end:
            rows = T.frames_between(start, end)
            ans = f"{len(rows)} frames between {start or 'start'} and {end or 'end'}: " + \
                  " ".join(f"{r['time']} {r['caption']}." for r in rows[:6])
            return done(ans, rows, "frames_between", {"start": start, "end": end})

        words = [w for w in re.findall(r"[a-z0-9]+", ql) if len(w) > 3 and w not in
                 {"what", "when", "where", "show", "were", "there", "which", "about", "with", "have", "that", "this", "from", "today", "video", "anything", "something", "tell", "about"}]
        rows = T.search_captions(" ".join(words)) if words else []
        if rows:
            return done(f"Found {len(rows)} frames mentioning {', '.join(words)}.", rows, "search_captions", {"text": " ".join(words)})
        return done("I could not match that to the footage. Try asking about an object (\"show all truck events\"), "
                    "a time (\"what happened between 00:00 and 01:00?\") or alerts.", [], "none", {})


def llm_summary(agent, client, model: str = "llama-3.3-70b-versatile") -> str:
    """One-sentence summary written by the LLM from the agent's structured memory."""
    snap = agent.context_snapshot()
    payload = {"entities": [{k: e[k] for k in ("id", "label", "visits", "entries", "linked_to")} for e in snap["entities"]],
               "alerts": [{k: a[k] for k in ("clock", "severity", "message")} for a in snap["alerts"]],
               "time_range": snap["time_range"]}
    resp = client.chat.completions.create(
        model=model, temperature=0.2,
        messages=[{"role": "user", "content":
                   "Write ONE sentence (max 45 words) summarising this drone security footage for the property owner. "
                   "Mention the most serious incidents with times. Use only these facts:\n" + json.dumps(payload)}])
    return resp.choices[0].message.content.strip()
