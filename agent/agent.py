"""The Drone Security Analyst Agent.

Per frame: perceive -> resolve entities (memory) -> log events ->
evaluate rules -> raise alerts -> index. State carries across the whole
feed, which is what makes "entered twice today" or "same person as at
midnight" possible.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import RULES
from .index import FrameIndex
from .memory import EntityMemory
from .perception import parse_caption, llm_parse, VEHICLE_CLASSES
from .rules import RuleEngine, AlertManager, Alert, zone_label, is_after_hours
from .simulator import Frame, sec_to_clock


@dataclass
class LogEvent:
    t: int
    frame_id: int
    kind: str          # object | scene | system
    message: str
    entity_id: str | None = None
    zone: str | None = None

    @property
    def clock(self) -> str:
        return sec_to_clock(self.t)

    def to_dict(self) -> dict:
        return {"clock": self.clock, "t": self.t, "frame_id": self.frame_id, "kind": self.kind,
                "message": self.message, "entity_id": self.entity_id, "zone": self.zone}


@dataclass
class FrameResult:
    frame: Frame
    detections: list
    events: list
    alerts: list
    latency_ms: float = 0.0


ACTION_VERB = {
    "enter": "entered via", "exit": "left via", "parked": "parked at", "stationary": "standing at",
    "moving": "moving at", "run": "running at", "tamper": "tampering at", "climb": "climbing at",
    "drop": "dropped at", "pickup": "picked up at", "loading": "loading at", "alight": "got out at",
    "active": "detected at",
}


CLASS_VERBS = {
    ("person", "drop"): "dropped a package at", ("package", "drop"): "left at",
    ("person", "pickup"): "picked up a package at", ("package", "pickup"): "collected at",
    ("person", "loading"): "loading cargo at", ("package", "stationary"): "still lying at",
    ("person", "climb"): "climbing over the", ("person", "alight"): "got out of a vehicle at",
}


def verb_for(cls: str, action: str | None) -> str:
    if cls in VEHICLE_CLASSES and action == "loading":
        return "being loaded at"
    return CLASS_VERBS.get((cls, action)) or ACTION_VERB.get(action or "", "spotted at")


class SecurityAgent:
    def __init__(self, rules: dict = RULES, index_path: str = ":memory:",
                 llm_client=None, llm_model: str = "llama-3.3-70b-versatile", use_llm_perception=False):
        self.rules = rules
        self.memory = EntityMemory(rules)
        self.engine = RuleEngine(rules)
        self.alert_mgr = AlertManager(self.engine, rules)
        self.index = FrameIndex(index_path)
        self.events: list[LogEvent] = []
        self.frames: list[Frame] = []
        self.llm_client, self.llm_model = llm_client, llm_model
        self.use_llm_perception = use_llm_perception and llm_client is not None

    @property
    def alerts(self) -> list[Alert]:
        return self.alert_mgr.alerts

    # ---------- main loop ----------
    def process(self, frame: Frame) -> FrameResult:
        t0 = time.perf_counter()
        zone = frame.telemetry.zone
        if self.use_llm_perception:
            dets, flags = llm_parse(frame.description, zone, self.llm_client, self.llm_model)
        else:
            dets, flags = parse_caption(frame.description, zone)

        resolved, events = [], []
        for d in dets:
            e, changes = self.memory.observe(d, frame.t, frame.frame_id)
            d.entity_id, d.entity_label = e.entity_id, e.label()
            resolved.append((d, e, changes))

        # Who came with which vehicle: people seen getting out/loading beside a vehicle
        vehicles = [e for d, e, _ in resolved if e.cls in VEHICLE_CLASSES]
        for d, e, _ in resolved:
            if e.cls == "person" and vehicles and d.action in ("alight", "loading"):
                e.companions.add(vehicles[0].entity_id)

        for d, e, changes in resolved:
            notable = {"new", "new_visit", "zone_change", "action", "entry"} & set(changes)
            if not notable:
                continue
            msg = f"{e.label()} {verb_for(e.cls, d.action)} {zone_label(d.zone)}, {frame.clock}"
            ctx = []
            if d.count > 1:
                ctx.append(f"{d.count} people")
            if "entry" in changes and e.entries > 1:
                ctx.append(f"entry #{e.entries} today")
            elif "new_visit" in changes and not e.known:
                ctx.append(f"visit #{e.visits} today, first seen {sec_to_clock(e.first_seen)}")
            if e.cls == "person" and e.companions:
                v = self.memory.entities[sorted(e.companions)[0]]
                ctx.append(f"with {v.label()}")
            if ctx:
                msg += f" ({'; '.join(ctx)})"
            events.append(LogEvent(frame.t, frame.frame_id, "object", msg, e.entity_id, d.zone))

        low = frame.description.lower()
        if "launched" in low:
            events.append(LogEvent(frame.t, frame.frame_id, "system", f"Drone launched from dock, {frame.clock}", zone="dock"))
        elif "returning to dock" in low:
            events.append(LogEvent(frame.t, frame.frame_id, "system", f"Drone returned to dock, {frame.clock}", zone="dock"))
        if flags.get("gate") == "open" and self.engine.gate_open_since is None:
            events.append(LogEvent(frame.t, frame.frame_id, "scene", f"Main Gate opened, {frame.clock}", zone="main_gate"))
        if flags.get("gate") == "closed":
            events.append(LogEvent(frame.t, frame.frame_id, "scene", f"Main Gate closed, {frame.clock}", zone="main_gate"))

        specs = self.engine.evaluate(frame, resolved, flags, self.memory)
        alerts = self.alert_mgr.ingest(specs, frame)

        self.index.add_frame(frame, resolved)
        self.index.add_alerts(alerts)
        self.events.extend(events)
        self.frames.append(frame)
        return FrameResult(frame, [d for d, _, _ in resolved], events, alerts,
                           (time.perf_counter() - t0) * 1000)

    def run(self, frames: list[Frame]) -> list[FrameResult]:
        out = [self.process(f) for f in frames]
        self.index.commit()
        return out

    # ---------- context ----------
    def entities(self) -> list[dict]:
        return [e.summary() for e in self.memory.entities.values()]

    def context_snapshot(self) -> dict:
        """Compact state of the whole day, used by the summary and the Q&A agent."""
        ents = list(self.memory.entities.values())
        return {
            "frames": len(self.frames),
            "time_range": [sec_to_clock(self.frames[0].t), sec_to_clock(self.frames[-1].t)] if self.frames else [],
            "entities": [e.summary() for e in ents],
            "alerts": [a.to_dict() for a in self.alerts],
            "alert_counts": {s: sum(1 for a in self.alerts if a.severity == s)
                             for s in ("CRITICAL", "HIGH", "MEDIUM", "LOW")},
        }

    def summary(self) -> str:
        """One-sentence summary of the feed, built from memory (no LLM needed)."""
        if not self.frames:
            return "No frames processed yet."
        ents = self.memory.entities.values()
        crit = [a for a in self.alerts if a.severity == "CRITICAL"]
        parts = []
        loit = next((a for a in self.alerts if a.rule == "loitering"), None)
        rep = next((a for a in self.alerts if a.rule == "repeat_subject"), None)
        if loit:
            p = self.memory.entities.get(loit.entity_id)
            pl = p.label() if p else "Person"
            s = f"a {pl[0].lower() + pl[1:]} loitered at the {zone_label(loit.zone).lower()} at {sec_to_clock(p.first_seen) if p else loit.clock}"
            if rep and rep.t > loit.t and rep.t - loit.t > 3600:
                s += f" and apparently returned over the {zone_label(rep.zone).lower()} at {rep.clock}"
            parts.append(s)
        for e in ents:
            if e.cls in VEHICLE_CLASSES and not e.known and e.entries >= 2:
                word = {2: "twice", 3: "three times"}.get(e.entries, f"{e.entries} times")
                lab = e.label()
                parts.append(f"a {lab[0].lower() + lab[1:]} entered {word}")
        if any(a.rule == "hazard" for a in self.alerts):
            h = next(a for a in self.alerts if a.rule == "hazard")
            parts.append(f"smoke was spotted at the {zone_label(h.zone).lower()} at {h.clock}")
        if not parts:
            n_obj = sum(1 for e in ents if e.cls != "hazard")
            parts.append(f"{n_obj} objects were tracked with no serious incidents")
        lead = (f"Across {len(self.frames)} frames from {sec_to_clock(self.frames[0].t)} to "
                f"{sec_to_clock(self.frames[-1].t)}, ")
        body = ", ".join(parts[:-1]) + (", and " if len(parts) > 1 else "") + parts[-1]
        tail = f", raising {len(self.alerts)} alerts ({len(crit)} critical)."
        return lead + body + tail
