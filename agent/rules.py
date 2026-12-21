"""Alert rules. Each rule reads the frame, the resolved detections and the
agent's memory, and returns zero or more alerts. Thresholds come from
config.RULES so a property owner can tune them without touching code.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

from .config import RULES, ZONES, PERIMETER_ZONES, SEVERITY_ORDER
from .simulator import sec_to_clock, clock_to_sec


@dataclass
class Alert:
    alert_id: int
    t: int
    rule: str
    category: str          # security | safety
    severity: str          # LOW | MEDIUM | HIGH | CRITICAL
    message: str
    recommendation: str
    zone: str | None = None
    entity_id: str | None = None
    frame_id: int | None = None
    context: list = field(default_factory=list)

    @property
    def clock(self) -> str:
        return sec_to_clock(self.t)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["clock"] = self.clock
        return d


def zone_label(z: str | None) -> str:
    return ZONES.get(z or "", {}).get("label", (z or "unknown").replace("_", " ").title())


def is_after_hours(t: int, rules: dict = RULES) -> bool:
    start = clock_to_sec(rules["after_hours"]["start"])
    end = clock_to_sec(rules["after_hours"]["end"])
    tod = t % 86400
    return tod >= start or tod < end


def _mins(sec: float) -> str:
    m = int(round(sec / 60))
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60} min"


class RuleEngine:
    def __init__(self, rules: dict = RULES):
        self.rules = rules
        self.gate_open_since: int | None = None
        self.gate_unattended_since: int | None = None
        self.entity_alerts: dict[str, list[str]] = {}   # entity -> rule names fired

    def evaluate(self, frame, resolved, flags, memory) -> list[dict]:
        """resolved: list of (detection, entity, changes). Returns alert specs
        (dicts) that the AlertManager turns into Alert objects."""
        R, t, out = self.rules, frame.t, []
        night = is_after_hours(t, R)
        clock = sec_to_clock(t)

        for d, e, changes in resolved:
            label, zl = e.label(), zone_label(d.zone)

            if d.cls == "hazard":
                out.append(dict(rule="hazard", category="safety", severity="CRITICAL", key=("hazard", d.zone),
                                message=f"{label} detected at {zl}, {clock}",
                                recommendation="Alert on-site staff and fire services now; hold the drone at a safe standoff and stream live video to the owner.",
                                zone=d.zone, entity_id=e.entity_id))
                continue
            if e.known or d.cls in ("animal", "package"):
                continue

            # Perimeter breach: someone climbing in, or a person at the fence line
            if d.cls == "person" and (d.action == "climb" or (d.zone in PERIMETER_ZONES and night)):
                sev = "CRITICAL" if d.action == "climb" else "HIGH"
                what = "climbing over" if d.action == "climb" else "moving along"
                out.append(dict(rule="perimeter_breach", category="security", severity=sev,
                                key=("perimeter", e.entity_id),
                                message=f"{label} {what} the {zl.lower()}, {clock}",
                                recommendation="Track the person with the drone, turn on the spotlight and siren, and dispatch the guard to the breach point.",
                                zone=d.zone, entity_id=e.entity_id))

            # After-hours presence of anyone or anything unknown
            if night and d.cls in ("person", "truck", "car", "van", "motorcycle") and \
                    ({"new", "new_visit"} & set(changes)):
                extra = " with lights off" if flags.get("lights_off") else ""
                sev = "HIGH"
                out.append(dict(rule="after_hours", category="security", severity=sev,
                                key=("after_hours", e.entity_id),
                                message=f"Unknown {label[0].lower() + label[1:]} at {zl}{extra} after hours, {clock}",
                                recommendation="Keep the drone on station and record; warn over the speaker and notify the guard if the subject does not leave.",
                                zone=d.zone, entity_id=e.entity_id))

            # Loitering: stationary in one zone beyond the threshold
            if d.cls == "person" and e.stationary_since is not None:
                dwell = t - e.stationary_since
                if dwell >= R["loitering_min_seconds"]:
                    out.append(dict(rule="loitering", category="security",
                                    severity="CRITICAL" if night else "HIGH",
                                    key=("loitering", e.entity_id),
                                    message=f"{label} loitering at {zl} for {_mins(dwell)} (since {sec_to_clock(e.stationary_since)})",
                                    recommendation="Hover over the subject, switch on the spotlight and a recorded warning, and notify the guard.",
                                    zone=d.zone, entity_id=e.entity_id))

            # Tampering with doors, locks, windows
            if d.cls == "person" and d.action == "tamper":
                out.append(dict(rule="tampering", category="security",
                                severity="CRITICAL" if night else "HIGH",
                                key=("tamper", e.entity_id, d.zone),
                                message=f"{label} tampering at {zl}, {clock}",
                                context=[f"caption: {frame.description.strip()}"],
                                recommendation="Check the entry point is secure, keep recording for evidence, and notify the guard.",
                                zone=d.zone, entity_id=e.entity_id))

            # The same unknown vehicle keeps coming back
            if d.cls in ("truck", "car", "van", "motorcycle") and "entry" in changes and \
                    e.entries >= R["repeat_vehicle_entries"]:
                times = ", ".join(sec_to_clock(s[0]) for s in e.sightings if s[3] == "enter")
                word = {2: "twice", 3: "three times"}.get(e.entries, f"{e.entries} times")
                out.append(dict(rule="repeat_vehicle", category="security", severity="MEDIUM",
                                key=("repeat_vehicle", e.entity_id, e.entries),
                                message=f"{label} entered {word} today ({times})",
                                recommendation="Confirm with the owner whether this vehicle is expected; if not, capture the number plate on its next visit.",
                                zone=d.zone, entity_id=e.entity_id))

            # A person matching someone seen earlier in a separate incident
            if d.cls == "person" and e.linked_to and ("attributes" in changes or "new" in changes):
                flagged = [o for o in e.linked_to if self.entity_alerts.get(o)]
                if flagged:
                    other = memory.entities[flagged[0]]
                    first_alert = min(tt for _, tt in self.entity_alerts[other.entity_id])
                    out.append(dict(rule="repeat_subject", category="security", severity="CRITICAL" if night else "HIGH",
                                    key=("repeat_subject", e.entity_id),
                                    message=f"{label} at {zl}, {clock} matches {other.entity_id}, who triggered "
                                            f"{', '.join(sorted({rr.replace('_', ' ') for rr, _ in self.entity_alerts[other.entity_id]}))} alerts from {sec_to_clock(first_alert)}. Possible return of the same person.",
                                    recommendation="Treat as an escalating incident: notify the owner and guard, share both clips, and consider calling the police.",
                                    zone=d.zone, entity_id=e.entity_id, context=[f"linked:{other.entity_id}"]))

        # Package left unattended
        for e in memory.entities.values():
            if e.cls == "package" and e.present and e.last_seen == t and \
                    t - e.first_seen >= R["unattended_package_seconds"]:
                out.append(dict(rule="unattended_package", category="security", severity="MEDIUM",
                                key=("package", e.entity_id),
                                message=f"Package unattended at {zone_label(e.last_zone)} for {_mins(t - e.first_seen)} (dropped {sec_to_clock(e.first_seen)})",
                                recommendation="Ask the guard to collect it or verify the delivery with the owner.",
                                zone=e.last_zone, entity_id=e.entity_id))

        # Gate left open with nobody around
        if flags.get("gate") == "open":
            self.gate_open_since = self.gate_open_since or t
            if flags.get("unattended"):
                self.gate_unattended_since = self.gate_unattended_since or t
                if t - self.gate_unattended_since >= R["gate_open_seconds"]:
                    out.append(dict(rule="gate_open", category="security", severity="MEDIUM",
                                    key=("gate_open",),
                                    message=f"Main Gate open and unattended for {_mins(t - self.gate_unattended_since)} (since {sec_to_clock(self.gate_unattended_since)})",
                                    recommendation="Notify the guard to close the gate.",
                                    zone="main_gate"))
        elif flags.get("gate") == "closed":
            self.gate_open_since = self.gate_unattended_since = None

        # Drone safety from telemetry
        tel = frame.telemetry
        if tel.zone != "dock" or tel.altitude > 0:
            if tel.battery < R["battery_low_pct"]:
                out.append(dict(rule="low_battery", category="safety", severity="HIGH", key=("battery",),
                                message=f"Drone battery at {tel.battery:.0f}%, {clock}",
                                recommendation="Abort the patrol and return to dock now.", zone=tel.zone))
            if tel.wind_mps > R["wind_max_mps"]:
                out.append(dict(rule="high_wind", category="safety", severity="HIGH", key=("wind",),
                                message=f"Wind {tel.wind_mps:.1f} m/s exceeds the {R['wind_max_mps']} m/s limit, {clock}",
                                recommendation="Cut the patrol short and return to dock; resume when wind drops.", zone=tel.zone))
            dist = math.hypot(tel.x, tel.y)
            if dist > R["geofence_radius_m"]:
                out.append(dict(rule="geofence", category="safety", severity="HIGH", key=("geofence",),
                                message=f"Drone {dist:.0f} m from dock, outside the {R['geofence_radius_m']} m geofence, {clock}",
                                recommendation="Return inside the geofence immediately; check wind drift.", zone=tel.zone))
            if 0 < tel.altitude < R["min_safe_altitude_m"]:
                out.append(dict(rule="low_altitude", category="safety", severity="MEDIUM", key=("altitude",),
                                message=f"Drone altitude {tel.altitude:.0f} m below the safe minimum, {clock}",
                                recommendation="Climb to patrol altitude.", zone=tel.zone))
        return out


class AlertManager:
    """Turns alert specs into alerts, suppressing duplicates within a
    cooldown and keeping a per-entity history the rules can read back."""

    def __init__(self, engine: RuleEngine, rules: dict = RULES):
        self.engine, self.rules = engine, rules
        self.alerts: list[Alert] = []
        self._last: dict[tuple, int] = {}

    def ingest(self, specs: list[dict], frame) -> list[Alert]:
        new = []
        # A generic after-hours alert adds nothing if the same entity already
        # has a more specific alert in this frame.
        specific = {s.get("entity_id") for s in specs if s["rule"] != "after_hours" and s.get("entity_id")}
        specs = [s for s in specs if not (s["rule"] == "after_hours" and s.get("entity_id") in specific)]
        for s in specs:
            key = s.pop("key")
            last = self._last.get(key)
            if last is not None and frame.t - last < self.rules["alert_cooldown_seconds"]:
                continue
            self._last[key] = frame.t
            a = Alert(alert_id=len(self.alerts) + 1, t=frame.t, frame_id=frame.frame_id, **s)
            self.alerts.append(a)
            new.append(a)
            if a.entity_id:
                self.engine.entity_alerts.setdefault(a.entity_id, []).append((a.rule, a.t))
        new.sort(key=lambda a: -SEVERITY_ORDER[a.severity])
        return new
