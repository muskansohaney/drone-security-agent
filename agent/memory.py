"""Entity memory: who and what has been on the property today.

Each detection is resolved to a persistent entity (V1 = a vehicle,
P1 = a person). This is what lets the agent say "the blue F150 entered
twice today" or "this is the same person who loitered at the gate at
midnight", instead of judging every frame in isolation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import KNOWN_ENTITIES, RULES
from .perception import Detection, VEHICLE_CLASSES


@dataclass
class Entity:
    entity_id: str
    cls: str
    color: str | None = None
    make: str | None = None
    model: str | None = None
    attributes: set = field(default_factory=set)
    known_label: str | None = None
    first_seen: int = 0
    last_seen: int = 0
    last_zone: str | None = None
    last_action: str | None = None
    zone_since: int = 0              # when it arrived in its current zone
    stationary_since: int | None = None
    visits: int = 0
    entries: int = 0
    sightings: list = field(default_factory=list)   # (t, frame_id, zone, action)
    zones: list = field(default_factory=list)
    linked_to: set = field(default_factory=set)      # possible same individual
    companions: set = field(default_factory=set)     # vehicle a person arrived with
    present: bool = True

    @property
    def known(self) -> bool:
        return self.known_label is not None

    def label(self) -> str:
        if self.cls == "hazard":
            return (self.model or "hazard").title()
        if self.cls == "animal":
            return (self.model or "animal").title()
        bits = []
        if self.color and self.cls != "person":
            bits.append(self.color)
        if self.make:
            bits.append(self.make.upper() if self.make in {"dhl", "fedex", "ups"} else self.make.title())
        if self.model:
            bits.append(self.model.upper() if any(c.isdigit() for c in self.model) else self.model.title())
        noun = {"truck": "pickup" if self.model else "truck"}.get(self.cls, self.cls)
        if not (self.cls == "car" and self.model):
            bits.append(noun)
        s = " ".join(bits)
        if self.cls == "person":
            if "courier" in self.attributes:
                s = "Courier"
            elif self.attributes:
                s += " in " + ", ".join(sorted(self.attributes))
        s = s[0].upper() + s[1:]
        return f"{s} ({self.known_label})" if self.known else s

    def summary(self) -> dict:
        return {
            "id": self.entity_id, "label": self.label(), "class": self.cls,
            "known": self.known, "first_seen": self.first_seen, "last_seen": self.last_seen,
            "visits": self.visits, "entries": self.entries, "sightings": len(self.sightings),
            "zones": list(dict.fromkeys(self.zones)), "linked_to": sorted(self.linked_to),
            "companions": sorted(self.companions),
        }


def _compatible(a, b) -> bool:
    return a is None or b is None or a == b


class EntityMemory:
    def __init__(self, rules: dict = RULES):
        self.rules = rules
        self.entities: dict[str, Entity] = {}
        self._counters = {"V": 0, "P": 0, "O": 0}
        self.last_person: Entity | None = None

    # ---------- matching ----------
    def _new_id(self, cls: str) -> str:
        prefix = "V" if cls in VEHICLE_CLASSES else "P" if cls == "person" else "O"
        self._counters[prefix] += 1
        return f"{prefix}{self._counters[prefix]}"

    def _score_vehicle(self, e: Entity, d: Detection) -> int:
        if e.cls != d.cls:
            return -1
        if not (_compatible(e.color, d.color) and _compatible(e.make, d.make) and _compatible(e.model, d.model)):
            return -1
        return sum(1 for a, b in ((e.color, d.color), (e.make, d.make), (e.model, d.model)) if a and a == b)

    def _match(self, d: Detection, t: int) -> Entity | None:
        window = self.rules["person_match_window_seconds"]
        if d.cls in VEHICLE_CLASSES:
            best, best_score = None, 0
            for e in self.entities.values():
                s = self._score_vehicle(e, d)
                if s > best_score or (s == best_score and s > 0 and best and e.last_seen > best.last_seen):
                    best, best_score = e, s
            if best:
                return best
            # Bare "a truck" with no attributes: same truck if one was seen recently
            recent = [e for e in self.entities.values()
                      if e.cls == d.cls and t - e.last_seen <= window and self._score_vehicle(e, d) >= 0]
            return max(recent, key=lambda e: e.last_seen) if recent else None

        if d.cls == "person":
            attrs = set(d.attributes)
            for e in self.entities.values():   # whitelisted people match at any time
                if e.cls == "person" and e.known and attrs & e.attributes:
                    return e
            cands = []
            for e in self.entities.values():
                if e.cls != "person" or t - e.last_seen > window:
                    continue
                if attrs and e.attributes and not (attrs & e.attributes):
                    continue
                cands.append(e)
            if d.same_as_previous and self.last_person and self.last_person in cands:
                return self.last_person
            if attrs:
                exact = [e for e in cands if attrs & e.attributes]
                if exact:
                    return max(exact, key=lambda e: e.last_seen)
            return max(cands, key=lambda e: e.last_seen) if cands else None

        # packages, animals, hazards: same class in the same zone
        for e in self.entities.values():
            if e.cls == d.cls and e.last_zone == d.zone and e.present and _compatible(e.model, d.model):
                return e
        return None

    def _known_label(self, e: Entity) -> str | None:
        for k in KNOWN_ENTITIES:
            if k["cls"] != e.cls:
                continue
            if e.cls == "person":
                if set(k.get("attributes", [])) & e.attributes:
                    return k["label"]
            elif all(k.get(f) == getattr(e, f) for f in ("color", "make", "model")):
                return k["label"]
        return None

    # ---------- update ----------
    def observe(self, d: Detection, t: int, frame_id: int) -> tuple[Entity, list[str]]:
        """Resolve a detection to an entity and update it. Returns the
        entity and the list of notable changes (new, new_visit, zone_change, ...)."""
        changes: list[str] = []
        e = self._match(d, t)
        if e is None:
            e = Entity(self._new_id(d.cls), d.cls, d.color, d.make, d.model, set(d.attributes),
                       first_seen=t, last_seen=t, last_zone=d.zone, zone_since=t)
            self.entities[e.entity_id] = e
            changes.append("new")
        else:
            gained = set(d.attributes) - e.attributes
            e.color, e.make, e.model = e.color or d.color, e.make or d.make, e.model or d.model
            e.attributes |= set(d.attributes)
            if gained:
                changes.append("attributes")
            away = t - e.last_seen > self.rules["visit_gap_seconds"] and e.last_action not in ("parked", "stationary", "drop")
            if not e.present or away:
                changes.append("new_visit")

        if "new" in changes or "new_visit" in changes:
            e.visits += 1
            e.zone_since = t
            e.stationary_since = None
        if d.action == "enter" and ("new" in changes or "new_visit" in changes or e.last_action != "enter"):
            e.entries += 1
            changes.append("entry")

        if d.zone != e.last_zone and "new" not in changes:
            changes.append("zone_change")
            e.zone_since = t
        if d.action in ("stationary", "parked", "tamper", "loading", None) and d.zone == e.last_zone:
            if e.stationary_since is None:
                e.stationary_since = e.last_seen if "new" not in changes else t
        else:
            e.stationary_since = t if d.action in ("stationary", "parked", "tamper") else None
        if d.action and d.action != e.last_action:
            changes.append("action")

        e.known_label = e.known_label or self._known_label(e)
        e.last_seen, e.last_zone, e.last_action = t, d.zone, d.action
        e.present = not (d.action == "exit" or (e.cls == "package" and d.action == "pickup"))
        e.sightings.append((t, frame_id, d.zone, d.action))
        e.zones.append(d.zone)
        if e.cls == "person":
            self.last_person = e
            if "attributes" in changes or "new" in changes:
                self._link(e)
        return e, changes

    def _link(self, e: Entity) -> None:
        """Flag earlier, separate person entities wearing the same clothing.
        They may be the same individual returning later."""
        if not e.attributes or e.known:
            return
        for other in self.entities.values():
            if other is e or other.cls != "person" or other.known:
                continue
            if other.attributes & e.attributes:
                e.linked_to.add(other.entity_id)
                other.linked_to.add(e.entity_id)

    def find(self, text: str) -> list[Entity]:
        t = text.lower()
        out = []
        for e in self.entities.values():
            hay = " ".join(filter(None, [e.entity_id.lower(), e.cls, e.color, e.make, e.model,
                                         " ".join(e.attributes), (e.known_label or "").lower()]))
            words = [w for w in t.replace("-", "").split() if len(w) > 2]
            if words and all(w.rstrip("s") in hay.replace("-", "") for w in words):
                out.append(e)
        return out
