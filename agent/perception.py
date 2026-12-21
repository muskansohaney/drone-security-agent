"""Perception: turns a frame caption into structured detections.

In production this stage is a detector or a vision-language model (VLM)
reading pixels. Here the input is a caption, so the job is information
extraction: which objects, with what attributes, doing what, where.
The rule-based parser is deterministic and fast (used for tests and
scale), and `llm_parse` can replace it with a structured-output LLM call.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict

from .config import ZONE_ALIASES

VEHICLE_CLASSES = {"truck", "car", "van", "motorcycle"}

CLASS_WORDS = {
    "person": ["person", "man", "woman", "individual", "intruder", "courier", "guard",
               "people", "someone", "men", "women", "worker", "child"],
    "truck": ["truck", "pickup", "lorry"],
    "car": ["car", "sedan", "suv", "hatchback"],
    "van": ["van"],
    "motorcycle": ["motorcycle", "motorbike", "bike", "scooter"],
    "animal": ["dog", "cat", "cow", "animal"],
    "package": ["package", "parcel", "box", "boxes"],
    "hazard": ["smoke", "fire", "flames"],
}
WORD_TO_CLASS = {w: c for c, ws in CLASS_WORDS.items() for w in ws}

MAKES = {
    "ford": {"f150": "truck", "f-150": "truck", "ranger": "truck"},
    "honda": {"city": "car", "amaze": "car"},
    "toyota": {"innova": "car", "fortuner": "car", "hilux": "truck"},
    "tata": {"nexon": "car", "ace": "truck"},
    "mahindra": {"scorpio": "car", "thar": "car", "bolero": "truck"},
    "maruti": {"swift": "car", "dzire": "car"},
    "hyundai": {"creta": "car", "i20": "car"},
}
MODEL_TO_MAKE = {m: mk for mk, ms in MAKES.items() for m in ms}
FLEETS = {"dhl", "fedex", "amazon", "bluedart", "ups"}

COLORS = {"blue", "red", "white", "black", "grey", "gray", "silver", "yellow",
          "green", "orange", "brown", "dark"}
GARMENTS = {"hoodie", "jacket", "uniform", "shirt", "coat", "t-shirt", "helmet", "cap"}
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "a": 1}

ACTIONS = [  # (pattern, action) - checked in order, first match wins
    (r"climb|jumping over|scaling|over the (back )?fence", "climb"),
    (r"trying|tamper|forcing|looking into|peering|handle|lock", "tamper"),
    (r"loading|unloading", "loading"),
    (r"dropping|drops|dropped|left a", "drop"),
    (r"picks? up|picking up", "pickup"),
    (r"entering|enters|entered|arriving|arrives|pulls in|coming in", "enter"),
    (r"leaving|leaves|left through|exits|exiting|departing|drives away|driving out|gone", "exit"),
    (r"getting out|getting off", "alight"),
    (r"running|fleeing", "run"),
    (r"standing|lingering|loitering|waiting|crouching|hiding|still lying|lying", "stationary"),
    (r"parked|stationary|stopping|stopped", "parked"),
    (r"walking|moving|crossing|driving", "moving"),
    (r"rising|coming from", "active"),
]

NEGATION = re.compile(r"\b(no one|nobody|no people|no activity|no longer|clear|no vehicles|no \w+ nearby)\b", re.I)


@dataclass
class Detection:
    cls: str
    color: str | None = None
    make: str | None = None
    model: str | None = None
    attributes: list[str] = field(default_factory=list)
    action: str | None = None
    zone: str | None = None
    count: int = 1
    same_as_previous: bool = False
    entity_id: str | None = None
    entity_label: str | None = None

    @property
    def is_vehicle(self) -> bool:
        return self.cls in VEHICLE_CLASSES

    def describe(self) -> str:
        if self.cls == "hazard":
            return (self.model or "hazard").title()
        if self.cls == "animal":
            return (self.model or "animal").title()
        if self.cls == "person" and "courier" in self.attributes:
            return "Courier"
        bits = []
        if self.color and self.cls != "person":
            bits.append(self.color)
        if self.make:
            bits.append(self.make.title() if self.make not in FLEETS else self.make.upper())
        if self.model:
            bits.append(self.model.upper() if any(ch.isdigit() for ch in self.model) else self.model.title())
        noun = {"truck": "pickup truck" if self.make else "truck"}.get(self.cls, self.cls)
        if self.cls == "truck" and self.model:
            noun = "pickup"
        bits.append(noun)
        s = " ".join(bits)
        if self.cls == "person" and self.attributes:
            s += " in " + ", ".join(self.attributes)
        return s[0].upper() + s[1:]

    def to_dict(self) -> dict:
        return asdict(self)


def zone_from_text(text: str) -> str | None:
    """Finds the zone a caption refers to. A zone after a locative word
    ("at", "near", "next to") wins; otherwise the first zone mentioned."""
    t = (text or "").lower()
    hits, taken = [], set()
    for alias in sorted(ZONE_ALIASES, key=len, reverse=True):
        for m in re.finditer(r"\b" + re.escape(alias) + r"\b", t):
            span = set(range(m.start(), m.end()))
            if span & taken:
                continue
            taken |= span
            locative = bool(re.search(r"\b(at|near|by|inside|next to|outside|along|on|in)\s+(the\s+)?$", t[:m.start()]))
            hits.append((not locative, m.start(), ZONE_ALIASES[alias]))
    return min(hits)[2] if hits else None


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9\-]+", s.lower())


def _action(clause: str) -> str | None:
    c = clause.lower()
    for pat, act in ACTIONS:
        if re.search(pat, c):
            return act
    return None


def parse_caption(text: str, default_zone: str | None = None) -> tuple[list[Detection], dict]:
    """Returns (detections, scene_flags). Scene flags carry non-object facts
    such as gate state, so rules can reason about them."""
    detections: list[Detection] = []
    flags: dict = {}
    low = text.lower()

    # Gate state is a property of the scene, not an object.
    if re.search(r"gate (left |still )?open|opening the (main )?gate", low):
        flags["gate"] = "open"
    if re.search(r"closing the (main )?gate|gate closed", low):
        flags["gate"] = "closed"
    if re.search(r"no one nearby|nobody nearby|no people nearby", low):
        flags["unattended"] = True
    if "lights off" in low:
        flags["lights_off"] = True
    if "beyond the perimeter" in low or "pushed" in low:
        flags["drift"] = True

    frame_zone = zone_from_text(text) or default_zone
    clauses = [c for c in re.split(r",|;|\band\b|\bwith\b(?! its)", text) if c.strip()]
    for clause in clauses:
        toks = _tokens(clause)
        clause_zone = zone_from_text(clause) or frame_zone
        if NEGATION.search(clause):
            continue
        same = bool(re.search(r"\b(same|still|again)\b", clause.lower()))
        act = _action(clause)
        i = 0
        found_in_clause: list[Detection] = []
        while i < len(toks):
            tok = toks[i]
            cls, make, model = WORD_TO_CLASS.get(tok), None, None
            if tok in MODEL_TO_MAKE:
                make, model = MODEL_TO_MAKE[tok], tok
                cls = MAKES[make][tok]
                # "F150 pickup": the class noun after the model is the same object
                if i + 1 < len(toks) and WORD_TO_CLASS.get(toks[i + 1]) in VEHICLE_CLASSES:
                    i += 1
            if cls is None:
                i += 1
                continue
            # Skip "gate" words etc. that are not objects; skip boxes as cargo of a vehicle action
            if cls == "package" and act == "loading":
                i += 1
                continue
            back = toks[max(0, i - 4):i]
            color = next((w for w in reversed(back) if w in COLORS and w != "dark"), None)
            if color == "gray":
                color = "grey"
            if make is None:
                make = next((w for w in back if w in MAKES or w in FLEETS), None)
            near = [w for w in toks[max(0, i - 2):i] if w not in COLORS]
            count = next((NUMBERS[w] for w in reversed(near) if w in NUMBERS), 1)
            d = Detection(cls=cls, color=color, make=make, model=model,
                          action=act, zone=clause_zone, count=count, same_as_previous=same)
            if cls == "person":
                # clothing: "in dark hoodie", "in uniform"; role words
                fwd = toks[i + 1:i + 6]
                for j, w in enumerate(fwd):
                    if w in GARMENTS:
                        adj = fwd[j - 1] if j > 0 and fwd[j - 1] in COLORS else None
                        d.attributes.append(f"{adj} {w}" if adj else w)
                        break
                if tok == "guard":
                    d.attributes.append("uniform") if "uniform" not in " ".join(d.attributes) else None
                    d.attributes = sorted(set(d.attributes))
                if tok == "courier":
                    d.attributes.append("courier")
                d.color = None
            if cls == "hazard":
                d.model = "smoke" if tok == "smoke" else "fire"
            if cls == "animal":
                d.model = tok if tok != "animal" else None
            found_in_clause.append(d)
            i += 1
        if not found_in_clause and act and detections:
            # "Person at gate, trying the lock": action continues the last object
            _merge_action(detections[-1], act)
            continue
        for d in found_in_clause:
            twin = next((e for e in detections if _same_kind(d, e)), None)
            if twin is None:
                detections.append(d)
            elif d.action:
                _merge_action(twin, d.action)
    return detections, flags


ACTION_PRIORITY = ["climb", "tamper", "run", "drop", "pickup", "loading", "enter", "exit",
                   "alight", "stationary", "parked", "moving", "active"]


def _merge_action(d: Detection, act: str) -> None:
    rank = {a: i for i, a in enumerate(ACTION_PRIORITY)}
    if d.action is None or rank.get(act, 99) < rank.get(d.action, 99):
        d.action = act


def _same_kind(a: Detection, b: Detection) -> bool:
    return (a.cls == b.cls and a.color == b.color and a.make == b.make
            and a.model == b.model and a.attributes == b.attributes and a.zone == b.zone)


# ---------- optional LLM perception ----------
LLM_SCHEMA_HINT = {
    "detections": [{
        "cls": "person|truck|car|van|motorcycle|animal|package|hazard",
        "color": "string|null", "make": "string|null", "model": "string|null",
        "attributes": ["clothing or role"], "action":
        "enter|exit|parked|stationary|moving|run|tamper|climb|drop|pickup|loading|alight|active|null",
        "zone": "main_gate|driveway|garage|parking|house|warehouse|back_fence|perimeter_east|null",
        "count": 1,
    }],
    "flags": {"gate": "open|closed|null", "unattended": "bool"},
}


def llm_parse(text: str, default_zone: str | None, client, model: str) -> tuple[list[Detection], dict]:
    """Structured-output extraction with an LLM. Falls back to the rule
    parser if the response does not validate."""
    prompt = (
        "Extract security-relevant objects from this drone camera caption. "
        f"Return only JSON shaped like {json.dumps(LLM_SCHEMA_HINT)}.\n"
        f"Caption: {text}\nDrone is over zone: {default_zone}"
    )
    try:
        resp = client.chat.completions.create(
            model=model, temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )
        data = json.loads(resp.choices[0].message.content)
        dets = []
        for d in data.get("detections", []):
            if d.get("cls") not in WORD_TO_CLASS.values():
                continue
            dets.append(Detection(
                cls=d["cls"], color=d.get("color"), make=(d.get("make") or None),
                model=(d.get("model") or None), attributes=d.get("attributes") or [],
                action=d.get("action"), zone=d.get("zone") or default_zone,
                count=int(d.get("count") or 1)))
        return dets, {k: v for k, v in (data.get("flags") or {}).items() if v}
    except Exception:
        return parse_caption(text, default_zone)
