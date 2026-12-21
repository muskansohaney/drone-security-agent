"""Simulated drone feed: one day of patrols over a fixed property.

Each frame pairs a text description (standing in for a vision model's
caption) with telemetry. The day is scripted so it exercises every rule,
and `random_frames` produces large synthetic streams for scale tests.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field, asdict

from .config import ZONES

DATE = "2026-12-18"


@dataclass
class Telemetry:
    x: float
    y: float
    altitude: float
    battery: float
    wind_mps: float
    heading: float = 0.0
    zone: str = "dock"


@dataclass
class Frame:
    frame_id: int
    t: int                      # seconds since midnight
    description: str
    telemetry: Telemetry
    meta: dict = field(default_factory=dict)

    @property
    def clock(self) -> str:
        return sec_to_clock(self.t)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["clock"] = self.clock
        return d


def clock_to_sec(s: str) -> int:
    parts = [int(p) for p in s.strip().split(":")]
    while len(parts) < 3:
        parts.append(0)
    h, m, sec = parts[:3]
    return h * 3600 + m * 60 + sec


def sec_to_clock(t: int) -> str:
    t = int(t) % 86400
    return f"{t // 3600:02d}:{(t % 3600) // 60:02d}"


# (time, zone the drone is over, caption, telemetry overrides)
SCRIPT = [
    # Night patrol: a loiterer at the main gate
    ("00:00", "dock", "Drone launched from dock for scheduled night patrol, property dark", {}),
    ("00:01", "main_gate", "Person in dark hoodie standing near main gate", {}),
    ("00:02", "main_gate", "Same person in dark hoodie still standing near main gate, looking around", {}),
    ("00:03", "main_gate", "Person in dark hoodie at main gate, trying the gate lock", {}),
    ("00:04", "main_gate", "Person in dark hoodie lingering at main gate", {}),
    ("00:05", "main_gate", "Person in dark hoodie walking away from main gate toward the east perimeter", {}),
    ("00:06", "perimeter_east", "Person in dark hoodie walking along the east perimeter fence", {}),
    ("00:07", "perimeter_east", "East perimeter clear, no one visible", {}),
    ("00:08", "driveway", "Driveway clear, no people or vehicles", {}),
    ("00:09", "garage", "Garage door closed, no activity", {}),
    ("00:10", "dock", "Drone returning to dock", {}),
    # Motion trigger: someone comes over the back fence
    ("02:28", "dock", "Drone launched on motion trigger from back fence sensor", {}),
    ("02:29", "back_fence", "Person climbing over the back fence", {}),
    ("02:30", "back_fence", "Person in dark hoodie crouching near back fence inside the property", {}),
    ("02:31", "warehouse", "Person in dark hoodie walking toward warehouse door", {}),
    ("02:32", "warehouse", "Person in dark hoodie trying the warehouse door handle", {}),
    ("02:33", "warehouse", "Person in dark hoodie running toward the back fence", {}),
    ("02:34", "back_fence", "Back fence clear, person no longer visible", {}),
    ("02:35", "dock", "Drone returning to dock", {}),
    # Morning routine
    ("07:00", "dock", "Drone launched for morning patrol", {}),
    ("07:01", "main_gate", "Security guard in uniform opening the main gate", {}),
    ("07:02", "driveway", "Security guard in uniform walking on the driveway", {}),
    ("07:03", "parking", "White Honda City parked in parking lot", {}),
    ("07:04", "garage", "Garage clear, no activity", {}),
    ("07:05", "dock", "Drone returning to dock", {}),
    ("09:30", "main_gate", "White Honda City leaving through main gate", {}),
    # First visit of the blue F150
    ("10:10", "dock", "Drone launched for mid-morning patrol", {}),
    ("10:11", "main_gate", "Blue Ford F150 pickup entering through main gate", {}),
    ("10:12", "driveway", "Blue Ford F150 pickup driving up the driveway", {}),
    ("10:13", "garage", "Blue Ford F150 parked at garage, one man in grey jacket getting out", {}),
    ("10:14", "garage", "Man in grey jacket walking around the garage, looking into the windows", {}),
    ("10:15", "garage", "Blue truck still parked at garage", {}),
    ("10:16", "main_gate", "Blue Ford F150 leaving through main gate", {}),
    ("10:17", "dock", "Drone returning to dock", {}),
    # Second visit of the same truck
    ("11:58", "main_gate", "Blue Ford F150 entering through main gate", {}),
    ("12:00", "garage", "Blue Ford F150 spotted at garage", {}),
    ("12:03", "garage", "Man in grey jacket loading boxes into blue truck at garage", {}),
    ("12:06", "main_gate", "Blue Ford F150 leaving through main gate", {}),
    # Delivery and an unattended package
    ("12:30", "main_gate", "Yellow DHL delivery van stopping at main gate", {}),
    ("12:31", "main_gate", "Courier dropping a package next to main gate", {}),
    ("12:32", "main_gate", "Yellow DHL delivery van leaving", {}),
    ("13:15", "main_gate", "Package still lying next to main gate", {}),
    ("13:20", "main_gate", "Security guard in uniform picks up the package at main gate", {}),
    # Afternoon: weather and battery safety
    ("15:00", "dock", "Drone launched for afternoon patrol", {"wind_mps": 9.5}),
    ("15:02", "driveway", "Dog crossing the driveway", {"wind_mps": 11.0}),
    ("15:03", "back_fence", "Strong wind, trees swaying near back fence, no people", {"wind_mps": 13.4}),
    ("15:04", "perimeter_east", "Drone pushed east by gusts beyond the perimeter, open field below", {"wind_mps": 14.1, "x": 165, "y": 62}),
    ("15:05", "perimeter_east", "East perimeter clear", {"wind_mps": 12.8, "battery": 23}),
    ("15:06", "dock", "Drone returning to dock early", {"wind_mps": 10.2, "battery": 21}),
    # Evening
    ("18:05", "main_gate", "White Honda City entering through main gate", {}),
    ("18:06", "parking", "White Honda City parked in parking lot, two people walking to the house", {}),
    ("18:30", "main_gate", "Main gate left open, no one nearby", {}),
    ("18:35", "main_gate", "Main gate still open, no one nearby", {}),
    ("18:42", "main_gate", "Main gate still open, no one nearby", {}),
    ("18:45", "main_gate", "Security guard in uniform closing the main gate", {}),
    # Night: a safety hazard and an after-hours visitor
    ("21:40", "dock", "Drone launched for evening patrol", {}),
    ("21:42", "warehouse", "Thin smoke coming from the warehouse exhaust vent", {}),
    ("21:43", "warehouse", "Smoke still rising from warehouse vent, no people nearby", {}),
    ("21:45", "dock", "Drone returning to dock", {}),
    ("23:50", "main_gate", "Red motorcycle stopping outside main gate with its lights off", {}),
    ("23:51", "main_gate", "Two people on red motorcycle, one person getting off near main gate", {}),
    ("23:53", "main_gate", "Red motorcycle leaving, both people gone", {}),
]


def _telemetry_for(zone: str, t: int, overrides: dict, battery: float) -> Telemetry:
    z = ZONES.get(zone, ZONES["dock"])
    rnd = random.Random(t)
    x = overrides.get("x", z["x"] + rnd.uniform(-2, 2))
    y = overrides.get("y", z["y"] + rnd.uniform(-2, 2))
    alt = 0.0 if zone == "dock" else overrides.get("altitude", 35 + rnd.uniform(-3, 3))
    return Telemetry(
        x=round(x, 1), y=round(y, 1), altitude=round(alt, 1),
        battery=overrides.get("battery", round(battery, 1)),
        wind_mps=overrides.get("wind_mps", round(3 + rnd.uniform(0, 2.5), 1)),
        heading=round(math.degrees(math.atan2(x, y)) % 360, 0),
        zone=zone,
    )


def scripted_day() -> list[Frame]:
    """The scripted day, with battery draining in flight and recharging on the dock."""
    frames, battery, last_t = [], 100.0, 0
    for i, (clock, zone, text, ov) in enumerate(SCRIPT, start=1):
        t = clock_to_sec(clock)
        gap_min = (t - last_t) / 60
        if zone == "dock" and "launched" in text.lower():
            battery = min(100.0, battery + gap_min * 1.5)   # charged while docked
        elif zone != "dock":
            battery -= 1.2 * max(1, min(gap_min, 3))
        frames.append(Frame(i, t, text, _telemetry_for(zone, t, ov, battery)))
        last_t = t
    return frames


# ---------- free-text input from the dashboard ----------
_FRAME_RE = re.compile(r"^\s*frame\s*(\d+)\s*[:\-]\s*(.+)$", re.I)
_TELEM_RE = re.compile(r"time\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*,?\s*(?:location\s*:\s*(.+))?", re.I)
_PIPE_RE = re.compile(r"^\s*(\d{1,2}:\d{2})\s*\|\s*([^|]+)\|\s*(.+)$")


def parse_custom_feed(text: str) -> list[Frame]:
    """Accepts the assignment's own format:

        Frame 1: blue truck at gate
        Time 00:01, location: gate

    or one line per frame: `00:01 | gate | blue truck at gate`.
    """
    from .perception import zone_from_text

    frames: list[Frame] = []
    pending: dict | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _PIPE_RE.match(line)
        if m:
            t = clock_to_sec(m.group(1))
            zone = zone_from_text(m.group(2)) or "dock"
            frames.append(Frame(len(frames) + 1, t, m.group(3).strip(), _telemetry_for(zone, t, {}, 80)))
            continue
        m = _FRAME_RE.match(line)
        if m:
            pending = {"id": int(m.group(1)), "desc": m.group(2).strip()}
            continue
        m = _TELEM_RE.search(line)
        if m and pending is not None:
            t = clock_to_sec(m.group(1))
            zone = zone_from_text(m.group(2) or "") or zone_from_text(pending["desc"]) or "dock"
            frames.append(Frame(len(frames) + 1, t, pending["desc"], _telemetry_for(zone, t, {}, 80)))
            pending = None
    if pending is not None:   # frame with no telemetry line
        t = frames[-1].t + 60 if frames else 0
        zone = zone_from_text(pending["desc"]) or "dock"
        frames.append(Frame(len(frames) + 1, t, pending["desc"], _telemetry_for(zone, t, {}, 80)))
    return frames


# ---------- synthetic load for scale tests ----------
_COLORS = ["red", "blue", "white", "black", "silver", "grey"]
_VEHICLES = ["Toyota Innova", "Tata Nexon", "Ford F150 pickup", "Honda City", "Maruti Swift", "delivery van"]
_ZONES = ["main gate", "driveway", "garage", "parking lot", "warehouse"]
_TEMPLATES = [
    "{c} {v} entering through main gate",
    "{c} {v} parked at {z}",
    "{c} {v} leaving through main gate",
    "Person in {c} jacket walking near {z}",
    "Person in {c} jacket standing at {z}",
    "{z} clear, no activity",
]


def random_frames(n: int, seed: int = 7, start_t: int = 0, step: int = 2) -> list[Frame]:
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        z = rnd.choice(_ZONES)
        text = rnd.choice(_TEMPLATES).format(c=rnd.choice(_COLORS), v=rnd.choice(_VEHICLES), z=z).capitalize()
        zone = z.replace(" lot", "").replace(" ", "_")
        t = start_t + i * step
        out.append(Frame(i + 1, t, text, _telemetry_for(zone if zone in ZONES else "driveway", t, {}, 80)))
    return out
