"""Property layout, known entities and alert thresholds.

Everything a property owner might want to tune lives here, so rules are
data, not code paths scattered through the agent.
"""

# Property zones in a local metric frame (metres, dock at origin).
ZONES = {
    "dock":           {"label": "Drone Dock",     "x": 0,   "y": 0},
    "main_gate":      {"label": "Main Gate",      "x": 0,   "y": 60},
    "driveway":       {"label": "Driveway",       "x": 0,   "y": 38},
    "garage":         {"label": "Garage",         "x": 28,  "y": 30},
    "parking":        {"label": "Parking Lot",    "x": -28, "y": 30},
    "house":          {"label": "House",          "x": -18, "y": 12},
    "warehouse":      {"label": "Warehouse",      "x": 40,  "y": 80},
    "back_fence":     {"label": "Back Fence",     "x": 0,   "y": 115},
    "perimeter_east": {"label": "East Perimeter", "x": 60,  "y": 60},
}

# Text aliases -> zone id. Longest aliases are matched first.
ZONE_ALIASES = {
    "main gate": "main_gate", "front gate": "main_gate", "gate": "main_gate",
    "driveway": "driveway",
    "garage": "garage",
    "parking lot": "parking", "parking": "parking",
    "front door": "house", "house": "house", "porch": "house",
    "warehouse": "warehouse", "loading bay": "warehouse",
    "back fence": "back_fence", "rear fence": "back_fence",
    "east perimeter": "perimeter_east", "perimeter fence": "perimeter_east",
    "perimeter": "perimeter_east",
    "dock": "dock",
}

# Zones where any person is a perimeter concern.
PERIMETER_ZONES = {"back_fence", "perimeter_east"}

# Entities the owner has whitelisted. Matching uses the same attribute
# logic as entity memory, so "white Honda City" matches the owner's car.
KNOWN_ENTITIES = [
    {"label": "Owner's car", "cls": "car", "color": "white", "make": "honda", "model": "city"},
    {"label": "Security guard", "cls": "person", "attributes": ["uniform"]},
]

RULES = {
    "after_hours": {"start": "22:00", "end": "06:00"},
    "loitering_min_seconds": 180,          # person stationary in one zone >= 3 min
    "repeat_vehicle_entries": 2,           # unknown vehicle entering >= 2 times a day
    "unattended_package_seconds": 1800,    # package still present after 30 min
    "gate_open_seconds": 600,              # gate open with nobody around >= 10 min
    "battery_low_pct": 25,
    "wind_max_mps": 12,
    "geofence_radius_m": 150,
    "min_safe_altitude_m": 15,
    "alert_cooldown_seconds": 600,         # suppress duplicate alerts for 10 min
    "person_match_window_seconds": 600,    # same-person continuity window
    "visit_gap_seconds": 1800,             # absence that starts a new visit
}

SEVERITY_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
