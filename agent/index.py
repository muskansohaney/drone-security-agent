"""Frame-by-frame index in SQLite.

Three access paths, each backed by a real index:
  * time      -> B-tree on frames.t
  * object    -> detections table (class, colour, make, model, entity) with
                 composite indexes, so "all truck events" is an index scan
  * free text -> FTS5 full-text index over captions ("hoodie", "smoke")
SQLite keeps the prototype to one file; the schema maps one-to-one onto
Postgres/TimescaleDB when it needs to scale (see the report).
"""
from __future__ import annotations

import json
import sqlite3

from .simulator import clock_to_sec, sec_to_clock

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    frame_id INTEGER PRIMARY KEY, t INTEGER NOT NULL, clock TEXT, zone TEXT,
    x REAL, y REAL, altitude REAL, battery REAL, wind REAL, description TEXT
);
CREATE INDEX IF NOT EXISTS idx_frames_t ON frames(t);
CREATE INDEX IF NOT EXISTS idx_frames_zone_t ON frames(zone, t);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER, t INTEGER,
    cls TEXT, color TEXT, make TEXT, model TEXT, attributes TEXT,
    action TEXT, zone TEXT, count INTEGER, entity_id TEXT, label TEXT
);
CREATE INDEX IF NOT EXISTS idx_det_cls_t ON detections(cls, t);
CREATE INDEX IF NOT EXISTS idx_det_entity ON detections(entity_id, t);
CREATE INDEX IF NOT EXISTS idx_det_zone_t ON detections(zone, t);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id INTEGER PRIMARY KEY, t INTEGER, rule TEXT, category TEXT, severity TEXT,
    message TEXT, recommendation TEXT, zone TEXT, entity_id TEXT, frame_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_alerts_t ON alerts(t);

CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(description, content='frames', content_rowid='frame_id');
"""

CLASS_SYNONYMS = {
    "trucks": "truck", "pickup": "truck", "pickups": "truck", "lorry": "truck",
    "cars": "car", "vehicles": "vehicle", "vans": "van", "people": "person", "persons": "person",
    "man": "person", "men": "person", "woman": "person", "intruder": "person",
    "motorcycles": "motorcycle", "bike": "motorcycle", "bikes": "motorcycle",
    "packages": "package", "parcel": "package", "dogs": "dog", "animals": "animal",
    "fire": "hazard", "smoke": "hazard",
}
VEHICLES = ("truck", "car", "van", "motorcycle")


class FrameIndex:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ---------- writes ----------
    def add_frame(self, frame, resolved) -> None:
        tel = frame.telemetry
        self.db.execute(
            "INSERT OR REPLACE INTO frames VALUES (?,?,?,?,?,?,?,?,?,?)",
            (frame.frame_id, frame.t, frame.clock, tel.zone, tel.x, tel.y,
             tel.altitude, tel.battery, tel.wind_mps, frame.description))
        self.db.execute("INSERT INTO frames_fts(rowid, description) VALUES (?,?)",
                        (frame.frame_id, frame.description))
        self.db.executemany(
            "INSERT INTO detections (frame_id,t,cls,color,make,model,attributes,action,zone,count,entity_id,label)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [(frame.frame_id, frame.t, d.cls, d.color, d.make, d.model, json.dumps(sorted(d.attributes)),
              d.action, d.zone, d.count, e.entity_id, e.label()) for d, e, _ in resolved])

    def add_alerts(self, alerts) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(a.alert_id, a.t, a.rule, a.category, a.severity, a.message, a.recommendation,
              a.zone, a.entity_id, a.frame_id) for a in alerts])

    def commit(self) -> None:
        self.db.commit()

    # ---------- reads ----------
    @staticmethod
    def _t(v) -> int | None:
        if v is None or v == "":
            return None
        return v if isinstance(v, int) else clock_to_sec(str(v))

    def frames_between(self, start=None, end=None, zone: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM frames WHERE 1=1", []
        s, e = self._t(start), self._t(end)
        if s is not None:
            q += " AND t >= ?"; args.append(s)
        if e is not None:
            q += " AND t <= ?"; args.append(e)
        if zone:
            q += " AND zone = ?"; args.append(zone)
        return [dict(r) for r in self.db.execute(q + " ORDER BY t", args)]

    def events_for(self, obj: str | None = None, start=None, end=None, zone: str | None = None,
                   color: str | None = None, entity_id: str | None = None, limit: int = 500) -> list[dict]:
        """Detections joined with their frame. `obj` accepts a class ("truck"),
        a make/model ("F150", "Honda"), or "vehicle"."""
        q = ("SELECT d.*, f.clock, f.description FROM detections d JOIN frames f USING(frame_id) WHERE 1=1")
        args: list = []
        if obj:
            o = obj.lower().strip().replace("-", "")
            o = CLASS_SYNONYMS.get(o, o)
            if o == "vehicle":
                q += f" AND d.cls IN ({','.join('?' * len(VEHICLES))})"; args += VEHICLES
            elif o in ("dog", "cat", "cow"):
                q += " AND d.cls='animal' AND d.model=?"; args.append(o)
            else:
                q += " AND (d.cls=? OR lower(d.make)=? OR replace(lower(d.model),'-','')=?)"; args += [o, o, o]
        if color:
            q += " AND d.color=?"; args.append(color.lower())
        if entity_id:
            q += " AND d.entity_id=?"; args.append(entity_id)
        if zone:
            q += " AND d.zone=?"; args.append(zone)
        s, e = self._t(start), self._t(end)
        if s is not None:
            q += " AND d.t >= ?"; args.append(s)
        if e is not None:
            q += " AND d.t <= ?"; args.append(e)
        q += " ORDER BY d.t LIMIT ?"; args.append(limit)
        return [dict(r) for r in self.db.execute(q, args)]

    def search_text(self, text: str, limit: int = 100) -> list[dict]:
        terms = " OR ".join(w for w in text.replace('"', " ").split() if w.isalnum())
        if not terms:
            return []
        rows = self.db.execute(
            "SELECT f.* FROM frames_fts JOIN frames f ON f.frame_id = frames_fts.rowid "
            "WHERE frames_fts MATCH ? ORDER BY f.t LIMIT ?", (terms, limit))
        return [dict(r) for r in rows]

    def alerts(self, severity: str | None = None, start=None, end=None, zone=None) -> list[dict]:
        q, args = "SELECT * FROM alerts WHERE 1=1", []
        if severity:
            q += " AND severity=?"; args.append(severity.upper())
        if zone:
            q += " AND zone=?"; args.append(zone)
        s, e = self._t(start), self._t(end)
        if s is not None:
            q += " AND t >= ?"; args.append(s)
        if e is not None:
            q += " AND t <= ?"; args.append(e)
        rows = [dict(r) for r in self.db.execute(q + " ORDER BY t", args)]
        for r in rows:
            r["clock"] = sec_to_clock(r["t"])
        return rows

    def object_counts(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT cls, COUNT(DISTINCT entity_id) AS entities, COUNT(*) AS sightings "
            "FROM detections GROUP BY cls ORDER BY sightings DESC")
        return [dict(r) for r in rows]

    def explain(self, sql: str, args=()) -> list[str]:
        return [r[-1] for r in self.db.execute("EXPLAIN QUERY PLAN " + sql, args)]

    def stats(self) -> dict:
        one = lambda q: self.db.execute(q).fetchone()[0]
        return {"frames": one("SELECT COUNT(*) FROM frames"),
                "detections": one("SELECT COUNT(*) FROM detections"),
                "alerts": one("SELECT COUNT(*) FROM alerts")}
