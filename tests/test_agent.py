"""Behaviour tests for the Drone Security Analyst Agent.

Run: pytest -q
"""
import time
from types import SimpleNamespace

import pytest

from agent.agent import SecurityAgent
from agent.perception import parse_caption
from agent.qa import QAAgent
from agent.simulator import scripted_day, parse_custom_feed, random_frames


@pytest.fixture(scope="module")
def day():
    a = SecurityAgent()
    a.run(scripted_day())
    return a


def alerts_by(agent, rule):
    return [a for a in agent.alerts if a.rule == rule]


# ---------- perception ----------
def test_caption_with_make_model_colour():
    d, _ = parse_caption("Blue Ford F150 pickup entering through main gate")
    assert len(d) == 1
    assert (d[0].cls, d[0].color, d[0].make, d[0].model, d[0].action, d[0].zone) == \
        ("truck", "blue", "ford", "f150", "enter", "main_gate")


def test_negated_caption_has_no_detections():
    assert parse_caption("Driveway clear, no people or vehicles")[0] == []
    assert parse_caption("Back fence clear, person no longer visible")[0] == []


def test_multiple_objects_and_counts():
    d, _ = parse_caption("Two people on red motorcycle, one person getting off near main gate")
    classes = {x.cls: x for x in d}
    assert classes["person"].count == 2 and classes["motorcycle"].color == "red"


def test_action_carries_across_clause():
    d, _ = parse_caption("Person in dark hoodie at main gate, trying the gate lock")
    assert d[0].action == "tamper" and d[0].attributes == ["dark hoodie"]


# ---------- logging ----------
def test_truck_logged_correctly(day):
    msgs = [e.message for e in day.events]
    assert "Blue Ford F150 pickup spotted at Garage, 12:00" in msgs
    assert any(m.startswith("Blue Ford F150 pickup entered via Main Gate, 11:58") and "entry #2" in m for m in msgs)


def test_blue_truck_resolves_to_same_entity(day):
    trucks = [e for e in day.memory.entities.values() if e.cls == "truck"]
    assert len(trucks) == 1, "'Blue truck' and 'Blue Ford F150' should be one vehicle"
    assert trucks[0].entries == 2 and trucks[0].visits == 2


def test_known_entities_are_recognised(day):
    owner = [e for e in day.memory.entities.values() if e.known_label == "Owner's car"]
    guard = [e for e in day.memory.entities.values() if e.known_label == "Security guard"]
    assert len(owner) == 1 and len(guard) == 1


# ---------- alerts ----------
def test_alert_raised_at_midnight(day):
    first = day.alerts[0]
    assert first.clock == "00:01" and first.rule == "after_hours" and first.zone == "main_gate"


def test_loitering_alert_after_threshold(day):
    loit = alerts_by(day, "loitering")
    assert len(loit) == 1
    assert loit[0].clock == "00:04" and loit[0].severity == "CRITICAL"
    assert "since 00:01" in loit[0].message


def test_repeat_vehicle_alert(day):
    rep = alerts_by(day, "repeat_vehicle")
    assert len(rep) == 1 and "entered twice today (10:11, 11:58)" in rep[0].message


def test_same_person_returning_is_linked(day):
    rep = [a for a in alerts_by(day, "repeat_subject") if a.clock == "02:30"]
    assert rep and rep[0].severity == "CRITICAL" and "P1" in rep[0].message


def test_known_entities_never_alert(day):
    known = {e.entity_id for e in day.memory.entities.values() if e.known}
    assert not [a for a in day.alerts if a.entity_id in known]


def test_safety_alerts_from_telemetry(day):
    rules = {a.rule for a in day.alerts if a.category == "safety"}
    assert {"high_wind", "geofence", "low_battery", "hazard"} <= rules


def test_unattended_package_and_open_gate(day):
    assert alerts_by(day, "unattended_package")[0].clock == "13:15"
    assert alerts_by(day, "gate_open")[0].clock == "18:42"


def test_alert_cooldown_suppresses_duplicates(day):
    keys = [(a.rule, a.entity_id, a.zone) for a in day.alerts if a.rule == "loitering"]
    assert len(keys) == len(set(keys))


def test_daytime_visitor_is_not_after_hours(day):
    assert not [a for a in alerts_by(day, "after_hours") if "10:" in a.clock or "12:" in a.clock]


# ---------- index ----------
def test_index_query_by_object(day):
    rows = day.index.events_for("truck")
    assert len(rows) == 9 and all(r["cls"] == "truck" for r in rows)
    assert day.index.events_for("f150")[0]["clock"] == "10:11"


def test_index_query_by_time(day):
    rows = day.index.frames_between("00:00", "00:10")
    assert [r["clock"] for r in rows][:2] == ["00:00", "00:01"] and len(rows) == 11


def test_index_uses_indexes(day):
    plan = " ".join(day.index.explain("SELECT * FROM detections WHERE cls=? AND t>=?", ("truck", 0)))
    assert "USING INDEX" in plan


def test_full_text_search(day):
    assert len(day.index.search_text("hoodie")) == 10


# ---------- follow-up questions ----------
def test_qa_objects_in_video(day):
    r = QAAgent(day).ask("What objects were in the video?")
    assert "truck" in r["answer"] and "motorcycle" in r["answer"]


def test_qa_entity_history(day):
    r = QAAgent(day).ask("How many times did the blue F150 enter?")
    assert "twice" in r["answer"] and "10:11" in r["answer"]


def test_qa_llm_path_with_tool_calls(day):
    """The LLM path executes the tool the model asks for, then answers."""
    tool_call = SimpleNamespace(id="c1", function=SimpleNamespace(name="search_events", arguments='{"object": "truck"}'),
                                model_dump=lambda: {"id": "c1", "type": "function",
                                                    "function": {"name": "search_events", "arguments": '{"object": "truck"}'}})
    replies = iter([
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tool_call]))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="The truck came at 10:11 and 11:58.", tool_calls=None))]),
    ])
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: next(replies))))
    r = QAAgent(day, llm_client=fake).ask("When did the truck come?")
    assert r["mode"] == "llm" and r["tool_calls"][0]["tool"] == "search_events" and len(r["rows"]) == 9


def test_qa_falls_back_when_llm_fails(day):
    def boom(**kw):
        raise ConnectionError("offline")
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=boom)))
    r = QAAgent(day, llm_client=fake).ask("Show all truck events")
    assert r["mode"] == "offline" and "9 truck events" in r["answer"]


# ---------- dynamic input & scale ----------
def test_custom_feed_in_assignment_format():
    feed = "Frame 1: blue truck at gate\nTime 00:01, location: gate\nFrame 2: person loitering at gate\nTime 00:05, location: gate"
    frames = parse_custom_feed(feed)
    a = SecurityAgent()
    a.run(frames)
    assert [f.clock for f in frames] == ["00:01", "00:05"]
    assert any(x.rule == "after_hours" for x in a.alerts)


def test_summary_mentions_key_incidents(day):
    s = day.summary()
    assert "loitered" in s and "twice" in s and "smoke" in s


def test_throughput_10k_frames():
    a = SecurityAgent()
    frames = random_frames(10_000)
    t0 = time.perf_counter()
    a.run(frames)
    fps = len(frames) / (time.perf_counter() - t0)
    assert a.index.stats()["frames"] == 10_000
    assert fps > 1000, f"only {fps:.0f} frames/s"
