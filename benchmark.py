"""Scale check: process N synthetic frames and time the index queries.

    python benchmark.py 100000
"""
import sys
import time

from agent.agent import SecurityAgent
from agent.simulator import random_frames


def main(n: int = 100_000) -> dict:
    frames = random_frames(n)
    agent = SecurityAgent(index_path=":memory:")
    t0 = time.perf_counter()
    for f in frames:
        agent.process(f)
    agent.index.commit()
    secs = time.perf_counter() - t0

    def timed(fn, reps=20):
        t = time.perf_counter()
        for _ in range(reps):
            rows = fn()
        return (time.perf_counter() - t) / reps * 1000, len(rows)

    q = {
        "all truck events": timed(lambda: agent.index.events_for("truck", limit=100000)),
        "frames in a 10-min window": timed(lambda: agent.index.frames_between(36000, 36600)),
        "red vehicles at the garage": timed(lambda: agent.index.events_for("vehicle", zone="garage", color="red", limit=100000)),
        "full-text 'jacket'": timed(lambda: agent.index.search_text("jacket", limit=100000)),
    }
    out = {"frames": n, "seconds": round(secs, 2), "frames_per_sec": round(n / secs),
           "entities": len(agent.memory.entities), "alerts": len(agent.alerts),
           "queries_ms": {k: (round(v[0], 2), v[1]) for k, v in q.items()}}
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    for k, v in main(n).items():
        print(f"{k}: {v}")
