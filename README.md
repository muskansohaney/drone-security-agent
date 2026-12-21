# Drone Security Analyst Agent

A prototype agent that watches a property through a docked drone. It reads simulated
video frames (text captions) and telemetry, tracks every object across the day, raises
security and safety alerts, indexes every frame, and answers follow-up questions.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py          # dashboard
pytest -q                     # 27 behaviour tests
python benchmark.py 100000    # scale check
```

## Layout
| File | What it does |
|---|---|
| `agent/simulator.py` | Scripted day of patrols (62 frames), custom-feed parser, synthetic load generator |
| `agent/perception.py` | Caption → objects with colour, make/model, clothing, action, zone (rule parser + optional LLM structured output) |
| `agent/memory.py` | Entity memory: resolves detections to V1/P1…, counts visits and entries, dwell time, links repeat subjects |
| `agent/rules.py` | Security and safety rules (thresholds in `config.py`), alert manager with cooldown and dedupe |
| `agent/index.py` | SQLite frame index: B-tree on time/class/entity, FTS5 on captions |
| `agent/qa.py` | Follow-up Q&A: LLM tool calling over the index, with an offline router fallback |
| `agent/agent.py` | Orchestrator: perceive → remember → log → alert → index; summary |
| `app.py` | Streamlit dashboard |

## Deploy (Streamlit Community Cloud, free)
1. Push this folder to a GitHub repository.
2. Go to share.streamlit.io, sign in with GitHub, click **Create app**, pick the repo, branch `main`, file `app.py`.
3. Optional, for LLM answers and the AI summary: in the app's **Settings → Secrets**, add
   `GROQ_API_KEY = "..."` (free key from console.groq.com). Without it, the app uses its offline router.
4. Share the app URL (set the app to public so anyone with the link can open it).
