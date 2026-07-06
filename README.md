# Learning OS v0.1

A minimal research prototype to validate one educational hypothesis:

> Can a rule-based evidence engine reliably detect the **numerator+denominator addition misconception** in fraction problems?

---

## Hypothesis

When a student answers `3/4 + 2/5 = 5/9`, they are applying the misconception:

> "Add numerators together, add denominators together."

The system should detect this from the student's answer alone — without any AI model.

---

## Architecture (per phase)

| Phase | What it adds |
|-------|-------------|
| 1 | FastAPI server + static frontend |
| 2 | Curriculum YAML (knowledge node, misconception, weights) |
| 3 | Evidence Engine — maps student answer → evidence vector |
| 4 | Belief Engine — maintains + normalizes belief over misconceptions |
| 5 | Policy Engine — maps belief → instructional policy |
| 6 | Runtime Pipeline — wires all engines end-to-end |
| 7 | Diagnostic frontend UI |
| 8 | Replay Simulator — deterministic replay of event sequences |
| 9 | Pytest suite |
| 10 | Research log — automatic local file logging |

---

## Running locally

```bash
cd learning-os

# 1. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the server
uvicorn main:app --reload --port 8000
```

Then open: **http://localhost:8000**

Health check: **http://localhost:8000/health**

---

## Constraints

- Python 3.12+, FastAPI, PyYAML, pytest only.
- No database. No auth. No Docker. No AI APIs.
- Runs entirely on localhost.

---

## Phase completion log

- [x] **Phase 1** — Server initialized. Homepage served. `/health` returns `{"status": "ok"}`.
- [x] **Phase 2** — Curriculum YAML created. Knowledge node, misconception, evidence weights, policy, and exit condition defined.
- [x] **Phase 3** — Evidence Engine implemented (`engine/evidence.py`). Detects NUMERATORS_SUMMED and DENOMINATORS_SUMMED signals; returns weighted vector and plain-English explanation.
- [x] **Phase 4** — Belief Engine implemented (`engine/belief.py`). Accumulates evidence across observations, normalizes to [0,1], applies curriculum threshold before diagnosing.
- [x] **Phase 5** — Policy Engine implemented (`engine/policy.py`). Maps dominant misconception → `CONCEPT_REMINDER`; returns `NO_ACTION` when evidence is insufficient; raises on unknown misconception ids.
- [x] **Phase 6** — Runtime Pipeline implemented (`engine/runtime.py`). `POST /diagnose` endpoint wires Evidence → Belief → Policy and returns full JSON result.
- [x] **Phase 7** — Frontend implemented (`index.html`, `styles.css`, `app.js`). Single-page diagnostic UI with fraction inputs, animated belief bar, result card, and policy guidance.
- [x] **Phase 8** — Replay Simulator implemented (`simulator/replay.py`). Threads belief state across events; determinism verified (run twice, outputs identical). Prints belief bar and policy history per event.
- [x] **Phase 9** — pytest suite implemented (`tests/test_fraction.py`). 27 tests across 5 classes (A–E). All pass. Zero skipped.
- [x] **Phase 10** — Research Logging implemented (`logger.py`). Every `POST /diagnose` and every replay event appends one JSONL entry to `docs/research_log.jsonl`. All 27 tests still pass.
