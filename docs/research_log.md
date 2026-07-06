# Research Log

Local append-only log of every pipeline run.
**File:** `docs/research_log.jsonl` (created automatically on first run)

---

## Purpose

Every call to `POST /diagnose` and every event processed by the replay
simulator writes one JSON line here. This file is the empirical record of
the prototype — it lets you reconstruct what the system diagnosed, and why,
for any past run.

## Format

One JSON object per line (JSONL). Each entry has these fields:

| Field | Type | Description |
|---|---|---|
| `timestamp` | string | ISO-8601 UTC time of the run |
| `source` | string | `"api"` or `"replay"` |
| `input.a` | string | First operand (e.g. `"3/4"`) |
| `input.b` | string | Second operand (e.g. `"2/5"`) |
| `input.answer` | string | Student's answer (e.g. `"5/9"`) |
| `signals` | list[str] | Detected signal ids |
| `evidence_vector` | object | `{ signal_id: weight }` |
| `belief_vector` | object | `{ misconception_id: normalised_score }` |
| `top_misconception` | string\|null | Dominant misconception, or `null` |
| `policy` | string | Policy id (e.g. `"CONCEPT_REMINDER"`) |
| `explanation` | list[str] | Plain-English evidence descriptions |

## Example entry

```json
{
  "timestamp": "2026-07-06T11:00:00+00:00",
  "source": "api",
  "input": {"a": "3/4", "b": "2/5", "answer": "5/9"},
  "signals": ["NUMERATORS_SUMMED", "DENOMINATORS_SUMMED"],
  "evidence_vector": {"NUMERATOR_DENOMINATOR_ADDITION": 1.0},
  "belief_vector": {"NUMERATOR_DENOMINATOR_ADDITION": 1.0},
  "top_misconception": "NUMERATOR_DENOMINATOR_ADDITION",
  "policy": "CONCEPT_REMINDER",
  "explanation": [
    "Student numerator equals the sum of both numerators...",
    "Student denominator equals the sum of both denominators..."
  ]
}
```

## Querying the log

```bash
# Count total entries
wc -l docs/research_log.jsonl

# Show all entries where misconception was detected
grep '"top_misconception": "NUMERATOR' docs/research_log.jsonl

# Pretty-print the last entry
tail -1 docs/research_log.jsonl | python3 -m json.tool

# Count api vs replay sources
grep -o '"source": "[^"]*"' docs/research_log.jsonl | sort | uniq -c
```
