# JobPilot Evaluation Dataset (`data/eval/`)

Target size: **30–50 human-labeled job descriptions** weighted ~70% toward your primary targets (`sde_1`, `ml_engineer`, `ai_engineer`) and ~30% across `backend_engineer`, `data_engineer`, and `data_scientist`.

> **Important:** Never generate `expected_fit` or `expected_skills` using an LLM — labels must come from your own judgement so the benchmark is non-circular.

## JSONL Schema (`EvalJDItem`)

Each line in `jds.jsonl` is one JSON object:

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | `string` | Yes | Unique identifier (e.g. `"jd-006"`) |
| `target_role` | `string` | Yes | One of: `sde_1`, `ml_engineer`, `ai_engineer`, `backend_engineer`, `data_engineer`, `data_scientist` |
| `source` | `string` | Yes | Origin (`"synthetic"`, `"linkedin"`, `"careers_page"`, `"manual"`) |
| `jd_text` | `string` | Yes | Raw job description text (>= 20 chars) |
| `expected_fit` | `float` | Yes | Human ground-truth fit score (`0.0` to `100.0`) |
| `expected_skills` | `list[string]` | Yes | Ground-truth skills explicitly mentioned in the JD |
| `expected_project_chunks` | `list[string]` | No | Expected profile sections/employers that top-k retrieval should surface |
| `notes` | `string` | No | Optional labeling rationale |

## Adding & Validating JDs

```powershell
# Interactive helper (prompts for pasted JD + human labels, appends to data/eval/jds.jsonl):
uv run python -m eval.add_jd

# Validate dataset format & role balance:
uv run python -m eval.dataset data/eval/jds.jsonl
```
