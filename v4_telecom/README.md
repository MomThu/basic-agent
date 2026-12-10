# v4: real data (OpenRCA Telecom), dynamic prompt, non-parametric detector

v3 adapted to real data from the [OpenRCA](https://github.com/microsoft/OpenRCA) benchmark. Nothing in the
code or the prompt is written for one dataset. Column names, candidate components, reasons and KPI names are
all read from the data, so the same script is meant to run on Telecom, Bank or Market.

## Data
`data/Telecom/` (about 17 GB, git-ignored), from OpenRCA:
- `query.csv`: 51 queries (task_1 … task_7). Each task asks for some of: time, component, reason.
- `record.csv`: the ground truth.
- `telemetry/<YYYY_MM_DD>/metric/*.csv`: metrics, in long format (`cmdb_id, name, value, timestamp`) or wide format.

To try the agent without the full data, use [`data_sample/`](data_sample/README.md): one day (April 11, 2020), 6 queries, about 40 MB.

Scoring uses the official `OpenRCA/main/evaluate.py`. The time must be within 1 minute, and only the asked
fields are scored. The OpenRCA repo must be cloned next to this project (`../OpenRCA`).

## How it works
**Data loading**
- Column roles (time / entity / kpi / value) are detected from a short list of common names (`ROLE_HINTS`).
  This is the only place column names appear.
- Long and wide files are merged into one long table per day.
- Each query only sees its own time window.

**Tools**
| Tool | What it returns |
|---|---|
| `detect_changes()` | anomalous entities, grouped by level (`os_#`, `docker_#`, `db_#` …) and ranked within each level |
| `query_data(question)` | coder LLM writes pandas code. Its prompt (schema, columns, sample rows) is built from the data |

**`detect_changes`: non-parametric detector** (no thresholds tuned on Telecom)
- Baseline: the same KPI over the whole day.
- Score: empirical p-value of the window's extreme against block maxima of historical windows of the same
  length, on several scales (1, 2, 4, 8 samples), up and down, with Bonferroni correction.
- Start minute: walk back while the KPI is still past the midpoint between its normal level and its fault level.
- Per entity: p-values of its KPIs are combined with the harmonic mean p-value.
- Ranking: within each level. Levels are ordered by how much the top entity stands out from the rest of its level.

**Prompt: 4 layers**, built by `build_prompt`:
1. CORE: fixed instructions on how to diagnose.
2. Card: dataset-specific facts (possible reasons and components), read from OpenRCA's `basic_prompt_<DATASET>.py` or from `record.csv`.
3. Profile: what this query's data looks like (entities and KPIs, compacted by name pattern).
4. Task: only the fields this query asks for.

`check_answer` rejects answers with names outside the candidate lists. The agent is asked once to double-check
before its answer is accepted.

## Run
```bash
cd <project root>
nohup python3 v4_telecom/mini-agent-4.py data/Telecom 15 > v4_telecom/run_telecom_15.out 2>&1 &
```
Arguments: `[data_dir] [start] [end]`.
- `data_dir` is a path relative to the project root.
- It runs rows `start … end-1`. If you leave out `end`, it runs 12 rows.
- Rows already in `result_telecom.csv` (column `query_row`) are skipped, so a run stopped by the quota can be resumed with the
  same command.

**Quota** (Gemini free tier): 15 requests/minute and 500 requests/day. One query uses about 25–35 requests, so
about 12 queries fit in one day. On a per-minute 429 the script waits and retries. On a per-day 429 it stops.

## Files
| File | Content |
|---|---|
| `mini-agent-4.py` | the agent |
| `result_telecom.csv` | `row_id` (0, 1, 2 … in saving order), `query_row` (row in `query.csv`), `task_index`, `prediction`, `score` |
| `log_telecom.txt` | every step of every run, separated by `##### RUN …` lines |
| `run_telecom_*.out` | console output: prediction, truth and score per query |

## Results so far (12 queries)
Each query asks for only some fields, so each field is counted over the queries that ask for it.

| component | reason | time ≤1 min | time ≤5 min | all asked fields correct (≤1 min) |
|---|---|---|---|---|
| 2/5 | 5/6 | 2/10 | 5/10 | **3/12** |

The official OpenRCA score, which gives partial credit for each correct field, is 4.33/12.

Main weakness: in 5 of the 8 wrong times, the agent answered the start of the query window. This suggests it
falls back to the window start when it cannot find the fault onset. Choosing the right level (os / docker / db)
is the other weak point.
