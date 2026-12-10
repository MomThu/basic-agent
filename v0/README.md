# v0: single ReAct agent with fixed tools

The first baseline. One LLM (Gemini `gemini-3.5-flash-lite`, temperature 0) runs a ReAct loop. At each step it
replies with one JSON object `{"thought", "action", "args"}`. The loop stops when it answers with `final_answer`.

## Tools
| Tool | What it returns |
|---|---|
| `list_components()` | the services and which services each one calls (from `system.json`) |
| `get_metrics(component)` | every cpu / memory / latency value of one service, one line per minute |

The agent reads the raw numbers itself. There is no data-analysis helper. It gets at most 15 steps.

## Data
Synthetic microservice data: `frontend -> checkout -> payment`, `frontend -> catalog`, `checkout -> db`.
There are 15 cases (5 services x 3 reasons: CPU fault, memory fault, network delay).
- `data/`: easy data from `make-data.py` (1 hour per case). It is not stored in the repo; regenerate it with `python make-data.py`.
- `data_hard/`: harder data from `make-data-hard.py`. It has 6 hours per case, more noise, smaller faults,
  an unrelated deploy change and periodic spikes. This is the default `DATA_DIR`.

## Run
```bash
python3 v0/mini-agent-0.py > v0/result_hard_v0.txt
```
The loop in `__main__` runs `sorted(truth)[14:]`. Change the slice to choose which cases to run.
The step log is appended to `v0/log_hard_v0.txt`.

## Files
| File | Content |
|---|---|
| `mini-agent-0.py` | the agent |
| `result_v0.txt`, `log.txt` | run on the easy data |
| `result_hard_v0.txt`, `log_hard_v0.txt` | run on `data_hard` |

Each result line has the form `case_id {answer} {truth}`.

## Results
| Data | component | reason | time ≤1 min | time ≤5 min | all 3 correct (≤1 min) |
|---|---|---|---|---|---|
| easy | 15/15 | 15/15 | 15/15 | 15/15 | **15/15** |
| hard | 12/15 | 12/15 | 8/15 | 13/15 | **8/15** |

On the easy data, reading the raw numbers is enough. On the hard data (360 minutes x 5 services) there is too
much raw output, so the agent picks the wrong service or the wrong start minute.
