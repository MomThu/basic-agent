# basic-agent: LLM agents for root cause analysis (RCA)

ReAct agents that find the root cause of a failure in a microservice system. Given monitoring data and a time
window, the agent answers with the **component** that caused the failure, the **reason** and the **time it
started**. The agents use Gemini (`gemini-3.5-flash-lite`, temperature 0) through its OpenAI-compatible API.

The project was built in steps: first on synthetic data, then on real data from the
[OpenRCA](https://github.com/microsoft/OpenRCA) benchmark. Each version has its own folder with its code, logs,
results and a README.

## Versions
| Version | Main idea | Data | Result (all asked fields correct) |
|---|---|---|---|
| [v0](v0/README.md) | single agent, tools return raw metrics | synthetic easy / hard | 15/15 / **8/15** |
| [v2](v2/README.md) | + coder LLM: `query_data` writes pandas code | synthetic hard | **3/11** (2 cases unanswered) |
| [v3](v3/README.md) | + fixed `detect_changes` tool (best mean split) | synthetic hard | **10/15** |
| [v4_telecom](v4_telecom/README.md) | real data, dynamic 4-layer prompt, non-parametric detector | OpenRCA Telecom | **3/12** (partial 4.33/12) |

A case counts as correct when every asked field is correct (time within 1 minute). The synthetic cases ask for
all three fields. Telecom queries ask for only some of them. The partial score in brackets is the official
OpenRCA score, which gives credit for each correct field.

What each step taught:
- **v0 → v2:** letting an LLM write the analysis code made results less stable, not better.
- **v2 → v3:** a fixed, deterministic detection tool fixed this. Component and reason were correct in every case.
- **v3 → v4:** real data needs the prompt and tools to read everything from the data (columns, components,
  reasons), and needs a detector without hand-tuned thresholds.

## Layout
```
basic-agent/
├── README.md
├── design.md            problem definition: user, input/output, scoring, architecture
├── make-data.py         synthetic easy data  -> data/       (python3 make-data.py)
├── make-data-hard.py    synthetic hard data  -> data_hard/
├── evaluate.py          compares two synthetic result files (python3 evaluate.py A.txt B.txt)
├── data_hard/           15 synthetic cases + truth.json, system.json, traps.json
├── data/Telecom/        OpenRCA Telecom data (not in git, ~17 GB)
├── v0/  v2/  v3/        synthetic-data agents
└── v4_telecom/          real-data agent
    └── data_sample/     one day of Telecom data (6 queries, ~40 MB), to run v4 without the full data
```
All scripts find their paths from their own location. Data and `.env` are read from the project root; logs and
results are written into the version's folder.

## Setup
```bash
pip install pandas numpy openai python-dotenv
echo "GEMINI_API_KEY=<your key>" > .env
```

For v4, you also need:
- the OpenRCA repo cloned next to this project (`../OpenRCA`), for its scoring function and dataset prompts;
- the Telecom data unpacked into `data/Telecom/`, or use the sample in `v4_telecom/data_sample/`.

## Run
```bash
python3 v3/mini-agent-3.py > v3/result_v3.txt                     # synthetic
python3 evaluate.py v0/result_hard_v0.txt v3/result_v3.txt         # compare two versions

nohup python3 v4_telecom/mini-agent-4.py data/Telecom 15 > v4_telecom/run_telecom_15.out 2>&1 &   # Telecom rows 15-26
python3 v4_telecom/mini-agent-4.py v4_telecom/data_sample/Telecom 0 6                              # Telecom sample, 6 queries
```
The Gemini free tier allows about 12 Telecom queries per day. See [v4_telecom/README.md](v4_telecom/README.md)
for the quota and how to resume a run.
