"""mini-agent-3 on the real OpenRCA Telecom dataset (data/Telecom).

Same ReAct design as mini-agent-3.py (LLM agent + fixed detect_changes tool + LLM coder for query_data),
adapted to the real data:
- one query = one row of data/Telecom/query.csv (a 30-minute window on one day)
- the metrics of that window (+30 min before it, as baseline) are loaded into DF in long format:
      time ("HH:MM", UTC+8), cmdb_id, kpi, value    (one value per entity, KPI and minute)
  from metric_container / metric_node / metric_service / metric_middleware.
  The trace file (about 1 GB per day) is not used.
- answers are scored with the official OpenRCA scoring (OpenRCA/main/evaluate.py)

Run:
    python mini-agent-3-telecom.py --start 0 --end 5     # rows 0..4 of query.csv
    python mini-agent-3-telecom.py --score-only          # only score the result file
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

load_dotenv()

# 1. model (Gemini, OpenAI-compatible endpoint)
client = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"         # LLM 1: the agent
CODER_MODEL = "gemini-3.5-flash-lite"   # LLM 2: writes pandas code for query_data

DATA_DIR = "data/Telecom"
RESULT_FILE = "result_telecom_v3.csv"
LOG_FILE = open("log_telecom_v3.txt", "a")
OPENRCA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "OpenRCA")

REASONS = ["CPU fault", "network delay", "network loss", "db connection limit", "db close"]
COMPONENTS = ([f"os_{i:03d}" for i in range(1, 23)] + [f"docker_{i:03d}" for i in range(1, 9)]
              + [f"db_{i:03d}" for i in range(1, 14)])
METRIC_FILES = ["metric_container", "metric_node", "metric_service", "metric_middleware"]
BASELINE_MIN = 30          # minutes of data loaded before the query window


def log(text):
    LOG_FILE.write(text + "\n")
    LOG_FILE.flush()


def chat(model, messages, tries=6):
    """Call the model and return the reply text. On 429 per minute: wait and retry."""
    for i in range(tries):
        try:
            return client.chat.completions.create(
                model=model, messages=messages, temperature=0).choices[0].message.content or ""
        except RateLimitError as e:
            body = json.dumps(e.body)
            log(f"RATE LIMIT (429): {body}")
            if "PerDay" in body or i == tries - 1:          # daily quota: waiting does not help
                print(body, file=sys.stderr)
                raise
            m = re.search(r'"retryDelay": "(\d+)s"', body)
            wait = int(m.group(1)) + 2 if m else 20
            print(f"  429, waiting {wait}s", file=sys.stderr)
            time.sleep(wait)
        except (InternalServerError, APIConnectionError, APITimeoutError) as e:   # 500/503 overloaded, network
            log(f"SERVER ERROR: {e}")
            if i == tries - 1:
                raise
            wait = 15 * (i + 1)
            print(f"  {type(e).__name__}, waiting {wait}s", file=sys.stderr)
            time.sleep(wait)


# 2. Data of the current query
DF = None             # long format: time, cmdb_id, kpi, value
QUERY = {}            # date, start, end of the current query
_DAY_CACHE = {}


def load_day(date):
    """All metric rows of one day, long format, time in UTC+8 'HH:MM', one value per minute."""
    if date in _DAY_CACHE:
        return _DAY_CACHE[date]
    folder = os.path.join(DATA_DIR, "telemetry", date.replace("-", "_"), "metric")
    parts = []
    for name in METRIC_FILES:
        d = pd.read_csv(os.path.join(folder, f"{name}.csv"), usecols=["name", "timestamp", "value", "cmdb_id"])
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    t = pd.to_datetime(d["timestamp"], unit="ms", utc=True).dt.tz_convert("Asia/Shanghai")
    d["minute"] = t.dt.hour * 60 + t.dt.minute
    d = (d.groupby(["minute", "cmdb_id", "name"], as_index=False)["value"].mean()
          .rename(columns={"name": "kpi"}))
    _DAY_CACHE.clear()                                  # keep only one day in memory
    _DAY_CACHE[date] = d
    return d


def parse_query(instruction):
    """'April 11, 2020, from 00:00 to 00:30' / 'between 02:00 and 02:30' -> date, start, end."""
    m = re.search(r"(\w+ \d+, \d{4}).*?(\d\d:\d\d) (?:to|and) (\d\d:\d\d)", instruction)
    date = datetime.strptime(m.group(1), "%B %d, %Y").strftime("%Y-%m-%d")
    return date, m.group(2), m.group(3)


def to_min(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def hhmm(minute):
    return f"{minute // 60:02d}:{minute % 60:02d}"


def load_query(instruction):
    global DF, QUERY
    date, start, end = parse_query(instruction)
    day = load_day(date)
    lo, hi = max(0, to_min(start) - BASELINE_MIN), to_min(end)
    d = day[(day["minute"] >= lo) & (day["minute"] <= hi)].copy()
    d["time"] = d["minute"].map(hhmm)
    DF = d[["time", "cmdb_id", "kpi", "value"]].sort_values(["time", "cmdb_id", "kpi"]).reset_index(drop=True)
    QUERY = {"date": date, "start": start, "end": end}


# 3. Tools
def list_components():
    return ("No call graph is available. Candidate root cause components:\n"
            "- node level (a host): os_001 ... os_022\n"
            "- pod level (a container): docker_001 ... docker_008\n"
            "- service level (a database, all its pods faulty): db_001 ... db_013\n"
            "redis_* entities are monitored but are never the root cause.\n"
            f"Data loaded: {DF['time'].min()} to {DF['time'].max()} on {QUERY['date']} "
            f"(the failure window is {QUERY['start']}-{QUERY['end']}; earlier minutes are the normal baseline). "
            f"{DF['cmdb_id'].nunique()} entities, {DF['kpi'].nunique()} KPIs.")


def anomalies(day, lo, hi, smooth=3):
    """For every candidate entity and KPI: compare the failure window [lo, hi) with the rest of the day.
    Values are smoothed with a 3-point rolling median (a single noisy minute disappears, a fault of
    several minutes stays). score = how far the window goes beyond the day's normal range:
        up:   (value - p50) / (p99 - p50)      down: (p50 - value) / (p50 - p01)
    score > 1 means outside the 1%-99% range of the day. start = first minute of the run above that
    range that contains the peak. KPIs that spike periodically all day get a large p99, so a low score."""
    rows = []
    day = day[day["cmdb_id"].str.match(r"(os|docker|db)_")]
    for (c, k), g in day.groupby(["cmdb_id", "kpi"], sort=False):
        g = g.sort_values("minute")
        mnt = g["minute"].to_numpy()
        sm = g["value"].rolling(smooth, center=True, min_periods=1).median().to_numpy(float)
        win = (mnt >= lo) & (mnt < hi)
        if win.sum() < 2 or (~win).sum() < 20:
            continue
        q01, q50, q99 = np.percentile(sm[~win], [1, 50, 99])
        eps = max(0.1 * abs(q50), 1e-9)          # floor: a tiny change on an almost constant KPI is not a big anomaly
        up, dn = (sm - q50) / max(q99 - q50, eps), (q50 - sm) / max(q50 - q01, eps)
        z = np.where(win, np.maximum(up, dn), -np.inf)
        p = int(np.argmax(z))
        if z[p] <= 1:
            continue
        side = up if up[p] >= dn[p] else dn
        s = p
        while s - 1 >= 0 and win[s - 1] and side[s - 1] > 1:
            s -= 1
        rows.append({"type": c.split("_")[0], "component": c, "kpi": k,
                     "direction": "up" if side is up else "down", "start": hhmm(int(mnt[s])),
                     "peak": hhmm(int(mnt[p])), "day_median": round(q50, 3), "peak_value": round(sm[p], 3),
                     "score": round(float(min(z[p], 999)), 1),
                     "minutes_out": int((np.where(win, side, 0) > 1).sum())})
    cols = ["type", "component", "kpi", "direction", "start", "peak", "day_median", "peak_value", "score", "minutes_out"]
    return pd.DataFrame(rows, columns=cols).sort_values("score", ascending=False)


def detect_changes(top_per_type=8):
    """Fixed algorithm (same every time): for each component type (os, docker, db) the most anomalous
    (component, KPI) pairs of the failure window compared with the rest of the day."""
    a = anomalies(load_day(QUERY["date"]), to_min(QUERY["start"]), to_min(QUERY["end"]))
    parts = []
    for typ, label in [("docker", "containers"), ("os", "hosts"), ("db", "databases")]:
        t = a[a["type"] == typ].head(top_per_type).drop(columns="type")
        parts.append(f"== {label} ({typ}_*) ==\n" + (t.to_string(index=False) if len(t) else "(no anomaly)"))
    return "\n".join(parts)


CODER_SYSTEM = """You write Python (pandas) code to answer a question about monitoring data of a telecom system.
A DataFrame named DF is already loaded. Its columns are exactly: "time", "cmdb_id", "kpi", "value" (long format).
- time: "HH:MM" string (UTC+8), one row per entity, KPI and minute, from {start} to {end}
- cmdb_id: entity, e.g. os_001..os_022 (hosts), docker_001..docker_008 (containers), db_001..db_013 (databases), redis_*
- kpi: metric name, e.g. container_cpu_used, CPU_util_pct, Sent_errors_packets, Sess_Connect, On_Off_State
Some KPI names: {kpis}
First rows of DF:
{head}
pandas is imported as pd and numpy as np.
Rules:
- Put the answer in a variable named result (a number, string, Series or small DataFrame of at most 30 rows).
- For times, use the values of the "time" column, never the row index.
- Always filter or group by cmdb_id AND kpi before diff, shift or mean.
- Do not print, plot, read or write files.
- Never return the raw rows. Return a summary of at most 30 rows.
Reply with only one Python code block."""


def query_data(question):
    """LLM 2 writes pandas code for the question; the code runs on DF; the agent gets the result table."""
    kpis = ", ".join(sorted(DF["kpi"].unique()))
    system = (CODER_SYSTEM.replace("{head}", DF.head(5).to_string(index=False)).replace("{kpis}", kpis)
              .replace("{start}", DF["time"].min()).replace("{end}", DF["time"].max()))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    error = ""
    for attempt in range(2):
        reply = chat(CODER_MODEL, messages)
        m = re.search(r"```(?:python)?\n(.*?)```", reply, re.S)
        code = m.group(1) if m else reply
        log(f"    [coder] code:\n{code.strip()}")
        try:
            env = {"DF": DF.copy(), "pd": pd, "np": np}
            exec(code, env)
            result = env["result"]
            if hasattr(result, "__len__") and not isinstance(result, str) and len(result) > 30:
                raise ValueError(f"result has {len(result)} rows; return a summary with at most 30 rows")
            text = result.to_string() if hasattr(result, "to_string") else str(result)
            return f"Result of the code for '{question}':\n{text[:3000]}"
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            log(f"    [coder] error: {error}")
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"The code failed with: {error}\n"
                          f"The columns of DF are exactly {list(DF.columns)}. Fix the code and reply with the code only."}]
    return f"The helper could not answer (code error: {error}). Ask in a simpler way."


TOOLS = {"list_components": list_components, "detect_changes": detect_changes, "query_data": query_data}


# 4. Prompt
SYSTEM = f"""You find the root cause of one failure in a telecom database system (hosts, containers, databases).
Possible reasons: {", ".join(REASONS)}.
Possible components: os_001..os_022 (host), docker_001..docker_008 (container), db_001..db_013 (database).

Tools:
- list_components(): the candidate components and the time range of the loaded data
- detect_changes(): for each component type (containers, hosts, databases) the most anomalous
  (component, KPI) pairs in the failure window, compared with the rest of the same day: when the anomaly
  starts, when it peaks, the day's median, the peak value, score (>1 = outside the day's 1%-99% range;
  higher = more abnormal) and how many minutes it stays out of range. Ranked separately per type, so
  compare the types yourself. Computed by a fixed function: use it first.
- query_data(question): ask any question about the metric data, in plain English.
  A helper writes and runs pandas code and returns the result table. Ask one clear question at a time.

How to diagnose:
1. Call list_components, then detect_changes.
2. A real fault is a clear anomaly on a candidate component that lasts several minutes. Huge scores on a
   KPI that is almost constant all day (tiny day range) can be noise; a KPI whose meaning fits a reason
   (e.g. container CPU, ping, packet errors, sessions) is stronger evidence. Check with query_data if unsure.
3. The root cause is the component whose anomaly starts first; other components react to it later.
4. The reason comes from the kind of KPI that is abnormal on that component (CPU usage -> CPU fault;
   network latency/ping -> network delay; lost/error packets -> network loss; database sessions or
   connections hitting a limit -> db connection limit; database down / not reachable -> db close).
5. The time is the minute the anomaly of the root cause starts.

Reply with ONE JSON object each turn:
{{"thought": "...", "action": "<tool name>", "args": {{...}}}}
When you know the answer (always give all three fields):
{{"thought": "...", "action": "final_answer", "args": {{"time": "HH:MM", "component": "...", "reason": "..."}}}}"""


def check_answer(args):
    """Plain-code format check. Returns an error message, or '' if the answer is valid."""
    errors = []
    if args.get("component") not in COMPONENTS:
        errors.append(f"component must be one of os_001..os_022, docker_001..docker_008, db_001..db_013")
    if args.get("reason") not in REASONS:
        errors.append(f"reason must be exactly one of {REASONS}")
    if not re.fullmatch(r"\d\d:\d\d(:\d\d)?", str(args.get("time", "")).strip()[-8:].strip()):
        errors.append("time must be HH:MM")
    return "; ".join(errors)


def run(question, max_steps=20):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    reviewed = False
    for step in range(max_steps):
        if step == max_steps - 1:
            messages.append({"role": "user", "content": "Last step: reply with final_answer now."})
        reply = chat(MODEL, messages)
        messages.append({"role": "assistant", "content": reply})
        log(f"--- step {step}\n{reply}")
        try:
            act, _ = json.JSONDecoder().raw_decode(reply[reply.index("{"):])
            name, args = act["action"], act.get("args", {})
        except Exception as e:
            note = f"Invalid format ({e}). Reply with ONE JSON object only."
            log(f"Note: {note}")
            messages.append({"role": "user", "content": note})
            continue

        if name == "final_answer":
            err = check_answer(args)
            if err and step < max_steps - 1:
                messages.append({"role": "user", "content": f"Invalid answer: {err}. Give final_answer again."})
                log(f"Note: {err}")
                continue
            if not reviewed and step < max_steps - 2:
                reviewed = True
                messages.append({"role": "user", "content":
                    f"Before you answer: is there another candidate component whose real anomaly starts "
                    f"before {args.get('time')}? Does the KPI really match the reason '{args.get('reason')}'? "
                    "Check if needed, then give final_answer again."})
                continue
            return args
        if name not in TOOLS:
            obs = f"Unknown tool {name}. Use one of {list(TOOLS)}."
        else:
            try:
                obs = TOOLS[name](**args)
            except Exception as e:
                obs = f"Tool error: {e}"
        log(f"Observation: {obs}")
        messages.append({"role": "user", "content": f"Observation: {obs}"})
    return {"error": "no answer within the step limit"}


def to_prediction(args):
    """Answer dict -> OpenRCA prediction string (keys in the order the official scorer expects)."""
    if "error" in args:
        return "{}"
    t = str(args.get("time", "")).strip()
    m = re.search(r"(\d\d:\d\d)(:\d\d)?$", t)
    dt = f"{QUERY['date']} {m.group(1)}:00" if m else ""
    return json.dumps({"root cause occurrence datetime": dt, "root cause component": args.get("component", ""),
                       "root cause reason": args.get("reason", "")}, indent=4)


# 5. Scoring with the official OpenRCA function
def score_file():
    sys.path.insert(0, os.path.join(OPENRCA_DIR, "main"))
    from evaluate import evaluate                        # OpenRCA/main/evaluate.py
    q = pd.read_csv(os.path.join(DATA_DIR, "query.csv"))
    r = pd.read_csv(RESULT_FILE).drop_duplicates("row_id", keep="last").set_index("row_id")
    rows = []
    for i in r.index:
        passed, failed, s = evaluate(r.loc[i, "prediction"], q.loc[i, "scoring_points"])
        rows.append({"row_id": i, "task": q.loc[i, "task_index"], "score": s, "failed": failed})
    df = pd.DataFrame(rows)
    df["level"] = df["task"].map(lambda x: "easy" if int(x.split("_")[1]) <= 3
                                 else "middle" if int(x.split("_")[1]) <= 6 else "hard")
    print(df.to_string(index=False))
    print(f"\n{len(df)} queries scored")
    for lvl, g in list(df.groupby("level")) + [("all", df)]:
        print(f"{lvl:<7} strict {(g.score == 1).mean():6.1%}  partial {g.score.mean():6.1%}  (n={len(g)})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--score-only", action="store_true")
    a = p.parse_args()
    if not a.score_only:
        q = pd.read_csv(os.path.join(DATA_DIR, "query.csv"))
        for i in range(a.start, a.end if a.end is not None else len(q)):
            row = q.loc[i]
            log(f"=== row {i} {row.task_index} ===\n{row.instruction}")
            load_query(row.instruction)
            try:
                ans = run(row.instruction)
            except (InternalServerError, APIConnectionError) as e:   # skipped, not saved: rerun it later
                print(i, row.task_index, f"SKIPPED ({type(e).__name__})", flush=True)
                log(f"SKIPPED row {i}: {e}")
                continue
            pred = to_prediction(ans)
            print(i, row.task_index, ans, "| truth:", row.scoring_points.strip().replace("\n", " | "), flush=True)
            pd.DataFrame([{"row_id": i, "task_index": row.task_index, "prediction": pred}]).to_csv(
                RESULT_FILE, mode="a", header=not os.path.exists(RESULT_FILE), index=False)
    if os.path.exists(RESULT_FILE):
        score_file()
