# The system: which services exist, and who calls whom? (Draw it as arrows, e.g. frontend -> checkout.)
# Normal behaviour: what are the normal CPU, memory and latency levels per service? Add a little random noise, because real data is never flat.
# Faults: for each reason (high CPU, high memory, network delay), what changes in the data? Which metric goes up, and on which service?
# Propagation: when a service is slow, what happens to its callers, and how many minutes later?
# Traps: what will make the agent’s job hard? At least two. (Hint: one is about symptoms, one is about noise.)
# Ground truth: for each case, what exactly do you store as the answer? It must use the same format as your output in question 3.
# How many cases, and how do you make sure every component and every reason appears?

import json
import os
import re
import sys

import pandas as pd
import numpy as np

import glob
import importlib.util
import inspect
import time
from datetime import datetime

from openai import OpenAI, RateLimitError, InternalServerError

from dotenv import load_dotenv
load_dotenv()

# 1. model (Gemini, OpenAI-compatible endpoint)
client = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"         # LLM 1: the agent
CODER_MODEL = "gemini-3.5-flash-lite"   # LLM 2: writes pandas code for query_data

LOG_FILE = None   # log_<dataset>.txt, opened at the first log() call

def log(text):
    global LOG_FILE
    if LOG_FILE is None:
        LOG_FILE = open(f"log_{DATASET.lower()}.txt", "a")
    LOG_FILE.write(text + "\n")
    LOG_FILE.flush()

def chat(model, messages):
    """Call the model and return the reply text ("" if the model returns None).
    429 per minute or 503 (server overloaded): wait and retry; 429 per day: stop."""
    for attempt in range(6):
        try:
            return client.chat.completions.create(
                model=model, messages=messages, temperature=0).choices[0].message.content or ""
        except RateLimitError as e:
            # 429: print the details (quotaId says PerMinute or PerDay, retryDelay says how long to wait)
            log(f"RATE LIMIT (429): {json.dumps(e.body)}")
            if "PerDay" in json.dumps(e.body) or attempt == 5:
                print(json.dumps(e.body, indent=2), file=sys.stderr)
                raise
            time.sleep(20)
        except InternalServerError as e:
            log(f"SERVER ERROR: {e}")
            if attempt == 5:
                raise
            time.sleep(15 * (attempt + 1))

# 2. Dataset: everything dataset-specific is read here, so the same agent runs on any OpenRCA dataset
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data/Telecom"     # data/Telecom, data/Bank, data/Market
DATASET = os.path.basename(os.path.normpath(DATA_DIR))
OPENRCA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "OpenRCA")
TZ = "Asia/Shanghai"          # OpenRCA: all systems use UTC+8
BASELINE_MIN = 30             # minutes loaded before the failure window, as the normal baseline

def bullets(text, header):
    """The '- item' lines under a '## <header>' section of a markdown text."""
    m = re.search(rf"##[^\n]*{header}[^\n]*\n(.*?)(?=\n## |\Z)", text, re.S)
    return [l.strip()[2:].strip() for l in m.group(1).splitlines() if l.strip().startswith("- ")] if m else []

def load_dataset_info():
    """Candidate reasons/components and the system description, from OpenRCA's official prompt of this
    dataset (OpenRCA/rca/baseline/rca_agent/prompt/basic_prompt_<DATASET>.py). If it is missing, the
    candidates are the reasons and components that appear in record.csv."""
    path = os.path.join(OPENRCA_DIR, "rca", "baseline", "rca_agent", "prompt", f"basic_prompt_{DATASET}.py")
    if os.path.exists(path):
        spec = importlib.util.spec_from_file_location("basic_prompt", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        m = re.search(r"## CLARIFICATION OF TELEMETRY DATA:\s*(.*)", mod.schema, re.S)
        about = m.group(1).strip() if m else ""
        return bullets(mod.cand, "REASONS"), bullets(mod.cand, "COMPONENTS"), about
    rec = pd.read_csv(os.path.join(DATA_DIR, "record.csv"))
    return sorted(rec["reason"].dropna().unique()), sorted(rec["component"].dropna().unique()), ""

REASONS, COMPONENTS, ABOUT = load_dataset_info()

# 3. Tools: plain Python functions that read the data of the current query
DF = None     # metrics of the current query, set by load_case()
DATE = None   # day of the current query, "YYYY-MM-DD"
WINDOW_START = None   # first minute of the failure window, "HH:MM"

def read_metric_file(path, lo, hi):
    """One metric CSV -> long format (time, service, kpi, value), only rows between lo and hi.
    Two layouts exist: long (cmdb_id + name/kpi_name + value) and wide (one entity column and one
    column per KPI, e.g. metric_app.csv / metric_service.csv). Timestamps are in s or ms."""
    d = pd.read_csv(path)
    tcol = next(c for c in ("timestamp", "startTime") if c in d.columns)
    unit = "ms" if d[tcol].iloc[0] > 1e11 else "s"
    t = pd.to_datetime(d[tcol], unit=unit, utc=True).dt.tz_convert(TZ).dt.tz_localize(None)
    d = d[(t >= lo) & (t <= hi)].assign(time=t.dt.strftime("%H:%M"))
    kcol = next((c for c in ("kpi_name", "name") if c in d.columns), None)
    if kcol and "cmdb_id" in d.columns and "value" in d.columns:            # long layout
        d = d.rename(columns={"cmdb_id": "service", kcol: "kpi"})
    else:                                                                    # wide layout
        ecol = next(c for c in d.columns if c != "time" and not pd.api.types.is_numeric_dtype(d[c]))
        kpis = [c for c in d.columns if c not in (tcol, ecol, "time") and pd.api.types.is_numeric_dtype(d[c])]
        d = d.melt(id_vars=["time", ecol], value_vars=kpis, var_name="kpi").rename(columns={ecol: "service"})
    return d[["time", "service", "kpi", "value"]]

# load the metrics of the query window (+30 minutes before it, as baseline) into DF, long format:
# time ("HH:MM", UTC+8), service (= cmdb_id, the entity), kpi (metric name), value
def load_case(instruction):
    global DF, DATE, WINDOW_START
    m = re.search(r"(\w+ \d+, \d{4}).*?(\d\d:\d\d) (?:to|and) (\d\d:\d\d)", instruction)
    DATE = datetime.strptime(m.group(1), "%B %d, %Y").strftime("%Y-%m-%d")
    WINDOW_START = m.group(2)
    lo = pd.Timestamp(f"{DATE} {m.group(2)}") - pd.Timedelta(minutes=BASELINE_MIN)
    hi = pd.Timestamp(f"{DATE} {m.group(3)}")
    # every metric file of that day (Market has several telemetry folders: cloudbed-1, cloudbed-2)
    files = glob.glob(os.path.join(DATA_DIR, "**", "telemetry", DATE.replace("-", "_"), "metric", "*.csv"),
                      recursive=True)
    d = pd.concat([read_metric_file(f, lo, hi) for f in files], ignore_index=True)
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    DF = d.dropna(subset=["value"]).groupby(["time", "service", "kpi"], as_index=False)["value"].mean()

def is_candidate(entity):
    """An entity of the data that is (or contains) a candidate component, e.g. 'node-1.adservice-0'."""
    return any(c in entity for c in COMPONENTS)

def list_components():
    """The full list of candidate root cause components, the other monitored entities
    (never the root cause) and the time range of the loaded data."""
    others = sorted(s for s in DF["service"].unique() if not is_candidate(s))
    return (f"Candidate root cause components: {', '.join(COMPONENTS)}.\n"
            f"Other monitored entities (never the root cause): {', '.join(others[:40]) or 'none'}"
            f"{' ...' if len(others) > 40 else ''}.\n"
            f"Data loaded: {DF['time'].min()} to {DF['time'].max()} on {DATE} (the failure window starts at "
            f"{WINDOW_START}; earlier minutes are the normal baseline); "
            f"{DF['service'].nunique()} entities, {DF['kpi'].nunique()} KPIs.")


CODER_SYSTEM = """You write Python (pandas) code to answer a question about monitoring data.
A DataFrame named DF is already loaded. Its columns are exactly: "time", "service", "kpi", "value" (long format).
- time: "HH:MM" string, one row per service, kpi and minute from {start} to {end} (sorted by time)
- service: the monitored entity: {entities}
- kpi: metric name: {kpis}
First rows of DF:
{head}
pandas is imported as pd and numpy as np.
Rules:
- Put the answer in a variable named result (a number, string, Series or small DataFrame of at most 20 rows).
- For times, use the values of the "time" column, never the row index.
- Find when a change starts from the data, separately for each service; never split the period at a fixed minute.
- Do not print, plot, read or write files.
- Rows of different services and KPIs are mixed. Always filter or group by service AND kpi first before diff, shift or mean.
- Never return the raw rows. Return a summary of at most 20 rows.
Reply with only one Python code block."""


def shorten(names, n=300):
    """Comma-separated sorted names, at most n of them (some datasets have thousands of KPIs)."""
    names = sorted(names)
    return ", ".join(names[:n]) + (f" ... ({len(names)} in total)" if len(names) > n else "")


def query_data(question):
    """Ask any question about the loaded data in plain English; a helper writes and runs pandas code
    and returns the result table. Ask one clear question at a time."""
    # LLM 2 writes the code, it runs on DF, the agent only sees the result table
    system = (CODER_SYSTEM.replace("{head}", DF.head(5).to_string(index=False))
                           .replace("{entities}", shorten(DF["service"].unique()))
                           .replace("{kpis}", shorten(DF["kpi"].unique()))
                           .replace("{start}", DF["time"].min()).replace("{end}", DF["time"].max()))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    error = ""
    for attempt in range(2):                              # one retry if the code fails
        reply = chat(CODER_MODEL, messages)
        m = re.search(r"```(?:python)?\n(.*?)```", reply, re.S)
        code = m.group(1) if m else reply
        log(f"    [coder] code:\n{code.strip()}")
        try:
            env = {"DF": DF.copy(), "pd": pd, "np": np}
            exec(code, env)                               # run the code
            result = env["result"]
            if hasattr(result, "__len__") and not isinstance(result, str) and len(result) > 20:
                raise ValueError(f"result has {len(result)} rows; return a summary with at most 20 rows")    
            text = result.to_string() if hasattr(result, "to_string") else str(result)
            return f"Result of the code for '{question}':\n{text[:2000]}"
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            log(f"    [coder] error: {error}")
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"The code failed with: {error}\n"
                          f"The columns of DF are exactly {list(DF.columns)}. Fix the code and reply with the code only."}]
    return f"The helper could not answer (code error: {error}). Ask in a simpler way."

# a fixed change-detection tool, the same algorithm every time
def detect_changes():
    """A fixed algorithm (the same every time), use it first: for every candidate entity and KPI, the minute
    where the averages before and after differ most, the two averages and the change in %; returns the 30
    largest changes. A short spike barely moves the averages, so it is ignored."""
    rows = []
    for (s, kpi), g in DF.groupby(["service", "kpi"]):
        if not is_candidate(s) or len(g) < 25:            # never the root cause / too few points (5-minute KPIs)
            continue
        g = g.sort_values("time")
        v = g["value"].to_numpy(dtype=float)
        k = max(range(10, len(v) - 10), key=lambda i: abs(v[i:].mean() - v[:i].mean()))
        before, after = v[:k].mean(), v[k:].mean()
        rows.append({"service": s, "kpi": kpi, "start": g["time"].iloc[k],
                     "avg_before": round(before, 3), "avg_after": round(after, 3),
                     "change_%": round((after - before) / (abs(before) + 1e-9) * 100)})
    # about 2000 (service, kpi) pairs: return only the 30 largest changes
    out = pd.DataFrame(rows)
    return out.reindex(out["change_%"].abs().sort_values(ascending=False).index).head(30).to_string(index=False)

TOOLS = {"list_components": list_components, "detect_changes": detect_changes, "query_data": query_data}


# 4. Prompt = 4 layers. Only CORE is text written by hand; it never changes.
#    card    : the dataset (description, candidate reasons and components)      -> once per dataset
#    profile : what the loaded data contains (entity groups, KPIs, time range)  -> per query, from DF
#    task    : which answer fields this question asks for                       -> per query, from the question
CORE = """You are an SRE agent. You find the root cause of one failure in a monitored system,
using only the monitoring data. The data is a table of (time, entity, KPI, value): an entity is anything
that is monitored (a host, a container, a service, a database, ...), a KPI is one metric of it.

# The system
{card}

# The data loaded for this failure
{profile}

# Tools
{tools}

# How to diagnose
1. Start with the overview tools, then use the detailed tools only to check specific entities or KPIs.
2. Keep only real anomalies: a KPI that moves far from its own normal level (the baseline before the failure
   window) and stays there for several minutes. A single-minute spike, or a KPI that is always noisy, is not
   evidence. Compare a value with the same KPI's normal level, not with other KPIs.
3. Find the root cause among the real anomalies:
   - Faults spread: one component fails first and the components that depend on it show symptoms later.
     The root cause is the candidate component whose anomaly starts first, not the one with the biggest symptom.
   - The reason is the possible reason whose meaning best matches the KPI of that anomaly.
   - The time is the first minute of that anomaly.
4. Answer only with names from the possible lists, written exactly as shown.

# Answer format
Reply with ONE JSON object each turn:
{"thought": "...", "action": "<tool name>", "args": {...}}
When you know the answer:
{"thought": "...", "action": "final_answer", "args": {task}}
{task_note}"""

MAX_LIST = 60     # longer lists are shown as groups, so the prompt stays short on large systems


def pattern(name):
    """Group key of an entity name: digits -> '#', e.g. os_001 -> os_#, node-1.adservice-0 -> node-#.adservice-#."""
    return re.sub(r"\d+", "#", name)


def compact(names, max_list=MAX_LIST):
    """All names if there are few; otherwise one line per name pattern: 'os_# (22): os_001 .. os_022'."""
    names = sorted(names)
    if len(names) <= max_list:
        return ", ".join(names)
    groups = {}
    for n in names:
        groups.setdefault(pattern(n), []).append(n)
    return "; ".join(f"{p} ({len(g)}): {g[0]} .. {g[-1]}" if len(g) > 2 else ", ".join(g) for p, g in groups.items())


def card():
    """Layer 2: the dataset, from load_dataset_info()."""
    return (f"Dataset: {DATASET}\n{ABOUT or ''}\n\n"
            f"Possible reasons: {'; '.join(REASONS)}\n"
            f"Possible components: {compact(COMPONENTS)}").strip()


def profile(df, kpis_per_group=12):
    """Layer 3: what the loaded data contains, as entity groups with their KPIs (bounded size)."""
    lines = [f"Time range: {df['time'].min()} to {df['time'].max()} on {DATE} "
             f"(the failure window starts at {WINDOW_START}; earlier minutes are the normal baseline). "
             f"{df['service'].nunique()} entities, {df['kpi'].nunique()} KPIs."]
    ents = df.groupby("service")["kpi"].unique()
    groups = {}
    for e, k in ents.items():
        g = groups.setdefault(pattern(e), {"names": [], "kpis": set(), "cand": False})
        g["names"].append(e)
        g["kpis"].update(k)
        g["cand"] |= is_candidate(e)
    for p, g in sorted(groups.items(), key=lambda x: -len(x[1]["names"])):
        n, kp = sorted(g["names"]), sorted(g["kpis"])
        more = f" ... ({len(kp)} in total)" if len(kp) > kpis_per_group else ""
        lines.append(f"- {p} x{len(n)} ({n[0]} .. {n[-1]}){'' if g['cand'] else ' [never the root cause]'}: "
                     f"KPIs {', '.join(kp[:kpis_per_group])}{more}")
    return "\n".join(lines)


FIELDS = {"time": '"time": "HH:MM"', "component": '"component": "..."', "reason": '"reason": "..."'}


def asked_fields(question):
    """Layer 4: which answer fields the question asks for (OpenRCA tasks ask for 1, 2 or 3 of them)."""
    q = question.lower()
    asked = [f for f, hit in [("time", re.search(r"occurrence (date)?time|datetime|time (of|when|at which) the root cause", q)),
                              ("component", "component" in q), ("reason", "reason" in q)] if hit]
    return asked or list(FIELDS)


def tool_docs():
    """The Tools section, from the signature and docstring of each tool: change a tool, the prompt follows."""
    return "\n".join(f"- {name}{inspect.signature(fn)}: {' '.join(fn.__doc__.split())}" for name, fn in TOOLS.items())


def build_prompt(question):
    fields = asked_fields(question)
    task = "{" + ", ".join(FIELDS[f] for f in fields) + "}"
    note = (f"This question asks only for: {', '.join(fields)}." if len(fields) < 3 else "") + \
           (" component and reason must be written exactly as in the possible lists.")
    return (CORE.replace("{card}", card()).replace("{profile}", profile(DF)).replace("{tools}", tool_docs())
                .replace("{task}", task).replace("{task_note}", note.strip()))


def check_answer(args, fields):
    """Plain-code check of a final answer. Returns a list of problems (empty = valid)."""
    problems = []
    if "component" in fields and args.get("component") not in COMPONENTS:
        problems.append(f"component '{args.get('component')}' is not a possible component")
    if "reason" in fields and args.get("reason") not in REASONS:
        problems.append(f"reason '{args.get('reason')}' is not one of: {'; '.join(REASONS)}")
    if "time" in fields and not re.search(r"\d\d:\d\d", str(args.get("time", ""))):
        problems.append("time must be HH:MM")
    return problems


def run(question, max_steps=20):
    # 4. memory = the message list
    fields = asked_fields(question)
    messages = [{"role": "system", "content": build_prompt(question)},
                {"role": "user", "content": question}]
    
    # 5. loop with a step limit
    reviewed = False
    for step in range(max_steps):  
        # if last step, tell the model to reply with final_answer
        if step == max_steps - 1:
            messages.append({"role": "user", "content": "Last step: reply with final_answer now."})
        
        # call the model, get the reply, temperature=0 for highest probability output 
        reply = chat(MODEL, messages)
        # append the reply to the memory
        messages.append({"role": "assistant", "content": reply})
        # 6. log every step
        log(f"--- step {step}\n{reply}")                
        # 7. parse and check the reply: must be a JSON object with "action" and optional "args"
        try:
            start = reply.index("{")                                  # where the JSON begins
            act, _ = json.JSONDecoder().raw_decode(reply[start:])     # stops at the end of the first object
            # name is the tool name or "final_answer", args is a dict with the arguments for the tool
            name, args = act["action"], act.get("args", {})
        except Exception as e:
            note = f"Invalid format ({e}). Reply with ONE JSON object only."
            log(f"Note: {note}")                                    # show it in the log
            messages.append({"role": "user", "content": note})
            continue
        
        # 8. execute the action, name is either a tool or "final_answer"
        if name == "final_answer":
            # plain-code check: every asked field present and valid, otherwise ask again
            problems = check_answer(args, fields)
            if problems and step < max_steps - 1:
                note = "Invalid answer: " + "; ".join(problems) + ". Give final_answer again."
                log(f"Note: {note}")
                messages.append({"role": "user", "content": note})
                continue
            # ask model to review the data first, if it hasn't done so yet
            if not reviewed and step < max_steps - 1:
                reviewed = True
                messages.append({"role": "user", "content":
                    "Before you answer: does another component have a real fault that starts earlier? "
                    "If yes, it is the root cause. Check if needed, then give final_answer again."})
                continue
            return args
        # case name not in TOOLS -> tell the model, case name in TOOLS -> call the function and return the observation
        if name not in TOOLS:
            obs = f"Unknown tool {name}. Use one of {list(TOOLS)}."
        else:
            try:
                obs = TOOLS[name](**args)
            except Exception as e:                        # bad arguments -> tell the model
                obs = f"Tool error: {e}"
        
        log(f"Observation: {obs}")
        # 9. append the observation to the memory
        messages.append({"role": "user", "content": f"Observation: {obs}"})
    return {"error": "no answer within the step limit"}

def to_prediction(args):
    """Answer -> OpenRCA prediction string (datetime, component, reason: the order the official scorer expects)."""
    m = re.search(r"(\d\d:\d\d)", str(args.get("time", "")))
    return json.dumps({"root cause occurrence datetime": f"{DATE} {m.group(1)}:00" if m else "",
                       "root cause component": args.get("component", ""),
                       "root cause reason": args.get("reason", "")})

if __name__ == "__main__":
    # official OpenRCA scoring function (OpenRCA/main/evaluate.py)
    sys.path.insert(0, os.path.join(OPENRCA_DIR, "main"))
    from evaluate import evaluate
    queries = pd.read_csv(os.path.join(DATA_DIR, "query.csv"))
    result_file = f"result_{DATASET.lower()}.csv"
    for i in range(0, 3):                       # e.g. range(3, len(queries)) to continue from row 3
        q = queries.loc[i]
        log(f"=== row {i} {q.task_index} ===")
        load_case(q.instruction)
        pred = to_prediction(run(q.instruction))
        passed, failed, score = evaluate(pred, q.scoring_points)
        print(i, q.task_index, pred, "| truth:", q.scoring_points.strip().replace("\n", " | "),
              "| score:", score, flush=True)
        pd.DataFrame([{"row_id": i, "task_index": q.task_index, "prediction": pred, "score": score}]).to_csv(
            result_file, mode="a", header=not os.path.exists(result_file), index=False)
