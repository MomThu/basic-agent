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

from openai import OpenAI, RateLimitError

from dotenv import load_dotenv
HERE = os.path.dirname(os.path.abspath(__file__))     # this version's folder: log and results
ROOT = os.path.dirname(HERE)                           # project root: data, .env
load_dotenv(os.path.join(ROOT, ".env"))

# 1. model (Gemini, OpenAI-compatible endpoint)
client = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"         # LLM 1: the agent
CODER_MODEL = "gemini-3.5-flash-lite"   # LLM 2: writes pandas code for query_data

LOG_FILE = open(os.path.join(HERE, "log_hard_v3.txt"), "a")

def log(text):
    LOG_FILE.write(text + "\n")
    LOG_FILE.flush()

def chat(model, messages):
    """Call the model and return the reply text ("" if the model returns None)."""
    try:
        return client.chat.completions.create(
            model=model, messages=messages, temperature=0).choices[0].message.content or ""
    except RateLimitError as e:
        # 429: print the details (quotaId says PerMinute or PerDay, retryDelay says how long to wait)
        print(json.dumps(e.body, indent=2), file=sys.stderr)
        log(f"RATE LIMIT (429): {json.dumps(e.body)}")
        raise

# 2. Tools: plain Python functions that read the data of the current case
DATA_DIR = os.path.join(ROOT, "data_hard")
DF = None  # metrics of the current case, set by load_case()

# load the data of the current case into the global DF variable
def load_case(case_id):
    global DF
    DF = pd.read_csv(os.path.join(DATA_DIR, f"{case_id}.csv"))

# list all components and their callers in natural language 
def list_components():
    with open(os.path.join(DATA_DIR, "system.json")) as f:
        calls = json.load(f)
    return "; ".join(f"{s} calls {', '.join(c) if c else 'nothing'}" for s, c in calls.items())


CODER_SYSTEM = """You write Python (pandas) code to answer a question about monitoring data.
A DataFrame named DF is already loaded. Its columns are exactly: "time", "service", "cpu", "memory", "latency".
- time: "HH:MM" string, one row per service per minute from {start} to {end} (sorted by time)
- service: frontend, checkout, payment, catalog, db
- cpu and memory are percentages, latency is in milliseconds; all have some random noise
First rows of DF:
{head}
pandas is imported as pd and numpy as np.
Rules:
- Put the answer in a variable named result (a number, string, Series or small DataFrame of at most 20 rows).
- For times, use the values of the "time" column, never the row index.
- Find when a change starts from the data, separately for each service; never split the period at a fixed minute.
- Do not print, plot, read or write files.
- Rows of different services are mixed. Always group by service first (DF.groupby("service")) before diff, shift or mean.
- Never return the raw rows. Return a summary: at most one row per service and KPI.
Reply with only one Python code block."""


def query_data(question):
    """LLM 2 writes pandas code for the question; the code runs on DF; the agent gets the result table."""
    system = (CODER_SYSTEM.replace("{head}", DF.head(5).to_string(index=False))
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
    """For every service and KPI: the minute where the averages before and after differ most,
    the two averages and the change in %. A short spike barely moves the averages, so it is ignored."""
    rows = []
    for s, g in DF.groupby("service"):
        g = g.sort_values("time")
        for kpi in ("cpu", "memory", "latency"):
            v = g[kpi].to_numpy(dtype=float)
            k = max(range(10, len(v) - 10), key=lambda i: abs(v[i:].mean() - v[:i].mean()))
            before, after = v[:k].mean(), v[k:].mean()
            rows.append({"service": s, "kpi": kpi, "start": g["time"].iloc[k],
                         "avg_before": round(before, 1), "avg_after": round(after, 1),
                         "change_%": round((after - before) / before * 100)})
    return pd.DataFrame(rows).to_string(index=False)

TOOLS = {"list_components": list_components, "detect_changes": detect_changes, "query_data": query_data}


# 3. Prompt
SYSTEM = """You find the root cause of one failure in a small microservice system.
Possible reasons: CPU fault, memory fault, network delay.

Tools:
- list_components(): all services and which services each one calls
- detect_changes(): for EVERY service and KPI: when the main change starts, the average before and after it,
  and the change in %. Computed by a fixed function: use it first.
- query_data(question): ask any question about the cpu, memory and latency data, in plain English.
  A helper writes and runs pandas code and returns the result table. Ask one clear question at a time.

How to diagnose (in this order):
1. Look at the system: call list_components to see which service calls which.
2. Find changes: call detect_changes (use query_data only for other questions).
3. Keep only real faults: a real fault changes the average a lot (more than 50%) and stays.
   A change of a few percent, or a short spike that goes back to normal, is noise. Ignore it.
4. Find the root cause among the real faults:
   - Usually, when a service is slow, the services that call it become slow too, a little later.
     So the root cause is usually the faulty service furthest down the call chain, and its fault starts first.
   - The reason comes from the KPI of that fault: cpu -> CPU fault, memory -> memory fault, only latency -> network delay.
   - The time is the first minute of that fault.

Reply with ONE JSON object each turn:
{"thought": "...", "action": "<tool name>", "args": {...}}
When you know the answer:
{"thought": "...", "action": "final_answer", "args": {"component": "...", "reason": "...", "time": "HH:MM"}}"""

QUESTION = ("Between 00:00 and 06:00 one failure happened. "
            "Find the root cause component, the reason and the time it started.")

def run(question, max_steps=20):
    # 4. memory = the message list
    messages = [{"role": "system", "content": SYSTEM},  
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
            # ask model to review the data first, if it hasn't done so yet
            if not reviewed and step < max_steps - 1:
                reviewed = True
                with open(os.path.join(DATA_DIR, "system.json")) as f:
                    callees = json.load(f).get(args.get("component"), [])
                messages.append({"role": "user", "content":
                    f"Before you answer: {args.get('component')} calls {', '.join(callees) or 'nothing'}. "
                    "Did you check cpu, memory and latency of those services? If one of them has a real fault "
                    "that starts earlier, it is the root cause. Check them if needed, then give final_answer again."})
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

if __name__ == "__main__":
    truth = json.load(open(os.path.join(DATA_DIR, "truth.json")))
    for case_id in sorted(truth)[14:]:          # e.g. sorted(truth)[7:] to start from case_08
        log(f"=== {case_id} ===")
        load_case(case_id)
        print(case_id, run(QUESTION), truth[case_id], flush=True)
    # load_case("case_01")             
    # print(run(QUESTION), truth["case_01"], flush=True)
