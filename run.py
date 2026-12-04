"""Run one configuration of the experiment on one or more datasets.

    python run.py --config baseline --datasets tickets hosts
    python run.py --config both --datasets all --limit 10
    python run.py --config content --datasets code --dry-run    # no API key needed

Configurations: baseline | task (task-level reuse) | content (content-level reuse) |
both. Everything else -- model, prompt, tools, turn limit, task order -- is identical.

Each task runs in its own fresh working directory (INSTRUCTIONS.md, history.jsonl,
task.json, db.json and the task's scenario files) with the unmodified Spartacus
Harness; ``answer.json`` is graded by the dataset's unmodified verify.py. One JSON
line per task goes to results/runs/<config>/<dataset>.jsonl; an interrupted run
resumes where it stopped.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import paths

sys.path.insert(0, os.path.abspath(paths.SPARTACUS))
from spartacus import Harness, config, models, provider, tools  # noqa: E402

from content import ContentReuser, wrap_tools  # noqa: E402
from policy import TaskReusePolicy, norm_code  # noqa: E402

MODEL = "gemini-3.5-flash-lite"
PROMPT = ("Solve the request in task.json, following INSTRUCTIONS.md in this directory. "
          "Write the answer to answer.json, then stop.")
CONFIGS = {"baseline": (False, False), "task": (True, False),
           "content": (False, True), "both": (True, True)}
OUT = os.path.join(paths.HERE, "results")


# --------------------------------------------------------------------------
# working directory and verification
# --------------------------------------------------------------------------
def prepare_workdir(dataset, task, workdir):
    shutil.rmtree(workdir, ignore_errors=True)
    os.makedirs(workdir)
    env = paths.env_dir(dataset)
    for name in ("INSTRUCTIONS.md", "history.jsonl", "db.json"):
        if os.path.exists(os.path.join(env, name)):
            shutil.copy(os.path.join(env, name), workdir)
    with open(os.path.join(workdir, "task.json"), "w") as handle:
        json.dump(task, handle, indent=2)
    scen_root = os.path.join(env, "scenarios")
    if os.path.isdir(scen_root):
        want = norm_code(task.get("scenario"))
        match = [s for s in os.listdir(scen_root) if norm_code(s) == want]
        if match:
            shutil.copytree(os.path.join(scen_root, match[0]), workdir, dirs_exist_ok=True)


def verify(dataset, tid, answer_path):
    """Exit status of the dataset's own verify.py: (passed, its printed report)."""
    done = subprocess.run([sys.executable, paths.verify_script(dataset), "--tid", tid,
                           "--answer", answer_path], capture_output=True, text=True)
    return done.returncode == 0, (done.stdout + done.stderr).strip()[-600:]


def read_answer(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------
# model-call accounting, throttling and an offline stand-in
# --------------------------------------------------------------------------
_real_complete = provider.complete
_lock = threading.Lock()
_last_call = [0.0]


def throttle(rpm):
    """Wrap provider.complete so at most ``rpm`` requests per minute leave this process."""
    def complete(*args, **kwargs):
        if rpm:
            with _lock:
                wait = _last_call[0] + 60.0 / rpm - time.time()
                if wait > 0:
                    time.sleep(wait)
                _last_call[0] = time.time()
        return _real_complete(*args, **kwargs)
    provider.complete = complete


def fake_complete(model, system, messages, tool_specs=None):
    """--dry-run: a scripted agent that lists files, reads them all, then writes {}."""
    calls = sum(1 for m in messages if m["role"] == "assistant")
    usage = {"input": sum(len(m.get("text") or "") for m in messages) // 4, "output": 10}
    if calls == 0:
        return {"text": "", "tool_calls": [{"name": "list_files", "args": {}}], "usage": usage}
    if calls == 1:
        listing = messages[-1]["text"].split("\n")
        reads = [{"name": "read_file", "args": {"path": p}} for p in listing
                 if p and not p.startswith(("history", "INSTRUCTIONS", "db.json", ".spartacus"))][:12]
        if reads:
            return {"text": "", "tool_calls": reads, "usage": usage}
    if calls <= 2:
        return {"text": "", "tool_calls": [{"name": "write_file",
                                            "args": {"path": "answer.json", "content": "{}"}}],
                "usage": usage}
    return {"text": "done", "tool_calls": [], "usage": usage}


def use_openrouter(args):
    """Point Spartacus' OpenAI-compatible backend at OpenRouter, at runtime only.

    The harness files stay untouched: this sets the endpoint and key the existing
    OpenAI translator reads, and routes the same Gemini model through it.
    """
    config.load()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set (environment or ~/.config/spartacus/env)")
    os.environ["OPENAI_API_KEY"] = key
    models.PROVIDERS["openai"]["base"] = "https://openrouter.ai/api/v1"
    if ":" not in args.model:
        args.model = "openai:google/%s" % args.model


def use_vertex(args):
    """Send Gemini requests to Vertex AI with the gcloud login, at runtime only.

    Vertex takes the same generateContent body as the Gemini API; only the URL and
    the credential differ. The body and the reply parsing are Spartacus' own
    (``provider._to_wire`` / ``provider._reply``), so the harness files stay untouched.
    """
    project = args.vertex_project or subprocess.run(
        ["gcloud", "config", "get-value", "project"], capture_output=True, text=True).stdout.strip()
    if not project:
        sys.exit("no GCP project: pass --vertex-project or run `gcloud config set project ...`")
    root = "https://aiplatform.googleapis.com/v1/projects/%s/locations/%s/publishers/google/models" % (
        project, args.vertex_location)
    token = {"value": None, "at": 0.0}

    def bearer():
        if time.time() - token["at"] > 45 * 60:   # gcloud tokens live ~60 minutes
            token["value"] = subprocess.run(["gcloud", "auth", "print-access-token"],
                                            capture_output=True, text=True, check=True).stdout.strip()
            token["at"] = time.time()
        return token["value"]

    def vertex(model, system, messages, tool_specs):
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": provider._to_wire(messages),
                "generationConfig": {"temperature": 0.4,
                                     "maxOutputTokens": models.settings("gemini")["max_output"]}}
        if tool_specs:
            body["tools"] = [{"functionDeclarations": [t["schema"] for t in tool_specs]}]
        data = provider._post("%s/%s:generateContent" % (root, model), body,
                              {"Authorization": "Bearer %s" % bearer()})
        chunks, calls = [], []
        candidate = (data.get("candidates") or [{}])[0]
        for part in candidate.get("content", {}).get("parts") or []:
            if part.get("thought"):
                continue
            if "text" in part:
                chunks.append(part["text"])
            if "functionCall" in part:
                calls.append({"name": part["functionCall"].get("name", ""),
                              "args": part["functionCall"].get("args") or {},
                              "signature": part.get("thoughtSignature")})
        usage = data.get("usageMetadata") or {}
        return provider._reply(chunks, calls, usage.get("promptTokenCount", 0),
                               usage.get("candidatesTokenCount", 0))

    provider._BACKENDS["gemini"] = vertex


# --------------------------------------------------------------------------
# one task
# --------------------------------------------------------------------------
def run_task(dataset, task, config, policy, args):
    use_task, use_content = CONFIGS[config]
    workdir = os.path.join(OUT, "work", config + getattr(args, "tag", ""), dataset, task["tid"])
    answer_path = os.path.join(workdir, "answer.json")
    prepare_workdir(dataset, task, workdir)
    row = {"dataset": dataset, "config": config, "tid": task["tid"], "seq": task["seq"],
           "model": args.model, "reused": False, "source": None, "similarity": None,
           "tool_calls": 0, "requests": 0, "input_tokens": 0, "output_tokens": 0,
           "seconds_lookup": 0.0, "seconds_content": 0.0, "content": None, "error": None}
    start = time.perf_counter()

    decision = policy.lookup(task) if use_task else None
    if decision is not None:
        row.update(seconds_lookup=decision.seconds, lookup_reason=decision.reason,
                   lookup_candidates=decision.candidates,
                   lookup_rejected=[list(r) for r in decision.best_rejected])
    if decision is not None and decision.answer is not None:
        with open(answer_path, "w") as handle:
            json.dump(decision.answer, handle)
        row.update(reused=True, source=decision.source, similarity=decision.similarity)
    else:
        trace = []
        counts = {"tool_calls": 0, "requests": 0, "input_tokens": 0, "output_tokens": 0}

        def on_event(kind, payload):
            if kind == "assistant":
                counts["requests"] += 1
                counts["input_tokens"] += payload.get("usage", {}).get("input", 0)
                counts["output_tokens"] += payload.get("usage", {}).get("output", 0)
            elif kind == "tool_start":
                counts["tool_calls"] += 1
                trace.append("%s %s" % (payload["name"], json.dumps(payload["args"])[:160]))

        reuser = ContentReuser(tau=args.content_tau) if use_content else None
        extra = wrap_tools(tools.core_tools(workdir), reuser) if reuser else None
        for attempt in range(args.retries):
            for key in counts:
                counts[key] = 0
            del trace[:]
            try:
                agent = Harness(workdir, model=args.model, extra_tools=extra, on_event=on_event,
                                max_turns=args.max_turns, enable_subagents=False, persist=False)
                agent.run(PROMPT)
                row["error"] = None
                break
            except Exception as error:  # HTTP errors after the provider's own retries
                row["error"] = "%s: %s" % (type(error).__name__, str(error)[:300])
                time.sleep(args.retry_wait)
        row.update(counts)
        row["trace"] = trace
        if reuser:
            row["seconds_content"] = reuser.seconds
            row["content"] = reuser.stats
            row["content_log"] = reuser.log

    row["seconds"] = time.perf_counter() - start
    row["answer"] = read_answer(answer_path)
    vstart = time.perf_counter()
    row["passed"], row["verify"] = verify(dataset, task["tid"], answer_path)
    row["seconds_verify"] = time.perf_counter() - vstart
    # Index only answers the verifier accepted, and only ones the agent produced.
    if use_task and row["passed"] and not row["reused"]:
        policy.add(task, row["answer"])
    return row


def run_dataset(dataset, config, args):
    out_dir = os.path.join(OUT, "runs" if not args.dry_run else "dryrun", config + args.tag)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "%s.jsonl" % dataset)
    tasks = paths.incoming(dataset)[:args.limit] if args.limit else paths.incoming(dataset)
    policy = TaskReusePolicy(dataset, paths.env_dir(dataset), tau=args.tau)

    done = {}
    if os.path.exists(out_path):
        with open(out_path) as handle:
            for line in handle:
                row = json.loads(line)
                if not row.get("error"):
                    done[row["tid"]] = row
    by_tid = {t["tid"]: t for t in tasks}
    for row in sorted(done.values(), key=lambda r: r["seq"]):   # rebuild the index on resume
        if CONFIGS[config][0] and row["passed"] and not row["reused"] and row["tid"] in by_tid:
            policy.add(by_tid[row["tid"]], row["answer"])

    with open(out_path, "a") as handle:
        for task in tasks:
            if task["tid"] in done:
                continue
            row = run_task(dataset, task, config, policy, args)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            print("%-9s %-8s %s seq=%-3d %s reused=%-5s tools=%-2d req=%-2d in_tok=%-6d %.1fs %s" % (
                dataset, config, task["tid"], task["seq"], "PASS" if row["passed"] else "FAIL",
                row["reused"], row["tool_calls"], row["requests"], row["input_tokens"],
                row["seconds"], row["error"] or ""), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--datasets", nargs="+", default=["all"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, default=0, help="first N tasks of each dataset (0 = all)")
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--tau", type=float, default=None, help="override the per-dataset task threshold")
    ap.add_argument("--content-tau", type=float, default=0.6)
    ap.add_argument("--tag", default="", help="suffix for a repeated run, e.g. _r2 -> results/runs/baseline_r2")
    ap.add_argument("--rpm", type=float, default=0, help="max model requests per minute (0 = no limit)")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--retry-wait", type=float, default=30)
    ap.add_argument("--vertex", action="store_true",
                    help="reach Gemini through Vertex AI with the gcloud login")
    ap.add_argument("--vertex-project", default=None, help="GCP project (default: gcloud config)")
    ap.add_argument("--vertex-location", default="global")
    ap.add_argument("--openrouter", action="store_true",
                    help="reach the model through OpenRouter (key in $OPENROUTER_API_KEY)")
    ap.add_argument("--dry-run", action="store_true", help="scripted stand-in model, no API calls")
    args = ap.parse_args()
    if args.openrouter:
        use_openrouter(args)
    if args.vertex:
        use_vertex(args)
    if args.dry_run:
        provider.complete = fake_complete
        args.retry_wait = 0
    else:
        throttle(args.rpm)
    datasets = paths.ALL if args.datasets == ["all"] else args.datasets
    for dataset in datasets:
        run_dataset(dataset, args.config, args)


if __name__ == "__main__":
    main()
