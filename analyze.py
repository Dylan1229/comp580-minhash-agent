"""Tables and plots from results/runs (and results/offline for the threshold sweep).

    python analyze.py                 # writes results/summary.md and results/plots/*.png
    python analyze.py --runs results/dryrun
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import paths  # noqa: E402

CONFIGS = ["baseline", "task", "content", "both"]
HERE = paths.HERE


def load(runs):
    rows = defaultdict(list)   # (dataset, config) -> rows
    for path in glob.glob(os.path.join(runs, "*", "*.jsonl")):
        config, dataset = os.path.basename(os.path.dirname(path)), os.path.basename(path)[:-6]
        with open(path) as handle:
            last = {}   # a task re-run after an API error: keep its final row
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    last[row["tid"]] = row
            rows[(dataset, config)] = sorted(last.values(), key=lambda r: r["seq"])
    return rows


def summarise(rs):
    n = len(rs)
    return {"n": n,
            "accuracy": 100.0 * sum(r["passed"] for r in rs) / n,
            "reused": sum(r["reused"] for r in rs),
            "wrong_reuse": sum(r["reused"] and not r["passed"] for r in rs),
            "tool_calls": sum(r["tool_calls"] for r in rs),
            "requests": sum(r["requests"] for r in rs),
            "input_tokens": sum(r["input_tokens"] for r in rs),
            "seconds": sum(r["seconds"] for r in rs),
            "overhead_s": sum(r["seconds_lookup"] + r["seconds_content"] for r in rs),
            "errors": sum(bool(r.get("error")) for r in rs)}


def table(rows):
    datasets = sorted({d for d, _ in rows}, key=lambda d: paths.ALL.index(d) if d in paths.ALL else 99)
    lines = ["| dataset | config | n | acc % | reused (wrong) | tool calls | requests | input tokens | "
             "time s | MinHash overhead ms | Δtokens vs base |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    stats = {}
    for d in datasets:
        for c in CONFIGS:
            if (d, c) not in rows or not rows[(d, c)]:
                continue
            s = stats[(d, c)] = summarise(rows[(d, c)])
            base = stats.get((d, "baseline"))
            delta = ("%+.1f%%" % (100.0 * (s["input_tokens"] / base["input_tokens"] - 1))
                     if base and base["input_tokens"] else "")
            lines.append("| %s | %s | %d | %.1f | %d (%d) | %d | %d | %d | %.0f | %.1f | %s |" % (
                d, c, s["n"], s["accuracy"], s["reused"], s["wrong_reuse"], s["tool_calls"],
                s["requests"], s["input_tokens"], s["seconds"], 1000 * s["overhead_s"], delta))
    totals = ["", "| all | config | n | acc % | reused (wrong) | tool calls | requests | input tokens | time s | overhead ms |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in CONFIGS:
        rs = [r for (d, cc), v in rows.items() if cc == c for r in v]
        if rs:
            s = summarise(rs)
            totals.append("| all | %s | %d | %.1f | %d (%d) | %d | %d | %d | %.0f | %.1f |" % (
                c, s["n"], s["accuracy"], s["reused"], s["wrong_reuse"], s["tool_calls"],
                s["requests"], s["input_tokens"], s["seconds"], 1000 * s["overhead_s"]))
    return "\n".join(lines + totals), stats


def noise_and_content(rows):
    """Run-to-run noise (baseline vs baseline_r2) and what the content layer actually removed."""
    datasets = sorted({d for d, _ in rows}, key=lambda d: paths.ALL.index(d) if d in paths.ALL else 99)
    lines = ["| dataset | baseline acc % (run 1 / run 2) | baseline input tokens (run 1 / run 2) | token diff between runs |",
             "|---|---|---|---:|"]
    for d in datasets:
        a, b = rows.get((d, "baseline")), rows.get((d, "baseline_r2"))
        if a and b:
            sa, sb = summarise(a), summarise(b)
            lines.append("| %s | %.0f / %.0f | %d / %d | %+.1f%% |" % (
                d, sa["accuracy"], sb["accuracy"], sa["input_tokens"], sb["input_tokens"],
                100.0 * (sb["input_tokens"] / sa["input_tokens"] - 1)))
    lines += ["", "| dataset | config | tool outputs | exact repeats | diff folds | quote folds | "
                  "tool-output chars in | chars shown | removed % | processing ms |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in datasets:
        for c in ("content", "both"):
            agg, ms = defaultdict(int), 0.0
            for r in rows.get((d, c), []):
                for k, v in (r.get("content") or {}).items():
                    agg[k] += v
                ms += 1000 * r["seconds_content"]
            if agg["chars_in"]:
                lines.append("| %s | %s | %d | %d | %d | %d | %d | %d | %.1f | %.0f |" % (
                    d, c, agg["outputs"], agg["exact"], agg["diff"], agg["quote"], agg["chars_in"],
                    agg["chars_out"], 100.0 * (1 - agg["chars_out"] / agg["chars_in"]), ms))
    toks = sum(r["input_tokens"] for v in rows.values() for r in v)
    outs = sum(r["output_tokens"] for v in rows.values() for r in v)
    lines += ["", "Total over all runs: %d input tokens, %d output tokens, about $%.2f at $0.30 / $2.50 per 1M."
              % (toks, outs, toks * 0.30e-6 + outs * 2.50e-6)]
    return "\n".join(lines)


def plots(stats, out):
    os.makedirs(out, exist_ok=True)
    datasets = sorted({d for d, _ in stats}, key=lambda d: paths.ALL.index(d) if d in paths.ALL else 99)
    colors = dict(zip(CONFIGS, ["#7a7a7a", "#2f6fb0", "#d0812b", "#3a9a5b"]))

    # 1. efficiency vs correctness: token saving vs accuracy, one point per (dataset, config)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for c in CONFIGS:
        xs, ys = [], []
        for d in datasets:
            b, s = stats.get((d, "baseline")), stats.get((d, c))
            if b and s and b["input_tokens"]:
                xs.append(100 * (1 - s["input_tokens"] / b["input_tokens"]))
                ys.append(s["accuracy"])
        ax.scatter(xs, ys, label=c, color=colors[c], s=40)
    ax.set_xlabel("input-token saving vs baseline (%)")
    ax.set_ylabel("verified accuracy (%)")
    ax.set_title("Efficiency vs correctness (one point per dataset)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "efficiency_vs_correctness.png"), dpi=150)
    plt.close(fig)

    # 2. per-dataset metrics, grouped bars
    for metric, label in [("input_tokens", "input tokens"), ("tool_calls", "tool calls"),
                          ("requests", "model requests"), ("seconds", "completion time (s)"),
                          ("accuracy", "accuracy (%)")]:
        fig, ax = plt.subplots(figsize=(max(6, len(datasets) * 1.1), 4))
        width = 0.2
        for k, c in enumerate(CONFIGS):
            vals = [stats.get((d, c), {}).get(metric, 0) for d in datasets]
            ax.bar([i + (k - 1.5) * width for i in range(len(datasets))], vals, width,
                   label=c, color=colors[c])
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels(datasets, rotation=30)
        ax.set_ylabel(label)
        ax.set_title("%s by dataset and configuration" % label)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "by_dataset_%s.png" % metric), dpi=150)
        plt.close(fig)

    # 3. overhead vs savings: MinHash ms against time saved
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for c in ["task", "content", "both"]:
        xs, ys, names = [], [], []
        for d in datasets:
            b, s = stats.get((d, "baseline")), stats.get((d, c))
            if b and s:
                xs.append(1000 * s["overhead_s"])
                ys.append(b["seconds"] - s["seconds"])
                names.append(d)
        ax.scatter(xs, ys, label=c, color=colors[c])
        for x, y, n in zip(xs, ys, names):
            ax.annotate(n, (x, y), fontsize=6)
    ax.set_xscale("symlog")
    ax.set_xlabel("MinHash lookup + content processing (ms, total)")
    ax.set_ylabel("completion time saved vs baseline (s)")
    ax.set_title("Computational overhead vs savings")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "overhead_vs_savings.png"), dpi=150)
    plt.close(fig)


def threshold_plot(out):
    path = os.path.join(HERE, "results", "offline", "sweep.json")
    if not os.path.exists(path):
        return
    rows = [r for r in json.load(open(path)) if r["key_bucket"] and r.get("validate", True)]
    datasets = sorted({r["dataset"] for r in rows}, key=paths.ALL.index)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for d in datasets:
        rs = sorted((r for r in rows if r["dataset"] == d), key=lambda r: r["tau"])
        axes[0].plot([r["tau"] for r in rs], [100 * r["correct"] / r["tasks"] for r in rs], marker="o", label=d)
        axes[1].plot([r["tau"] for r in rs], [r["wrong"] for r in rs], marker="o", label=d)
    axes[0].set_xlabel("similarity threshold τ")
    axes[0].set_ylabel("tasks answered by correct reuse (%)")
    axes[1].set_xlabel("similarity threshold τ")
    axes[1].set_ylabel("wrong reuses (hard negatives merged)")
    axes[0].set_title("Reuse recall vs τ (validation key on)")
    axes[1].set_title("Unsafe reuse vs τ")
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "threshold_sweep.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "results", "runs"))
    args = ap.parse_args()
    out = os.path.join(HERE, "results", "plots")
    os.makedirs(out, exist_ok=True)
    threshold_plot(out)
    rows = load(args.runs)
    if rows:
        md, stats = table(rows)
        plots(stats, out)
        extra = noise_and_content(rows)
        with open(os.path.join(HERE, "results", "summary.md"), "w") as handle:
            handle.write(md + "\n\n" + extra + "\n")
        print(md + "\n\n" + extra)
    print("plots in", out)
