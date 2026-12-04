# MinHash for efficient agent trajectories (COMP 480/580, Assignment 2)

Report: [`REPORT.md`](REPORT.md) / [`REPORT.pdf`](REPORT.pdf) (regenerate the PDF with `python tools/make_pdf.py`).

The three required files:

| file | what it does |
|---|---|
| `minhash.py` | 3-word shingles, 128 universal hash functions (seed 580), Jaccard estimate, banded LSH (32×4) |
| `policy.py` | task-level reuse: LSH retrieval → validation key (exact, per dataset) → similarity threshold τ → reuse, or run the agent. Only history and verified answers are indexed |
| `content.py` | content-level reuse: exact repeats, MinHash-matched near-duplicate files folded to an exact line diff, quoted mail blocks folded. Each fold is rebuilt and compared against the original before it is returned. If the fold doesn't rebuild exactly or doesn't save enough, the original output is returned |

Glue code (no harness changes): `run.py` runs the experiments, `offline.py` does model-free calibration/sweeps, `analyze.py` builds the tables and plots, and `paths.py` holds the repo locations.

## Layout

```
assignment2/
  Assignment2_COMP_580/   # provided datasets + verifiers (unmodified)
  Spartacus/              # provided harness (unmodified)
  solution/               # this directory
```
Other locations: set `A2_REPO=...` and `SPARTACUS_HOME=...`. Requires Python ≥ 3.9, numpy, matplotlib.

## Reproduce

```sh
# 0. model access, either:
#    --vertex     Vertex AI with the gcloud login (`gcloud auth login`, project from gcloud config)
#    (default)    Gemini API: GEMINI_API_KEY=... in ~/.config/spartacus/env (chmod 600)

# 1. model-free analysis (no key needed)
python offline.py calibrate      # τ per dataset from key-equal history pairs
python offline.py sweep          # reuse / wrong reuse vs τ on incoming tasks
python offline.py content        # content-layer savings + losslessness check on every scenario

# 2. the four configurations, 8 datasets
DS="tickets bugs docs citations hosts configs code revisions"
for c in baseline task content both; do
  python run.py --config $c --datasets $DS --vertex --limit 20
done
python run.py --config baseline --tag _r2 --datasets $DS --vertex --limit 20   # noise estimate

# 3. tables and plots -> results/summary.md, results/plots/
python analyze.py
```
`run.py --dry-run` exercises the whole pipeline with a scripted stand-in model (no API calls);
`--limit N` runs the first N tasks; `--rpm N` throttles requests for free-tier keys; an
interrupted run resumes from `results/runs/<config>/<dataset>.jsonl`.

Model `gemini-3.5-flash-lite`, max 30 turns, no sub-agents, identical prompt and task order in every configuration.
