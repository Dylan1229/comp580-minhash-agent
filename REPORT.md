# MinHash for Efficient Agent Trajectories

COMP 480/580, Assignment 2 · Fanjiang Ye (fy27) · Code: https://github.com/Dylan1229/comp580-minhash-agent

## 1. Setup and summary

**Datasets (8):** tickets, bugs, docs, citations, hosts, configs, code, revisions.

**Subset:** no course API key was available, so following the TA's instruction, every configuration runs on the **first 20 incoming tasks (by `seq`) of each dataset**, i.e. 160 tasks per configuration. The model-free analyses (threshold sweep, content-layer check) use all incoming tasks of all 10 datasets.

**Fixed settings:**

* model `gemini-3.5-flash-lite` (via Vertex AI)
* unmodified Spartacus harness and unmodified `verify.py`
* same prompt, tools and task order in every configuration, at most 30 turns, sub-agents off
* each task runs in a fresh working directory

| configuration | accuracy | reused (wrong) | tool calls | model requests | input tokens | completion time | MinHash overhead |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 91.2 % | – | 1841 | 2001 | 21.72 M | 1525 s | – |
| task-level reuse | **93.8 %** | **60 (0)** | 1162 (−37 %) | 1262 (−37 %) | **10.30 M (−53 %)** | 966 s (−37 %) | 0.07 s |
| content-level reuse | 90.0 % | – | 1885 (+2 %) | 2045 (+2 %) | 19.21 M (−12 %)* | 1599 s (+5 %) | 3.2 s |
| both | 92.5 % | 58 (0) | 1203 (−35 %) | 1305 (−35 %) | 12.08 M (−44 %) | 1029 s (−33 %) | 2.1 s |

Completion time includes the MinHash lookup and all content processing. \*Within run-to-run noise (Section 3.1).

## 2. Methodology

### 2.1 MinHash and LSH (`minhash.py`)

* **Shingles:** text is lower-cased and split into alphanumeric words; each shingle is 3 consecutive words. Numbers can be masked to `0` when *searching* for similar text.
* **Signature:** 128 universal hashes `h_i(x) = (a_i·x + b_i) mod (2^31−1)` over a 32-bit blake2b hash of each shingle, with coefficients from seed 580. Slot `i` is the minimum of `h_i` over the shingles. The Jaccard estimate is the fraction of equal slots, with a mean absolute error of 0.028 against the exact Jaccard.
* **LSH:** 32 bands × 4 rows. Two items become candidates with probability `1−(1−J^4)^32`, which is 50 % at J ≈ 0.42.

### 2.2 Task-level reuse (`policy.py`): when is similarity sufficient?

High similarity alone is never enough. An incoming task reuses a verified answer only if all four steps pass; otherwise the agent runs.

1. **Retrieve:** MinHash the task text and query the LSH index. Records with the same validation key are added as candidates too, so paraphrased duplicates (J ≈ 0.2) are not missed.
2. **Validate exactly:** the candidate's *validation key*, i.e. the normalised visible fields that decide the answer (from each `INSTRUCTIONS.md → Validation`), must equal the task's key:

   | dataset | validation key | τ |
   |---|---|---:|
   | tickets | product, error code, platform | 0.70 |
   | bugs | exception, top frame, version series | 0.40 |
   | docs | identifier, status class | 0 |
   | citations | DOI, title, authors, venue, year | 0 |
   | corpus datasets | scenario, kind, target | 0 |

3. **Confirm similarity:** in tickets and bugs, one answer-deciding slot (the cue or story) exists only in free text, so the estimated J must also reach τ. τ is calibrated on history only: it is set just above the highest similarity of any same-key pair with *different* answers (0.648 for tickets → 0.70; 0.328 for bugs → 0.40).
4. **Agree:** if the accepted candidates disagree, nothing is reused.

The index holds `history.jsonl` plus answers of new tasks that **passed `verify.py`**. `hidden/` is never read except by the provided verifier.

### 2.3 Content-level reuse (`content.py`)

`read_file` and `bash` are wrapped through the harness's `extra_tools` argument. Each output in a trajectory goes through three checks:

1. **Exact repeat:** replaced by a one-line reference to the earlier call.
2. **Near-duplicate:** the output is MinHashed with masked numbers and looked up in an LSH index of outputs shown in full. Candidates with J ≥ 0.6 get an **exact** line diff on the unmasked text, so every changed number, identifier and configuration value appears verbatim. The output becomes "same as `<earlier call>` except these lines".
3. **Quoted mail blocks:** replaced by a reference to the lines the model already saw.

**Safety:** a fold is used only if it rebuilds the original byte for byte and is at most 70 % of its length; otherwise the original output is returned. Example (revisions, 2186 → 500 characters):

```
[reuse] this output (41 lines) equals the earlier output named on the next line except where listed. ...
base: read_file policy/v01.md (call #1)
@@ -3,1 +3,1 @@
+ 3	Revision: v02. Effective: 2023-04-04. Owner: Chief Compliance Officer.
@@ -25,1 +25,1 @@
+ 25	- **R2.** Requests under this policy are approved or declined within 2 working days of submission.
```

## 3. Results

### 3.1 Performance across datasets

| dataset | accuracy % (B / T / C / B+C) | input tokens, M (B / T / C / B+C) | reused (T / B+C) |
|---|---|---|---|
| tickets | 90 / 80 / 90 / 85 | 2.26 / 1.05 / 1.39 / 1.18 | 4 / 3 |
| bugs | 95 / 90 / 85 / 95 | 4.17 / 2.91 / 5.03 / 4.02 | 6 / 6 |
| docs | 90 / 95 / 85 / 95 | 4.35 / 0.64 / 2.82 / 1.32 | 10 / 10 |
| citations | 70 / 95 / 80 / 85 | 6.43 / 2.50 / 4.97 / 2.57 | 8 / 8 |
| hosts | 100 / 100 / 100 / 100 | 0.96 / 0.44 / 0.93 / 0.33 | 9 / 9 |
| configs | 95 / 100 / 100 / 100 | 0.74 / 0.41 / 0.90 / 0.59 | 10 / 10 |
| code | 100 / 100 / 100 / 100 | 1.01 / 0.63 / 1.05 / 0.52 | 6 / 6 |
| revisions | 90 / 90 / 80 / 80 | 1.80 / 1.72 / 2.13 / 1.56 | 7 / 6 |

B = baseline, T = task-level, C = content-level. The full per-dataset table (tool calls, requests, time, overhead) is in `results/summary.md`.

![Efficiency vs correctness](results/plots/efficiency_vs_correctness.png)

All reused answers passed verification. The other accuracy differences come from agent errors on non-reused tasks.

**Noise:** a second identical baseline run differs per dataset by −26 % to +59 % in tokens and up to 10 points in accuracy (+3 % tokens and −2.5 points overall). The task-level effect is far outside this band. The content-level −12 % is not: in those runs the layer removed only 4.5 % of tool-output text.

### 3.2 Impact of the similarity threshold (all incoming tasks, model-free)

![Threshold sweep](results/plots/threshold_sweep.png)

At the calibrated thresholds the policy reuses **141 of 500 tasks with 0 wrong answers**. Lower τ merges hard negatives on tickets (18 wrong at τ = 0) and bugs (6 wrong at τ = 0.2). Ablation without the validation key (similarity only): even at τ = 0.95, wrong answers are reused on 6 of 10 datasets.

### 3.3 Content-level reuse

When every file of every scenario is read once in order, the layer removes 62 % of the text on code, 51 % on configs, 48 % on hosts, 45 % on revisions, 24 % on threads, and 0 % on logs. All 838 folds rebuild exactly. Online the agent mostly used `grep` or a single script instead of reading similar files one by one, so the layer removed only 4.5 % (most on code: 17 %, and revisions: 8–12 %).

### 3.4 Overhead vs savings

![Overhead vs savings](results/plots/overhead_vs_savings.png)

* **Task lookup:** about 0.4 ms per task, while each reuse saves a whole agent run (on average 136 k tokens and 9.5 s).
* **Content processing:** 1–8 ms per tool output, 0.2 % of completion time in total. It is pure overhead when nothing folds.

## 4. Discussion

**Q1. When is task reuse beneficial?** Task reuse pays off when requests repeat and the answer is fully determined by visible, normalisable fields. Docs, configs, hosts and citations are examples: 8–10 of 20 tasks were reused there. A validated duplicate skips the agent entirely, with zero requests and zero tool calls. As a result docs used 85 % fewer tokens. Citations accuracy rose from 70 % to 95 %, because the reused answers had already been verified.

**Q2. Is high similarity sufficient?** No.

* *docs:* `T-b7e9fb` and `H-4b14df` have J = 0.95 and differ only in "in **draft**" vs "in **force**", so the categories differ (policy-draft vs policy-final). The status class in the validation key rejects the match.
* *code (online):* `T-2f07ad` (SDK-1228) vs `H-bb78f4` (SDK-1570) have J = 1.00 once numbers are masked, but the answers differ. The scenario field in the key rejects the match.
* *tickets:* `T-c24ed9` and `H-fc4cec` have an equal key and differ in one sentence (password reset vs wrong clock), which changes the answer (R-02 vs R-12). Here J = 0.52 < τ = 0.70 rejects it.

**Q3. How does the threshold affect performance?** A lower τ finds more edited and paraphrased duplicates but merges hard negatives: on tickets, τ = 0.5 adds 7 reuses, 6 of them wrong. One threshold does not fit all datasets. Tickets needs about 0.7 and bugs is safe from 0.3, while datasets whose key fully decides the answer work best at τ = 0.

**Q4. When is content-level reuse effective?** It is effective when the agent reads many near-identical files one by one, as in code (62 % removed offline, 17 % online) and revisions. It gives nothing on logs: timestamps and request ids make every line differ exactly, so the diff is not shorter and the layer declines. It also gives little when the agent already avoids redundancy with `grep` or scripts.

**Q5. Which optimisation is more valuable?** Task-level reuse. It removes whole trajectories: −37 % tool calls, requests and time and −53 % tokens, with 100 % reuse precision. Content reuse only shortens outputs and depends on how the agent reads. Prefer task reuse for repetitive request streams with validatable fields; prefer content reuse when every task is new but the corpus is large and redundant.

**Q6. Limitations and an improvement.**

Limitations:

* Lexical similarity is not equivalence: paraphrases have J ≈ 0.2, while a one-word flip has J ≈ 0.95.
* Exact validation is conservative and loses some safe reuse.
* Estimates on short texts are noisy.
* On logs the MinHash work is pure overhead.

Improvement: extract the free-text decisive slot (e.g. the ticket cue) with a small classifier and add it to the validation key, so MinHash is used only for retrieval.

## 5. Reproduction

```sh
# repos side by side: ../Assignment2_COMP_580, ../Spartacus ; MinHash seed 580
cd solution
python offline.py calibrate && python offline.py sweep && python offline.py content
DS="tickets bugs docs citations hosts configs code revisions"
for c in baseline task content both; do python run.py --config $c --datasets $DS --limit 20 --vertex; done
python run.py --config baseline --tag _r2 --datasets $DS --limit 20 --vertex   # noise
python analyze.py          # results/summary.md, results/plots/
```

Without `--vertex`, `run.py` uses the Gemini API key in `GEMINI_API_KEY`. `run.py` is glue code only, because the harness provides no experiment runner; all reuse logic is in `minhash.py`, `policy.py` and `content.py`.
