# MinHash for Efficient Agent Trajectories

COMP 480/580, Assignment 2 · Fanjiang Ye (fy27)

Code: https://github.com/Dylan1229/comp580-minhash-agent

## 1. Summary

I implemented MinHash and LSH (`minhash.py`), a task-level reuse policy (`policy.py`) and a content-level reuse layer (`content.py`). I evaluated them with the unmodified Spartacus harness and the unmodified dataset verifiers, using `gemini-3.5-flash-lite`, on **8 datasets: tickets, bugs, docs, citations, hosts, configs, code, revisions**.

**Subset used.** No course API key was available. Following the TA's instruction to use a subset, every configuration was run on the **first 20 incoming tasks (by `seq`) of each of the 8 datasets**, which is 160 tasks per configuration. The model calls went through Vertex AI. The model-free analyses (threshold calibration and sweep, content-layer savings and losslessness) use **all** incoming tasks and all scenarios of all 10 datasets.

| configuration | accuracy | correct / wrong reuses | tool calls | model requests | input tokens | completion time | MinHash overhead |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 91.2 % | – | 1841 | 2001 | 21.72 M | 1525 s | – |
| task-level reuse | **93.8 %** | **60 / 0** | 1162 (−36.9 %) | 1262 (−36.9 %) | **10.30 M (−52.6 %)** | 966 s (−36.7 %) | 65 ms |
| content-level reuse | 90.0 % | – | 1885 (+2.4 %) | 2045 (+2.2 %) | 19.21 M (−11.6 %)* | 1599 s (+4.9 %) | 3.2 s |
| both | 92.5 % | 58 / 0 | 1203 (−34.7 %) | 1305 (−34.8 %) | 12.08 M (−44.4 %) | 1029 s (−32.5 %) | 2.1 s |

\*Not distinguishable from run-to-run noise: two identical baseline runs differ by up to ±59 % per dataset, and the layer itself removed only 4.5 % of the tool-output text (Sections 4.3–4.4).

Per task on average: baseline 11.5 tool calls, 12.5 requests, 136 k input tokens, 9.5 s; task-level reuse 7.3 calls, 7.9 requests, 64 k tokens, 6.0 s; content-level reuse 11.8, 12.8, 120 k, 10.0 s; both 7.5, 8.2, 76 k, 6.4 s.

Task-level reuse answered 60 of the 160 tasks without invoking the agent, and **none of those reused answers failed verification**. It roughly halves input tokens and cuts tool calls, requests and completion time by about a third, without reducing accuracy. Content-level reuse is lossless by construction and removes 45–62 % of the text when an agent reads near-duplicate files one by one. The real agent, however, mostly answered with `grep` or a single script, so the layer seldom had anything to fold. Its measured effect online is small and within noise.

## 2. Methodology and implementation

### 2.1 MinHash and LSH (`minhash.py`)

* **Shingles.** The text is lower-cased and split into alphanumeric words, and every 3 consecutive words form one shingle (a text shorter than 3 words is a single shingle). Numbers can optionally be masked to `0`, along with hex ids that contain a digit. Masking is used only when *searching* for similar text, never when checking that two items are the same.
* **Signature.** 128 universal hash functions `h_i(x) = (a_i·x + b_i) mod p`, with `p = 2^31−1`. Each `x` is a 32-bit blake2b hash of a shingle, so signatures do not depend on `PYTHONHASHSEED`. The coefficients `a_i, b_i` are drawn once from `numpy.random.default_rng(580)`. Slot `i` of the signature is `min_x h_i(x)`, and the estimated Jaccard is the fraction of equal slots. The whole min-hash computation is one vectorised `(128 × n)` numpy operation. Only standard hashing (`hashlib`) is used from libraries.
* **Accuracy.** On 200 random set pairs, the mean absolute error of the estimate against the exact Jaccard is 0.028 (theoretical std ≤ 1/(2·√128) ≈ 0.044). One signature of an 800-word text takes about 1 ms.
* **LSH.** 32 bands × 4 rows. Two items become candidates when any band is identical, which happens with probability `1−(1−J^4)^32`. The midpoint of this curve is J ≈ 0.42, so duplicates (J ≥ 0.6) are almost always retrieved and random pairs almost never are. `query` re-scores the candidates with the full signature.

### 2.2 Task-level reuse (`policy.py`): when is similarity sufficient for safe reuse?

MinHash estimates similarity, but **similarity is never on its own a reason to reuse an answer**. An incoming task is answered from a verified record only if it passes all three stages below. Otherwise the agent runs normally.

1. **Retrieve.** MinHash the task's text (3-word shingles, masked numbers) and query the LSH index of every verified record. Records whose *validation key* (stage 2) is equal to the task's key are added to the candidates by an exact hash lookup. This matters because a paraphrased duplicate shares only 15–35 % of its shingles with its source and LSH would miss it. Every candidate is scored with the MinHash estimate.
2. **Validate (exact).** A candidate is the same item only if its **validation key** equals the task's key. The key is the set of visible, normalised fields that decide the answer, taken from each dataset's `INSTRUCTIONS.md → Validation` section:

   | dataset | validation key (after normalisation) | τ |
   |---|---|---:|
   | tickets | product, error code (`E-1042` = `e1042`), platform | 0.70 |
   | bugs | exception class (no module), top frame (`a/b.py::f` = `a.b.f`, no line numbers), version series `major.minor` | 0.40 |
   | docs | identifier (`CHG-4412`, …), status *class* (approved = authorised, …) | 0 |
   | citations | DOI, title tokens, (surname, initial) author list, venue (mapped to its canonical abbreviation via `db.json`), year | 0 |
   | corpus datasets | scenario (`FLT-1234` = `flt1234`), request kind, target | 0 |

   This is what stops hard negatives that flip a decisive field, such as another platform, frame, scenario, status word or year. However similar their text is, their key differs.
3. **Confirm (similarity).** For tickets and bugs, one answer-deciding slot (the customer's "cue" or the bug's "Actual" story) exists *only in the free text*. For these two datasets an equal key is necessary but not sufficient, so the candidate must also clear a **threshold τ calibrated only on visible history**. Among history pairs that share a key, I took the highest similarity of any pair with *different* answers and added a margin. For tickets that maximum is 0.648, giving τ = 0.70. For bugs it is 0.328, giving τ = 0.40. For the other datasets the key fully determines the item, so τ = 0.
4. **Agree.** If several candidates pass and their answers disagree, nothing is reused.

**Indexing.** The index starts with `history.jsonl`. A new task's answer is added only after the dataset's `verify.py` has passed it, and reused answers are never re-added. This lets later duplicates of an *earlier incoming task* be reused as well. The answer that is stored is exactly the format the verifier expects; for `docs`, `duplicate_of` points at the matched history record. Nothing under `hidden/` is read by the policy or the content layer. `hidden/` is read only by the provided `verify.py`.

### 2.3 Content-level reuse (`content.py`)

`wrap_tools` passes the harness two tools named `read_file` and `bash`, through the harness's own `extra_tools` argument (the caller's tool wins on a name clash). They call the original tools and pass each output through a per-trajectory `ContentReuser`:

1. **Exact repeat.** The same output was returned earlier in this trajectory, so it is replaced by a one-line reference to that call.
2. **Near-duplicate file.** The output is MinHashed with masked numbers ("the same text up to the numbers") and looked up in an LSH index of earlier outputs that were shown *in full*. For up to 3 candidates with estimated J ≥ 0.6, an **exact** line diff (difflib) is computed on the *unmasked* text, and the output is replaced by "same as `<earlier call>` except these lines", in unified-diff hunks that carry this file's own line numbers. Masking only decides *which* earlier file to diff against. The diff itself is exact, so every changed number, identifier and configuration value appears verbatim.
3. **Quoted blocks** (mail threads). A run of at least 3 lines quoted with `> ` that copies lines the model was shown verbatim is replaced by one line, "lines a–b of this output are lines c–d of `<earlier call>`, each prefixed with `> `".

**Safety rules.** (a) Before a fold is returned, `reconstruct()` rebuilds the original output from the fold and the earlier outputs and checks that it is byte-identical. If it is not, the original output is returned. (b) A fold must be at most 70 % of the original length, otherwise there is not enough saving and the original is returned. (c) A fold only references outputs the model saw verbatim, never another fold, so references never chain. (d) Outputs shorter than 300 characters and error messages are never touched.

An example fold from `revisions` (2186 characters reduced to 500):

```
[reuse] this output (41 lines) equals the earlier output named on the next line except where listed. '@@ -a,b +c,d @@': that output's lines a..a+b-1 are replaced by the d '+' lines below (numbered as in this output). All other lines are identical.
base: read_file policy/v01.md (call #1)
@@ -3,1 +3,1 @@
+ 3	Revision: v02. Effective: 2023-04-04. Owner: Chief Compliance Officer.
@@ -25,1 +25,1 @@
+ 25	- **R2.** Requests under this policy are approved or declined within 2 working days of submission.
```

## 3. Experimental setup

* **Harness.** Spartacus and the dataset repository are used unmodified. Each task runs in a fresh working directory containing `INSTRUCTIONS.md`, `history.jsonl`, `task.json`, `db.json` (citations) and, for corpus datasets, the files of the task's scenario only. The settings are identical across configurations: same prompt (`run.py: PROMPT`), the six core tools plus `remember`, sub-agents disabled, at most 30 turns, temperature 0.4 (the harness default), and tasks processed in `seq` order.
* **Model access.** `gemini-3.5-flash-lite` on Vertex AI. `run.py --vertex` sends Spartacus' own Gemini request body to the Vertex endpoint with the gcloud credential. It changes neither the request nor the response handling.
* **Why extra files.** The harness ships no experiment runner and no hook for reuse, so `run.py` (glue that builds each working directory, calls the harness and the verifier and records metrics), `offline.py` and `analyze.py` sit next to the three required files. All reuse logic lives in the three required files.
* **Metrics** (per task, `results/runs/<config>/<dataset>.jsonl`):
  * accuracy: the `verify.py` exit code;
  * tool calls and model requests: counted through the harness's `on_event`;
  * input/output tokens: the provider's usage metadata;
  * completion time: wall-clock time from the start of the task to the end of the agent, *including* the MinHash lookup and all content processing, which are also reported separately as overhead. Verification time is excluded. The 8 datasets × 4 configurations ran as concurrent processes against the same endpoint, so absolute times include some API queueing that affects all configurations alike.
* **Scale and cost.** 4 configurations × 160 tasks, plus a repeated baseline for noise. In total about 86 M input tokens (about $27).

### Reproducing

```sh
# repositories side by side: ../Assignment2_COMP_580 and ../Spartacus (or set A2_REPO / SPARTACUS_HOME)
cd solution
python offline.py calibrate        # tau per dataset from history (no model calls)
python offline.py sweep            # reuse vs tau on all incoming tasks, graded by verify.py
python offline.py content          # content-layer savings + losslessness on every scenario
DS="tickets bugs docs citations hosts configs code revisions"
for c in baseline task content both; do
  python run.py --config $c --datasets $DS --limit 20 --vertex      # or GEMINI_API_KEY without --vertex
done
python run.py --config baseline --tag _r2 --datasets $DS --limit 20 --vertex   # noise estimate
python analyze.py                  # results/summary.md and results/plots/*.png
```

All randomness in my code is seeded: MinHash coefficients use seed 580, and blake2b hashing is deterministic. The LLM itself is not deterministic, which Section 4.3 quantifies.

## 4. Results

### 4.1 Per dataset (first 20 tasks each)

| dataset | config | n | acc % | reused (wrong) | tool calls | requests | input tokens | time s | MinHash overhead ms | Δtokens vs base |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tickets | baseline | 20 | 90.0 | 0 (0) | 200 | 220 | 2260447 | 165 | 0.0 | +0.0% |
| tickets | task | 20 | 80.0 | 4 (0) | 162 | 178 | 1046764 | 133 | 8.1 | -53.7% |
| tickets | content | 20 | 90.0 | 0 (0) | 201 | 221 | 1386344 | 166 | 274.6 | -38.7% |
| tickets | both | 20 | 85.0 | 3 (0) | 166 | 183 | 1177244 | 134 | 227.8 | -47.9% |
| bugs | baseline | 20 | 95.0 | 0 (0) | 213 | 233 | 4166104 | 172 | 0.0 | +0.0% |
| bugs | task | 20 | 90.0 | 6 (0) | 166 | 180 | 2913870 | 135 | 9.8 | -30.1% |
| bugs | content | 20 | 85.0 | 0 (0) | 248 | 268 | 5027969 | 210 | 705.5 | +20.7% |
| bugs | both | 20 | 95.0 | 6 (0) | 169 | 183 | 4015849 | 140 | 692.7 | -3.6% |
| docs | baseline | 20 | 90.0 | 0 (0) | 264 | 284 | 4353090 | 237 | 0.0 | +0.0% |
| docs | task | 20 | 95.0 | 10 (0) | 118 | 128 | 640316 | 96 | 11.2 | -85.3% |
| docs | content | 20 | 85.0 | 0 (0) | 255 | 275 | 2821340 | 211 | 606.4 | -35.2% |
| docs | both | 20 | 95.0 | 10 (0) | 119 | 129 | 1316182 | 96 | 278.2 | -69.8% |
| citations | baseline | 20 | 70.0 | 0 (0) | 310 | 330 | 6426338 | 266 | 0.0 | +0.0% |
| citations | task | 20 | 95.0 | 8 (0) | 202 | 214 | 2501829 | 202 | 6.6 | -61.1% |
| citations | content | 20 | 80.0 | 0 (0) | 290 | 310 | 4971633 | 267 | 646.6 | -22.6% |
| citations | both | 20 | 85.0 | 8 (0) | 184 | 196 | 2572090 | 179 | 383.1 | -60.0% |
| hosts | baseline | 20 | 100.0 | 0 (0) | 186 | 206 | 958696 | 145 | 0.0 | +0.0% |
| hosts | task | 20 | 100.0 | 9 (0) | 102 | 113 | 438243 | 78 | 7.1 | -54.3% |
| hosts | content | 20 | 100.0 | 0 (0) | 196 | 216 | 928630 | 181 | 202.2 | -3.1% |
| hosts | both | 20 | 100.0 | 9 (0) | 102 | 113 | 327114 | 79 | 73.2 | -65.9% |
| configs | baseline | 20 | 95.0 | 0 (0) | 183 | 203 | 742562 | 151 | 0.0 | +0.0% |
| configs | task | 20 | 100.0 | 10 (0) | 94 | 104 | 412661 | 77 | 8.0 | -44.4% |
| configs | content | 20 | 100.0 | 0 (0) | 199 | 219 | 896417 | 161 | 188.1 | +20.7% |
| configs | both | 20 | 100.0 | 10 (0) | 106 | 116 | 590562 | 96 | 107.7 | -20.5% |
| code | baseline | 20 | 100.0 | 0 (0) | 206 | 226 | 1014475 | 185 | 0.0 | +0.0% |
| code | task | 20 | 100.0 | 6 (0) | 142 | 156 | 627464 | 106 | 6.9 | -38.1% |
| code | content | 20 | 100.0 | 0 (0) | 210 | 230 | 1045394 | 186 | 198.0 | +3.0% |
| code | both | 20 | 100.0 | 6 (0) | 142 | 156 | 524946 | 139 | 123.0 | -48.3% |
| revisions | baseline | 20 | 90.0 | 0 (0) | 279 | 299 | 1799131 | 205 | 0.0 | +0.0% |
| revisions | task | 20 | 90.0 | 7 (0) | 176 | 189 | 1720117 | 138 | 7.2 | -4.4% |
| revisions | content | 20 | 80.0 | 0 (0) | 286 | 306 | 2131971 | 216 | 362.7 | +18.5% |
| revisions | both | 20 | 80.0 | 6 (0) | 215 | 229 | 1558822 | 166 | 263.4 | -13.4% |

Δtokens is relative to the baseline of the same dataset. The MinHash overhead is the total over the 20 tasks and is already included in the completion time.

![Input tokens by dataset](results/plots/by_dataset_input_tokens.png)

![Efficiency vs correctness](results/plots/efficiency_vs_correctness.png)

Every one of the 60 reused answers passed its verifier (58 in the combined configuration). Most of the remaining accuracy differences are agent errors on non-reused tasks, and the run-to-run noise below is of the same size. Citations shows the clearest gain: task-level reuse raised accuracy from 70 % to 95 %, because 8 of its 20 tasks were answered from verified records instead of by an agent that makes mistakes on the five-field comparison.

### 4.2 Impact of the similarity threshold (model-free, all incoming tasks)

![Threshold sweep](results/plots/threshold_sweep.png)

`offline.py sweep` runs the policy over **all** incoming tasks of all 10 datasets, using history as the only index, for τ ∈ {0, 0.2, …, 1}, and grades every reused answer with `verify.py`. With the validation key in place, only tickets and bugs ever reuse a wrong answer. Tickets merges cue-flipped hard negatives at τ ≤ 0.5 (18 wrong reuses at τ = 0). Bugs merges same-key, different-story reports at τ ≤ 0.2. Above the calibrated thresholds (0.70 and 0.40) there are 0 wrong reuses on every dataset. Recall falls steadily as τ rises: exact and reformatted duplicates survive τ = 1, edited ones (J ≈ 0.55–0.85) are lost around τ = 0.8, and paraphrases (J ≈ 0.1–0.4) are found only through the key bucket when τ = 0. With the calibrated defaults, the policy reuses **141 of the 500 incoming tasks (all 10 datasets) with 0 wrong answers**.

**Online evidence.** In the real task-level runs, 48 of the 100 non-reused tasks had a retrieved candidate with estimated J ≥ 0.5 that the policy refused, and 16 had one with J ≥ 0.85. The agent then solved 42 of those 48 correctly. The most extreme case is `code` task `T-2f07ad` (*"SDK-1228: which adapter uses a different timeout"*) against history `H-bb78f4` (*"SDK-1570: …"*). Their estimated J is **1.00**, because number masking makes the two scenario ids identical, but the verified answer for SDK-1570 (`checkout.py`, 5 s) would fail on SDK-1228 (`square.py`, 60 s). The scenario field in the validation key rejected it.

The threshold study is model-free on purpose. τ only changes *which tasks are reused*, and that decision is deterministic and graded by `verify.py`. Every additional reuse saves one agent run (about 136 k tokens and 9.5 s on average here), and every wrong reuse costs one failed task. Sweeping τ online would only add LLM noise.

**Ablation: similarity alone.** The same LSH retrieval, but with no validation key and the best match accepted if its estimated J ≥ τ (reused / wrong, all incoming tasks):

| τ | tickets | bugs | docs | citations | hosts | configs | code | threads | revisions | logs |
|---:|---|---|---|---|---|---|---|---|---|---|
| 0.80 | 7 / 2 | 13 / 4 | 17 / 8 | 24 / 11 | 10 / 4 | 8 / 2 | 11 / 5 | 7 / 2 | 11 / 5 | 11 / 5 |
| 0.90 | 7 / 0 | 6 / 0 | 12 / 3 | 16 / 4 | 8 / 2 | 7 / 1 | 7 / 2 | 6 / 2 | 6 / 1 | 8 / 3 |
| 0.95 | 7 / 0 | 6 / 0 | 8 / 0 | 15 / 3 | 8 / 2 | 6 / 0 | 7 / 2 | 6 / 2 | 6 / 1 | 7 / 2 |

Even at τ = 0.95, similarity alone reuses wrong answers on 6 of 10 datasets. On the corpus datasets the same question asked about *another scenario* is textually almost identical, and on citations a one-token flip of the year or an initial changes the verdict. No threshold is both safe and useful without the validation key.

### 4.3 Run-to-run noise

To separate real effects from LLM variance, the baseline was run a second time with identical settings:

| dataset | baseline acc % (run 1 / run 2) | baseline input tokens (run 1 / run 2) | token diff between runs |
|---|---|---|---:|
| tickets | 90 / 85 | 2260447 / 2042691 | -9.6% |
| bugs | 95 / 85 | 4166104 / 6601192 | +58.5% |
| docs | 90 / 95 | 4353090 / 3213724 | -26.2% |
| citations | 70 / 65 | 6426338 / 5974870 | -7.0% |
| hosts | 100 / 100 | 958696 / 855249 | -10.8% |
| configs | 95 / 95 | 742562 / 707564 | -4.7% |
| code | 100 / 100 | 1014475 / 1107814 | +9.2% |
| revisions | 90 / 85 | 1799131 / 1897054 | +5.4% |

Two identical baseline runs differ by **−26 % to +59 % in input tokens per dataset** and by up to 10 points in accuracy (20 tasks per dataset). Over all 160 tasks they differ by +3.1 % in tokens (21.72 M vs 22.40 M) and by 2.5 points in accuracy (91.2 % vs 88.8 %). Any per-dataset difference smaller than this band cannot be attributed to a method. The task-level effect (−53 % tokens overall, 60 agent runs removed by construction) is far outside the band. The content-level difference (−11.6 % overall) is *not* a reliable effect: in those same runs the layer removed only 4.5 % of the tool-output text (Section 4.4), so most of the observed difference is trajectory variance.

### 4.4 Content-level reuse

**What the layer can save** (`offline.py content`: every file of every scenario read once, in sorted order; every fold rebuilt and checked byte for byte):

| dataset | files | folded | text removed | overhead per file |
|---|---:|---:|---:|---:|
| code | 283 | 139 | 62.1 % | 1.1 ms |
| configs | 212 | 164 | 51.3 % | 0.8 ms |
| hosts | 175 | 151 | 48.4 % | 1.3 ms |
| revisions | 198 | 167 | 44.7 % | 0.9 ms |
| threads | 710 | 217 | 23.5 % | 0.6 ms |
| logs (control) | 181 | 0 | 0.0 % | 2.9 ms |

All 838 folds reconstruct their original output exactly.

**What it removed in the real runs:**

| dataset | config | tool outputs | exact repeats | diff folds | quote folds | tool-output chars in | chars shown | removed % | processing ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tickets | content | 106 | 4 | 0 | 0 | 604613 | 602542 | 0.3 | 275 |
| tickets | both | 91 | 6 | 1 | 0 | 499023 | 489329 | 1.9 | 220 |
| bugs | content | 88 | 0 | 0 | 0 | 1812035 | 1812035 | 0.0 | 705 |
| bugs | both | 62 | 3 | 0 | 0 | 1718091 | 1593696 | 7.2 | 682 |
| docs | content | 129 | 6 | 0 | 0 | 1437665 | 1252643 | 12.9 | 606 |
| docs | both | 66 | 2 | 0 | 0 | 623493 | 622200 | 0.2 | 268 |
| citations | content | 152 | 0 | 0 | 0 | 1682012 | 1682012 | 0.0 | 647 |
| citations | both | 106 | 9 | 0 | 0 | 953369 | 949560 | 0.4 | 375 |
| hosts | content | 118 | 6 | 2 | 0 | 382206 | 374503 | 2.0 | 202 |
| hosts | both | 54 | 0 | 0 | 0 | 101740 | 101740 | 0.0 | 64 |
| configs | content | 116 | 4 | 8 | 0 | 358537 | 344463 | 3.9 | 188 |
| configs | both | 62 | 0 | 2 | 0 | 176357 | 173485 | 1.6 | 100 |
| code | content | 118 | 4 | 16 | 0 | 377747 | 314904 | 16.6 | 198 |
| code | both | 83 | 3 | 7 | 0 | 215654 | 190596 | 11.6 | 116 |
| revisions | content | 170 | 0 | 50 | 0 | 701250 | 643378 | 8.3 | 363 |
| revisions | both | 126 | 5 | 32 | 0 | 530534 | 467508 | 11.9 | 256 |

Over all runs with the content layer on, it removed 4.5 % (content only) and 4.8 % (both) of the tool-output characters.

The online saving is much smaller than the offline potential because of how the agent actually works. Recorded trajectories show that it rarely reads a series of similar files. For `hosts` it wrote one Python script that parsed all the inventories; for `configs` it ran one `grep` loop over all environments. Neither produces a near-duplicate output to fold. The layer *does* fire when the agent walks a series of files: in a `revisions` trajectory that read `v08` and then `v01…v07` in turn, the seven later reads were folded to 27–61 % of their size. Every one of those folds was lossless. There were 12 tasks where the content-only run failed but the baseline passed. In 8 of them no fold happened at all, and in 3 the only folds were exact-repeat references to a file the model had already read in the same trajectory, so those failures are agent variance, not information lost to the layer. The remaining one (a `revisions` task with 7 diff folds) passed when it was rerun with the same configuration. The token differences between the `content` and `baseline` configurations (for example −39 % on tickets, where the layer removed only 0.3 % of the text) are therefore run-to-run variation, not an effect of the layer.

### 4.5 Overhead vs savings

![Overhead vs savings](results/plots/overhead_vs_savings.png)

A task lookup costs about 0.1–0.4 ms (65 ms over 160 tasks), while every reused task saves an entire agent run of about 8–15 s and about 130 k input tokens. Content processing costs about 1–8 ms per tool output, scaling with the output size: MinHash over a 130 k-character `history.jsonl` is the most expensive case. That totals 2–3 s over 160 tasks, under 0.3 % of the completion time, but on datasets where nothing is folded it is pure overhead.

## 5. Discussion

**Q1. When is task reuse beneficial?** It pays off when the request stream contains genuine repeats and the answer is a pure function of fields that are visible and can be normalised. This holds for all eight datasets used here, and it is strongest for those with the most duplicates, docs, configs, hosts and citations, where 8–10 of 20 tasks were reused. Once a duplicate is identified *and validated*, the agent never runs: zero model requests, zero tool calls, and a lookup well under a millisecond against 8–15 s and about 130 k tokens for the agent. That is why docs saved 85 % of its input tokens and hosts 54 %. The benefit is larger still when the agent is unreliable on the task (citations: 70 % → 95 %), because a reused answer has already been verified. It also helps that the index grows with verified answers, so a duplicate of an *earlier incoming* task is caught too.

**Q2. Is high similarity sufficient?** No. In `docs`, task `T-b7e9fb` and history record `H-4b14df` are both titled *"POL-534: policy for the Payroll Gateway"* and differ only in two words: "in **force**" vs "in **draft**". Their estimated Jaccard is **0.95**, yet the answers are `policy-final` vs `policy-draft`, and the duplicate pointer differs too. A similarity-only policy with τ = 0.85 reuses the wrong answer. My policy rejects it at stage 2, because the status class (final ≠ draft) is part of the validation key. The opposite case is `tickets` task `T-c24ed9` against `H-fc4cec`. They agree on *every* structured field (PixelForge, E-4133, macOS), share the opening, closing and signature, and differ in one sentence: "IT forced a password reset" vs "the laptop battery was swapped and the clock came back wrong". That one sentence changes the resolution from R-02 to R-12, and the pair has J = 0.52. Here the key is equal, so the threshold calibrated on history (τ = 0.70, above the 0.648 maximum of any different-answer pair in history) is what rejects it.

**Q3. How does the threshold affect performance?** Lowering τ finds more edited and paraphrased duplicates but starts merging hard negatives (Section 4.2). On tickets, τ = 0.5 reuses 7 more tasks than τ = 0.7, and 6 of those 7 are wrong. A single global threshold does not work. Tickets needs about 0.7, because its hard negatives sit at J ≈ 0.5–0.65 under an equal key. Bugs is safe from 0.3, because same-key different-story reports stay below 0.33. For docs, citations and every corpus dataset the validation key is already sufficient, so τ = 0 maximises recall with no wrong reuse; a high τ only throws away paraphrased duplicates. For citations in particular, re-styled duplicates share only about 30 % of their shingles. The threshold therefore has to be set per dataset, and it is only safe in combination with exact validation of the decisive fields. Calibrating it on the verified history (the largest similarity of a same-key, different-answer pair, plus a margin) needs no hidden labels.

**Q4. When is content-level reuse effective?** In the online runs the clearest case is `code`, where the layer removed 16.6 % (content only) and 11.6 % (both) of the tool-output text, followed by `revisions` (8–12 %), because agents there read adapters or revisions one after another. It helps when the agent reads *many near-identical files individually* and the files differ in only a few exact lines. Examples are `code` adapters (62 % removed offline), `configs` environments (51 %), `hosts` inventories (48 %) and successive `revisions` (45 %), and in the online runs, `revisions`, where agents walk the versions. It gives nothing on `logs`, the control: every line carries a timestamp or request id, so the masked MinHash calls two hosts' logs near-duplicates (J > 0.95) while the exact diff is as long as the file. The layer therefore declines every fold, and its MinHash work becomes pure overhead. The layer also gives little when the agent already avoids redundancy itself, with `grep` over all files or a parsing script; this is what happened on hosts and configs online. On record datasets it can only catch exact repeats, such as re-reading `history.jsonl`. The biggest token cost there is the *first* read of `history.jsonl`, which is then re-sent on every later turn, and no fold can remove a first read.

**Q5. Which optimisation is more valuable?** Task-level reuse, by a wide margin, in this setting. It is the only mechanism that removes whole trajectories (−37 % tool calls and requests, −53 % input tokens, −37 % time), its precision was 100 % (60/60), and accuracy went *up*. Content-level reuse is lossless and cheap, but it only shortens tool outputs; it removes no tool call or request. Its savings depend on how the agent chooses to read, and online they were small. I would choose task reuse whenever requests repeat and the answer depends on fields that can be validated: support, triage and audit queues. I would choose content reuse when every task is new but the agent has to work through large, highly redundant corpora file by file, such as config fleets, versioned documents or copy-pasted code, especially with long contexts in which each saved token is re-billed on every later turn. The two are complementary: in the combined configuration, task reuse removes the repeat tasks and content reuse shortens the reads of the remaining ones.

**Q6. Limitations and one improvement.** (i) Lexical similarity is not semantic equivalence. Paraphrases of the same ticket have J ≈ 0.2, while a one-word status flip has J ≈ 0.95. MinHash therefore needs a dataset-specific validator, and a field that only the free text expresses (the cue) cannot be validated exactly, so recall has to be traded for safety. (ii) Equivalence can depend on state the text does not show, such as a scenario whose files changed since the answer was verified; a stale verified answer would still be reused. (iii) Exact validation is conservative. `citations` task `T-aeee29` and `H-29571f` have J = 1.00 (masked) and differ only in the cited year, 2023 vs 2025. The key rejects the match, although both years are wrong against the record (2024), so the stored verdict would in fact have been correct. Safety is bought with some lost reuse. (iv) On short texts the 3-shingle sets are small and the 128-slot estimate is noisy (±0.04–0.1), right where the hard-negative band lies. (v) Overhead can exceed the savings. Logs are similar up to numbers but not compressible, so every fold attempt is wasted, and hashing very large outputs costs milliseconds for nothing. **Improvement:** make reuse semantic and checkable. Extract the decisive slots from free text, for example map the ticket body to a cue label with a small classifier or one cheap LLM call, and include them in the validation key. MinHash then only does candidate retrieval, and equivalence is decided on structured slots. That would recover the paraphrased duplicates (J ≈ 0.2) that are currently given up, without admitting cue-flipped hard negatives. For content reuse, a cheap compressibility check before the diff (for example the fraction of lines that are byte-identical) would skip log-like files immediately.

## 6. Files

| file | purpose |
|---|---|
| `minhash.py` | shingles, MinHash signatures (128 hashes), Jaccard estimate, banded LSH |
| `policy.py` | task-level reuse policy (retrieve → validate → confirm → agree), verified-only index |
| `content.py` | content-level reuse (exact / diff / quote folds), losslessness check, tool wrappers |
| `run.py` | experiment runner on the unmodified harness and verifiers (`--vertex`, `--limit`, `--dry-run`) |
| `offline.py` | model-free calibration, threshold sweep, content-layer check |
| `analyze.py` | tables (`results/summary.md`) and plots (`results/plots/`) |
| `results/runs/` | one JSON line per task and configuration (metrics, answer, verifier output, tool trace) |
