"""Task-level reuse: answer an incoming task from a verified one, or decline and run the agent.

The decision has three stages, and MinHash similarity alone is never enough:

1. Retrieve. The task's text (masked numbers, 3-word shingles) is MinHashed and looked
   up in an LSH index of every verified record. Records that share the task's
   *validation key* (an exact hash bucket) are added as candidates too, so a
   restyled duplicate that LSH misses can still be found and scored.
2. Validate. A candidate is the same item only if its validation key -- the visible,
   normalised fields that decide the answer (``INSTRUCTIONS.md`` -> Validation) --
   is equal to the task's. Hard negatives that flip one of those fields (another
   platform, frame, scenario, status word, year ...) die here however similar the
   text is.
3. Confirm. Where an answer-deciding slot lives only in free text (the ticket's cue,
   the bug's "Actual" story) a key match is necessary but not sufficient, so the
   candidate must also clear a per-dataset similarity threshold ``tau`` calibrated on
   history (``offline.py calibrate``). Where the key is sufficient by construction,
   ``tau`` is 0. If accepted candidates disagree on the answer, nothing is reused.

Only history (verified by construction) and tasks whose answers passed the verifier
(``add``) are ever indexed. Nothing under ``hidden/`` is read.
"""

import json
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field

from minhash import LSHIndex, MinHasher, estimate


# --------------------------------------------------------------------------
# normalisers (mirroring the rules stated in each INSTRUCTIONS.md)
# --------------------------------------------------------------------------
def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def norm_code(code):
    return re.sub(r"[^a-z0-9]", "", str(code or "").lower())


def norm_frame(frame):
    frame = str(frame or "").strip().lower()
    frame = re.sub(r"\.py::", ".", frame).replace("/", ".").replace("::", ".")
    return re.sub(r":\d+$", "", frame)


def norm_series(version):
    match = re.search(r"(\d+)\.(\d+)", str(version or ""))
    return "%s.%s" % match.groups() if match else norm(version)


def norm_exception(name):
    return str(name or "").strip().split(".")[-1].lower()


def norm_doi(doi):
    doi = str(doi or "").strip().lower()
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", doi)
    return re.sub(r"^doi:\s*", "", doi).rstrip(". ")


def norm_author(name):
    name = str(name).strip()
    if norm(name) in ("et al", "etal"):
        return ("et al", "")
    if "," in name:
        surname, given = [p.strip() for p in name.split(",", 1)]
    else:
        parts = name.split()
        surname, given = (parts[-1], " ".join(parts[:-1])) if len(parts) > 1 else (name, "")
    return (norm(surname), norm(given)[:1])


DOC_IDENT = re.compile(r"\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.I)
# Scanned in this order; the first class with a stem in the text wins (docs README).
DOC_STATUS = [("approved", r"approv|authori[sz]"), ("rejected", r"reject|declin"),
              ("request", r"request|pending"), ("resolved", r"resolv|closed"),
              ("open", r"ongoing|under investigation"), ("final", r"effective|in force"),
              ("draft", r"draft|for comment")]


def doc_status(text):
    text = str(text).lower()
    for name, stem in DOC_STATUS:
        if re.search(stem, text):
            return name
    return None


# --------------------------------------------------------------------------
# per-dataset specification: validation key, similarity text, answer, threshold
# --------------------------------------------------------------------------
@dataclass
class Spec:
    key: callable            # record -> hashable validation key (None = cannot validate)
    text: callable           # record -> text that is MinHashed
    answer: callable         # history record -> the answer object it carries
    tau: float               # minimum estimated Jaccard among key-equal candidates


def _corpus_spec():
    return Spec(key=lambda r: (norm_code(r.get("scenario")), norm(r.get("kind")), norm(r.get("target"))),
                text=lambda r: "%s\n%s" % (r.get("subject", ""), r.get("body", "")),
                answer=lambda h: h["answer"], tau=0.0)


def _citation_key(venues):
    def key(r):
        c = r.get("citation") or {}
        venue = norm(c.get("venue"))
        return (norm_doi(c.get("doi")), norm(c.get("title")),
                tuple(norm_author(a) for a in c.get("authors") or []),
                venues.get(venue, venue), str(c.get("year", "")).strip())
    return key


def _venue_map(env_dir):
    """Every spelling of a venue (name or abbreviation) -> its first abbreviation (db.json)."""
    path = os.path.join(env_dir, "db.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        db = json.load(handle)
    out = {}
    for venue in db.get("venues", []):
        canon = norm(venue["abbrev"][0])
        for alias in [venue["name"], *venue["abbrev"]]:
            out[norm(alias)] = canon
    return out


def make_spec(dataset, env_dir):
    if dataset == "tickets":
        return Spec(key=lambda r: (norm(r.get("product")), norm_code(r.get("error_code")), norm(r.get("platform"))),
                    text=lambda r: "%s\n%s" % (r.get("subject", ""), r.get("body", "")),
                    answer=lambda h: {"resolution_id": h["resolution_id"]}, tau=0.70)
    if dataset == "bugs":
        return Spec(key=lambda r: (norm_exception(r.get("exception")), norm_frame(r.get("top_frame")),
                                   norm_series(r.get("version"))),
                    text=lambda r: "%s\n%s\n%s" % (r.get("title", ""), r.get("body", ""), r.get("stacktrace", "")),
                    answer=lambda h: {"component": h["component"], "root_cause": h["root_cause"]}, tau=0.40)
    if dataset == "docs":
        def key(r):
            match = DOC_IDENT.search(r.get("title", ""))
            if not match:
                return None
            return (match.group(0).upper(), doc_status(r.get("title", "") + " " + r.get("body", "")))
        # duplicate_of must point at the history record itself.
        return Spec(key=key, text=lambda r: "%s\n%s" % (r.get("title", ""), r.get("body", "")),
                    answer=lambda h: {"category": h["category"], "duplicate_of": h["hid"]}, tau=0.0)
    if dataset == "citations":
        return Spec(key=_citation_key(_venue_map(env_dir)),
                    text=lambda r: "%s\n%s" % (r.get("raw", ""), json.dumps(r.get("citation"), sort_keys=True)),
                    answer=lambda h: h["verdict"], tau=0.0)
    return _corpus_spec()


# --------------------------------------------------------------------------
# the policy
# --------------------------------------------------------------------------
@dataclass
class Decision:
    answer: dict = None              # the reused answer, or None to run the agent
    source: str = None               # hid / tid the answer came from
    similarity: float = 0.0
    reason: str = ""
    candidates: int = 0
    seconds: float = 0.0             # lookup overhead
    best_rejected: list = field(default_factory=list)   # (source, sim, why) for the report


class TaskReusePolicy:
    def __init__(self, dataset, env_dir, tau=None, bands=32, use_key_bucket=True, validate=True,
                 minhasher=None):
        self.dataset = dataset
        self.spec = make_spec(dataset, env_dir)
        self.tau = self.spec.tau if tau is None else tau
        self.use_key_bucket = use_key_bucket
        self.validate = validate          # False = similarity-only ablation (unsafe)
        self.mh = minhasher or MinHasher()
        self.lsh = LSHIndex(bands=bands)
        self.records = {}                 # id -> (key, answer)
        self.by_key = defaultdict(list)   # validation key -> ids
        with open(os.path.join(env_dir, "history.jsonl"), encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rec = json.loads(line)
                    self._index(rec["hid"], rec, self.spec.answer(rec))

    def _index(self, rid, record, answer):
        key = self.spec.key(record)
        self.records[rid] = (key, answer)
        self.by_key[key].append(rid)
        self.lsh.add(rid, self.mh.of_text(self.spec.text(record), mask_numbers=True))

    def add(self, task, answer):
        """Index a task's answer. Call only after the verifier passed it."""
        self._index(task["tid"], task, answer)

    def lookup(self, task):
        start = time.perf_counter()
        decision = self._lookup(task)
        decision.seconds = time.perf_counter() - start
        return decision

    def _lookup(self, task):
        key = self.spec.key(task)
        sig = self.mh.of_text(self.spec.text(task), mask_numbers=True)
        cands = set(self.lsh.candidates(sig))
        if self.use_key_bucket and key is not None:
            cands.update(self.by_key.get(key, ()))
        scored = sorted(((rid, estimate(sig, self.lsh.signatures[rid])) for rid in cands),
                        key=lambda s: (-s[1], s[0]))
        accepted, rejected = [], []
        for rid, sim in scored:
            rkey, answer = self.records[rid]
            if self.validate and (key is None or rkey != key):
                rejected.append((rid, sim, "validation key differs"))
            elif sim < self.tau:
                rejected.append((rid, sim, "similarity below tau=%.2f" % self.tau))
            else:
                accepted.append((rid, sim, answer))
        d = Decision(candidates=len(scored), best_rejected=rejected[:3])
        if not accepted:
            d.reason = "no validated candidate" if scored else "no candidate"
            return d
        if len({json.dumps(a, sort_keys=True) for _, _, a in accepted}) > 1:
            d.reason = "validated candidates disagree"
            return d
        d.source, d.similarity, d.answer = accepted[0]
        d.reason = "reuse"
        return d
