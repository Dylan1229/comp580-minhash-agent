"""Content-level reuse: fold tool outputs that repeat what the agent has already seen.

Within one trajectory every tool output passes through ``ContentReuser.process``:

1. Exact repeat. The same text was returned before -> a one-line reference.
2. Near-duplicate file. The output is MinHashed (3-word shingles, numbers masked, so
   "the same text up to the numbers" counts as similar) and looked up in an LSH index
   of earlier outputs that were shown *in full*. For the most similar candidates
   (estimated J >= ``tau``) an exact line diff is computed on the unmasked text; the
   output becomes "same as <earlier> except these lines". Masking is only used to
   *find* a base; the diff is exact, so every number, id and config value that
   differs is shown verbatim.
3. Quoted blocks. Runs of ``> ``-quoted lines (mail replies) that copy lines the
   agent was shown verbatim are replaced by one reference line per run.

Safety: a fold is returned only if (a) ``reconstruct`` rebuilds the exact original
from it and (b) it is at most ``max_ratio`` of the original length. Otherwise the
original output is returned unchanged. Folds only ever reference outputs the model
was shown verbatim, never another fold.
"""

import hashlib
import re
import time

from minhash import LSHIndex, MinHasher, shingles

NUMBERED = re.compile(r"^(\d+)\t(.*)$")
TAG = "[reuse]"


def _split(text):
    """(content lines, numbered?) -- read_file output is 'N<TAB>line'."""
    lines = text.split("\n")
    parsed = [NUMBERED.match(l) for l in lines]
    if lines and all(parsed) and [int(m.group(1)) for m in parsed] == list(range(1, len(lines) + 1)):
        return [m.group(2) for m in parsed], True
    return lines, False


def _join(lines, numbered):
    if numbered:
        return "\n".join("%d\t%s" % (n, l) for n, l in enumerate(lines, 1))
    return "\n".join(lines)


def _quote(line, depth):
    for _ in range(depth):
        line = "> " + line if line else ">"
    return line


def _unquote(line):
    """(depth, content) of a mail-quoted line."""
    depth = 0
    while line.startswith(">"):
        if line == ">":
            return depth + 1, ""
        if not line.startswith("> "):
            break
        line, depth = line[2:], depth + 1
    return depth, line


class ContentReuser:
    def __init__(self, tau=0.6, max_ratio=0.7, min_chars=300, min_quote_lines=3, bands=32):
        self.tau, self.max_ratio, self.min_chars = tau, max_ratio, min_chars
        self.min_quote_lines = min_quote_lines
        self.mh = MinHasher()
        self.lsh = LSHIndex(bands=bands)
        self.shown = {}        # label -> (content lines, numbered) of outputs shown in full
        self.verbatim = {}     # content line -> [(label, index)] of lines shown verbatim
        self.exact = {}        # sha1 of output -> label of its first appearance
        self.seconds = 0.0
        self.stats = {"outputs": 0, "exact": 0, "diff": 0, "quote": 0,
                      "chars_in": 0, "chars_out": 0}
        self._n = 0
        self.log = []          # (call label, kind, chars in, chars out) for the report

    # ------------------------------------------------------------------ api
    def process(self, tool, arg, text):
        """Return what the model should see for this tool output (``text`` or a fold)."""
        start = time.perf_counter()
        self._n += 1
        label = "%s %s (call #%d)" % (tool, arg, self._n)
        out = self._process(label, text)
        kind = "none" if out == text else out.split(" ", 2)[1] if out.startswith(TAG) else "fold"
        self.log.append((label, kind, len(text), len(out)))
        self.seconds += time.perf_counter() - start
        self.stats["outputs"] += 1
        self.stats["chars_in"] += len(text)
        self.stats["chars_out"] += len(out)
        return out

    def _process(self, label, text):
        if len(text) < self.min_chars or text.startswith(("ERROR", "BLOCKED")):
            return text
        digest = hashlib.sha1(text.encode()).hexdigest()
        if digest in self.exact:
            self.stats["exact"] += 1
            return "%s identical to the output of %s shown earlier; nothing differs." % (
                TAG, self.exact[digest])
        self.exact[digest] = label
        lines, numbered = _split(text)

        fold = self._diff_fold(label, lines, numbered, text)
        if fold:
            self.stats["diff"] += 1
            return fold
        fold, kept = self._quote_fold(label, lines, numbered, text)
        if fold:
            self.stats["quote"] += 1
            self._register(label, lines, numbered, kept)
            return fold
        self._register(label, lines, numbered, range(len(lines)))
        return text

    # ---------------------------------------------------------- bookkeeping
    def _register(self, label, lines, numbered, verbatim_idx):
        self.shown[label] = (lines, numbered)
        for i in verbatim_idx:
            if lines[i].strip():
                self.verbatim.setdefault(lines[i], []).append((label, i))
        if len(set(verbatim_idx)) == len(lines):   # only full displays can be diff bases
            sig = self.mh.signature(shingles("\n".join(lines), mask_numbers=True))
            self.lsh.add(label, sig)

    def _ok(self, fold, text):
        return len(fold) <= self.max_ratio * len(text) and reconstruct(fold, self.shown) == text

    # ---------------------------------------------------- near-duplicate diff
    def _diff_fold(self, label, lines, numbered, text):
        if not len(self.lsh):
            return None
        sig = self.mh.signature(shingles("\n".join(lines), mask_numbers=True))
        best = None
        for base, sim in self.lsh.query(sig, self.tau)[:3]:
            fold = render_diff(label, base, self.shown[base][0], lines, numbered, sim)
            if self._ok(fold, text) and (best is None or len(fold) < len(best)):
                best = fold
        return best

    # ------------------------------------------------------- quoted blocks
    def _quote_fold(self, label, lines, numbered, text):
        out, kept, i, folded = [], [], 0, False
        while i < len(lines):
            depth, content = _unquote(lines[i])
            run = self._match(lines, i, depth) if depth else None
            if run:
                base, j, n = run
                first = i + 1
                out.append((first, "%s lines %d-%d of this output are lines %d-%d of %s, each prefixed with '%s'"
                            % (TAG, first, first + n - 1, j + 1, j + n, base, "> " * depth)))
                i += n
                folded = True
            else:
                out.append((i + 1, lines[i]))
                kept.append(i)
                i += 1
        if not folded:
            return None, None
        if numbered:
            fold = "\n".join("%d\t%s" % (n, l) for n, l in out)
        else:
            fold = "\n".join(l for _, l in out)
        fold = "%s some quoted blocks below repeat text shown earlier (%d lines in full).\n%s" % (
            TAG, len(lines), fold)
        return (fold, kept) if self._ok(fold, text) else (None, None)

    def _match(self, lines, i, depth):
        """Longest run from line i, at one quote depth, copying verbatim-shown lines."""
        _, first = _unquote(lines[i])
        best = None
        for base, j in self.verbatim.get(first, ()):
            src = self.shown[base][0]
            n = 0
            while (i + n < len(lines) and j + n < len(src)
                   and _quote(src[j + n], depth) == lines[i + n]):
                n += 1
            if n >= self.min_quote_lines and (best is None or n > best[2]):
                best = (base, j, n)
        return best


def render_diff(label, base, old, new, numbered, sim):
    """'Same as <base> except': unified-style hunks with no context lines.

    ``@@ -a,b +c,d @@`` means: the b earlier lines starting at line a are replaced by
    the d lines that follow. The earlier lines are not repeated -- the model already
    has them -- and the new lines carry this output's own line numbers.
    """
    import difflib
    sm = difflib.SequenceMatcher(None, old, new, autojunk=False)
    hunks = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        hunks.append("@@ -%d,%d +%d,%d @@" % (i1 + 1, i2 - i1, j1 + 1, j2 - j1))
        hunks += [("+ %d\t%s" % (j + 1, new[j])) if numbered else "+ %s" % new[j] for j in range(j1, j2)]
    head = ("%s this output (%d lines) equals the earlier output named on the next line except where "
            "listed. '@@ -a,b +c,d @@': that output's lines a..a+b-1 are replaced by the d '+' lines "
            "below%s. All other lines are identical.\nbase: %s\n"
            % (TAG, len(new), " (numbered as in this output)" if numbered else "", base))
    return head + "\n".join(hunks)


def reconstruct(fold, shown):
    """Rebuild the exact original output from a fold (the losslessness check)."""
    first, _, body = fold.partition("\n")
    if " identical to the output of " in first and "\n" not in fold:
        return None   # exact repeats are checked by hash, not rebuilt
    if first.startswith(TAG + " this output ("):
        base_line, _, hunks = body.partition("\n")
        base = base_line[len("base: "):]
        old, numbered = shown[base][0], " (numbered as in this output)" in first
        new, pos = [], 0
        for line in hunks.split("\n") if hunks else []:
            m = re.match(r"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@$", line)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                new += old[pos:a - 1]
                pos = a - 1 + b
            elif line.startswith("+ "):
                new.append(NUMBERED.match(line[2:]).group(2) if numbered else line[2:])
        new += old[pos:]
        return _join(new, numbered)
    if first.startswith(TAG + " some quoted blocks"):
        lines, numbered = body.split("\n"), None
        out = []
        for line in lines:
            m = NUMBERED.match(line)
            numbered = bool(m) if numbered is None else numbered
            content = m.group(2) if (numbered and m) else line
            q = re.match(r"^\[reuse\] lines \d+-\d+ of this output are lines (\d+)-(\d+) of (.+), "
                         r"each prefixed with '((?:> )+)'$", content)
            if q:
                src = shown[q.group(3)][0][int(q.group(1)) - 1:int(q.group(2))]
                out += [_quote(s, len(q.group(4)) // 2) for s in src]
            else:
                out.append(content)
        return _join(out, numbered)
    return None


def wrap_tools(core, reuser):
    """Spartacus Tool objects named read_file and bash whose outputs pass through ``reuser``.

    Passed as ``extra_tools``, they replace the core tools of the same name (the
    harness lets the caller's tools win on a name clash), so the harness is unchanged.
    """
    from spartacus.tools import Tool
    by_name = {t.name: t for t in core}
    read, bash = by_name["read_file"], by_name["bash"]

    def read_file(path):
        return reuser.process("read_file", path, read.run(path))

    def run_bash(command, timeout="120"):
        return reuser.process("bash", "`%s`" % command[:80], bash.run(command, timeout))

    return [Tool("read_file", read.spec, read_file), Tool("bash", bash.spec, run_bash)]
