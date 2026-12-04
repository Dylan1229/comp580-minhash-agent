"""MinHash signatures over 3-word shingles, and a banded LSH index to retrieve them.

    J(A, B) = |A ∩ B| / |A ∪ B|,   Pr[min h(A) = min h(B)] = J(A, B)

Each of the 128 hash functions is a universal hash h_i(x) = (a_i * x + b_i) mod p
applied to a 32-bit base hash of the shingle (blake2b, so it does not depend on
PYTHONHASHSEED). The coefficients come from a fixed seed, so signatures are
reproducible across runs and processes. The fraction of equal signature slots is an
unbiased estimate of the Jaccard similarity of the two shingle sets.

LSH splits the 128 slots into ``bands`` bands of ``rows`` rows; two items become
candidates when any band is identical. With b bands of r rows the probability of
becoming a candidate is 1 - (1 - J^r)^b, an S-curve whose midpoint is ~(1/b)^(1/r).
"""

import hashlib
import re
from collections import defaultdict

import numpy as np

NUM_PERM = 128
SHINGLE_K = 3
PRIME = (1 << 31) - 1          # Mersenne prime; a*x + b < 2^63 fits in uint64
MAX_HASH = np.uint64(PRIME)
SEED = 580

_TOKEN = re.compile(r"[a-z0-9]+")
_DIGITS = re.compile(r"\d+")
_HEXISH = re.compile(r"^[0-9a-f]{6,}$")


def tokens(text, mask_numbers=False):
    """Lower-case alphanumeric words; with ``mask_numbers`` every number becomes "0".

    Masking is for "is this the same text up to the numbers" questions (content reuse,
    paraphrased tasks with different dates); identity checks never rely on it.
    """
    toks = _TOKEN.findall(str(text).lower())
    if mask_numbers:
        toks = ["0" if (_HEXISH.match(t) and any(c.isdigit() for c in t)) else _DIGITS.sub("0", t)
                for t in toks]
    return toks


def shingles(text, k=SHINGLE_K, mask_numbers=False):
    """The set of k-word shingles; a text shorter than k words is one shingle."""
    toks = tokens(text, mask_numbers)
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def jaccard(a, b):
    """Exact Jaccard of two sets (used only to validate the estimator)."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _base_hash(shingle):
    return int.from_bytes(hashlib.blake2b(shingle.encode(), digest_size=4).digest(), "little")


class MinHasher:
    """128 universal hash functions with fixed coefficients; ``signature`` is the MinHash."""

    def __init__(self, num_perm=NUM_PERM, seed=SEED):
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.a = rng.integers(1, PRIME, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, PRIME, size=num_perm, dtype=np.uint64)

    def signature(self, shingle_set):
        """Per hash function, the minimum hash over the set: a vector of ``num_perm`` ints."""
        if not shingle_set:
            return np.full(self.num_perm, MAX_HASH, dtype=np.uint64)
        x = np.fromiter((_base_hash(s) for s in sorted(shingle_set)), dtype=np.uint64)
        # (num_perm, n) matrix of h_i(x_j); the minimum along each row is slot i.
        hashed = (np.outer(self.a, x) + self.b[:, None]) % MAX_HASH
        return hashed.min(axis=1)

    def of_text(self, text, mask_numbers=False):
        return self.signature(shingles(text, SHINGLE_K, mask_numbers))


def estimate(sig_a, sig_b):
    """Estimated Jaccard: the fraction of signature slots on which the two agree."""
    return float(np.mean(sig_a == sig_b))


class LSHIndex:
    """Banded LSH over MinHash signatures: ``query`` returns candidate keys, best first."""

    def __init__(self, num_perm=NUM_PERM, bands=32):
        assert num_perm % bands == 0, "bands must divide the signature length"
        self.bands, self.rows = bands, num_perm // bands
        self.buckets = [defaultdict(list) for _ in range(bands)]
        self.signatures = {}

    def _band_keys(self, sig):
        return [sig[i * self.rows:(i + 1) * self.rows].tobytes() for i in range(self.bands)]

    def add(self, key, sig):
        self.signatures[key] = sig
        for band, bkey in zip(self.buckets, self._band_keys(sig)):
            band[bkey].append(key)

    def candidates(self, sig):
        """Keys sharing at least one identical band with ``sig``."""
        found = []
        seen = set()
        for band, bkey in zip(self.buckets, self._band_keys(sig)):
            for key in band.get(bkey, ()):
                if key not in seen:
                    seen.add(key)
                    found.append(key)
        return found

    def query(self, sig, threshold=0.0):
        """[(key, estimated J)] for LSH candidates with J >= threshold, most similar first."""
        scored = [(key, estimate(sig, self.signatures[key])) for key in self.candidates(sig)]
        return sorted((s for s in scored if s[1] >= threshold), key=lambda s: -s[1])

    def __len__(self):
        return len(self.signatures)
