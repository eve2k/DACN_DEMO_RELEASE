"""Exact matches and deterministic MinHash candidate search for Vietnamese texts."""
import re
from functools import lru_cache
from itertools import combinations
from zlib import crc32

import numpy as np
from tqdm import tqdm

SPLITS = ("train", "val", "test")
NGRAM = 5
BANDS = 16
ROWS = 6
MIN_SENTENCE = 8
THRESHOLD = 0.8


def keys(text, segmented):
    text = text.casefold()
    tokens = text.split()
    yield "clean", text
    yield "segmented", segmented.casefold()
    yield "prefix", " ".join(tokens[:20])
    yield "suffix", " ".join(tokens[-20:])
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if len(sentence.split()) >= MIN_SENTENCE:
            yield "sentence", sentence


def shingles(text):
    tokens = text.casefold().split()
    return {" ".join(tokens[i:i+NGRAM]) for i in range(max(1, len(tokens)-NGRAM+1))}


def signatures(texts, seed):
    """96 affine permutations over hashed word shingles. Verify hits on original strings."""
    rng = np.random.default_rng(seed)
    a, b = rng.integers(1, 2**32, (2, BANDS*ROWS), dtype=np.uint64)
    prime = np.uint64(4294967311)
    result = np.empty((len(texts), BANDS*ROWS), dtype=np.uint64)
    for i, text in enumerate(tqdm(texts, desc="MinHash", mininterval=5)):
        values = np.fromiter((crc32(s.encode()) for s in shingles(text)), dtype=np.uint64)
        result[i] = ((values[:, None] * a + b) % prime).min(axis=0)
    return result


def near_pairs(texts, seed):
    sig = signatures(texts, seed)
    candidates = set()
    for start in range(0, sig.shape[1], ROWS):
        buckets = {}
        for i, row in enumerate(sig[:, start:start+ROWS]):
            buckets.setdefault(row.tobytes(), []).append(i)
        for ids in buckets.values():
            if len(ids) > 1:
                candidates.update(combinations(ids, 2))

    @lru_cache(maxsize=4096)
    def grams(i):
        return shingles(texts[i])

    hits = []
    for i, j in tqdm(sorted(candidates), desc="Verify Jaccard", mininterval=5):
        left, right = grams(i), grams(j)
        if min(len(left), len(right)) < THRESHOLD * max(len(left), len(right)):
            continue
        common = len(left & right)
        score = common / (len(left) + len(right) - common)
        if score >= THRESHOLD:
            hits.append((i, j, score))
    return hits, len(candidates)


class Components:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1]*n

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def merge(self, i, j):
        a, b = self.root(i), self.root(j)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def components(frame, pairs):
    graph = Components(len(frame))
    first = {}
    for i, (text, segmented) in enumerate(zip(frame.clean_text, frame.segmented_text)):
        for key in keys(text, segmented):
            graph.merge(i, first.setdefault(key, i))
    for i, j, _ in pairs:
        graph.merge(i, j)
    return np.array([graph.root(i) for i in range(len(frame))])


def audit(frame, membership, pairs):
    """Count distinct rows on the right of each split pair with a left-side match."""
    indexes = {s: {} for s in SPLITS}
    for i, (text, seg) in enumerate(zip(frame.clean_text, frame.segmented_text)):
        idx = indexes[membership[i]]
        for key in keys(text, seg):
            idx.setdefault(key, []).append(i)
    report = {}
    for left, right in combinations(SPLITS, 2):
        counts = {k: set() for k in ("clean", "segmented", "prefix", "suffix", "sentence", "near")}
        for key, rows in indexes[right].items():
            if key in indexes[left]:
                counts[key[0]].update(rows)
        for i, j, _ in pairs:
            if membership[i] == left and membership[j] == right:
                counts["near"].add(j)
            if membership[j] == left and membership[i] == right:
                counts["near"].add(i)
        report[f"{left}_{right}"] = {k: len(v) for k, v in counts.items()}
    return report


def cached_pairs(frame, seed, directory):
    from hashlib import sha256

    texts = frame.clean_text.tolist()
    version = f"v1:{seed}:{NGRAM}:{BANDS}:{ROWS}:{THRESHOLD}"
    key = sha256((version + "\0" + "\0".join(texts)).encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"minhash_{key}.npz"
    if not path.exists():
        hits, count = near_pairs(texts, seed)
        np.savez_compressed(path, hits=np.asarray(hits).reshape(-1, 3), count=count)
    with np.load(path, allow_pickle=False) as data:
        return [(int(i), int(j), float(v)) for i, j, v in data["hits"]], int(data["count"])
