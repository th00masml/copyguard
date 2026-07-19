"""Empirical validation of the copy constraint against a real subword vocabulary.

Two things are measured, both without model weights -- the constraint is a property
of the tokenizer vocabulary and the source text, not of the network:

  1. CORRECTNESS (differential test). `CopySpan` maintains its candidate offsets
     incrementally. We check it against a deliberately naive brute-force reference
     that recomputes the answer from scratch by rescanning the source at every step.
     Any divergence is a bug in the incremental logic.

  2. COST AND SELECTIVITY. Trie build time, per-step masking latency, and how far
     the constraint actually narrows a 151k-token vocabulary. Selectivity is the
     number that matters for the research claim: if the surviving set were large,
     the constraint would barely bind.

Run:  python benchmarks/bench_constraint.py [--model MODEL_ID] [--trials N]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from copyguard.constraint import CopySpan, VocabTrie

CACHE = os.path.join(os.path.dirname(__file__), "..", ".vocab_cache")

# Documents in the shape the method targets: semi-structured records where fields
# must be lifted verbatim. Mixed scripts and diacritics on purpose -- byte-level BPE
# splits non-ASCII into multiple tokens, which is exactly where token-level
# approaches get fragile.
DOCS = [
    "Jan Kowalski, ul. Zielona 5, 00-950 Warszawa, PESEL 85010112345",
    "Rechnung Nr. 2024/117 vom 03.04.2024 an Müller & Söhne GmbH, "
    "Betrag 1.249,90 EUR, Zahlungsziel 14 Tage.",
    "Patient: Maria Nowak-Wiśniewska (DOB 1971-02-14). Diagnosis: type 2 diabetes "
    "mellitus, ICD-10 E11.9. Prescribed metformin 500mg BID.",
    "INVOICE #A-4471\nBill to: Acme Robotics Inc., 1200 Industrial Pkwy, Suite 300, "
    "Austin TX 78704\nDue: 2025-01-31\nTotal: $18,442.05",
    "Umowa zawarta dnia 12 marca 2023 r. pomiędzy Przedsiębiorstwem Handlowym "
    '"Świt" sp. z o.o. a Anną Zielińską, NIP 7010234567.',
]


def load_decoded_vocab(model_id: str) -> dict[int, str]:
    """Token id -> the literal string it emits. Cached; the decode loop is slow."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, model_id.replace("/", "__") + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return {int(k): v for k, v in json.load(f).items()}

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    out = {}
    for i in range(tok.vocab_size):
        try:
            s = tok.decode([i])
        except Exception:
            continue
        if s:
            out[i] = s
    with open(path, "w") as f:
        json.dump(out, f)
    return out


def brute_force_allowed(source: str, emitted: str, decoded: dict[int, str]) -> set[int]:
    """Reference implementation: no incremental state, no trie.

    Recompute the surviving offsets by rescanning the source for `emitted`, then test
    every token in the vocabulary by direct string comparison. O(|V| x |source|) --
    far too slow to ship, which is the point: it is obviously correct.
    """
    ends = []
    if emitted == "":
        ends = list(range(len(source) + 1))
    else:
        i = source.find(emitted)
        while i != -1:
            ends.append(i + len(emitted))
            i = source.find(emitted, i + 1)

    out = set()
    for tid, piece in decoded.items():
        if not piece:
            continue
        for e in ends:
            if source.startswith(piece, e):
                out.add(tid)
                break
    return out


def check_correctness(decoded, vocab, trials, rng):
    """Random walks through the constraint, cross-checked against brute force."""
    steps = mismatches = 0
    for _ in range(trials):
        src = rng.choice(DOCS)
        span = CopySpan(src, vocab)
        for _ in range(rng.randint(1, 8)):
            fast = span.allowed()
            slow = brute_force_allowed(src, span.text, decoded)
            steps += 1
            if fast != slow:
                mismatches += 1
                print(f"    MISMATCH src={src[:30]!r} emitted={span.text!r}")
                print(f"      only-incremental: {sorted(fast - slow)[:8]}")
                print(f"      only-bruteforce : {sorted(slow - fast)[:8]}")
                break
            if not fast:
                break
            span.accept(decoded[rng.choice(sorted(fast))])
            # The invariant the whole method rests on.
            if span.text not in src:
                mismatches += 1
                print(f"    ESCAPED SOURCE: {span.text!r}")
                break
    return steps, mismatches


def measure_selectivity(decoded, vocab, trials, rng):
    """How tightly does the constraint bind, and what does a mask step cost?"""
    sizes, first_sizes, latencies = [], [], []
    for _ in range(trials):
        src = rng.choice(DOCS)
        span = CopySpan(src, vocab)
        for step in range(rng.randint(1, 10)):
            t0 = time.perf_counter()
            allowed = span.allowed()
            latencies.append((time.perf_counter() - t0) * 1000)
            if not allowed:
                break
            (first_sizes if step == 0 else sizes).append(len(allowed))
            span.accept(decoded[rng.choice(sorted(allowed))])
    return sizes, first_sizes, latencies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--trials", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    print(f"model      : {args.model}")
    t0 = time.perf_counter()
    decoded = load_decoded_vocab(args.model)
    print(f"vocab      : {len(decoded)} decodable tokens ({time.perf_counter()-t0:.2f}s)")

    t0 = time.perf_counter()
    vocab = VocabTrie(decoded)
    build_ms = (time.perf_counter() - t0) * 1000
    print(f"trie build : {build_ms:.0f} ms (one-off, amortized over all requests)")

    print("\n[1] correctness vs brute-force reference")
    steps, bad = check_correctness(decoded, vocab, args.trials, rng)
    print(f"    {steps} decode steps checked across {args.trials} random walks")
    print(f"    mismatches: {bad}")
    print(f"    RESULT: {'PASS' if bad == 0 else 'FAIL'}")

    print("\n[2] selectivity and masking cost")
    sizes, first_sizes, lat = measure_selectivity(decoded, vocab, args.trials, rng)
    V = len(decoded)
    if first_sizes:
        m = statistics.mean(first_sizes)
        print(f"    step 0 (span may start anywhere): {m:.0f} tokens = {100*m/V:.2f}% of vocab")
    if sizes:
        m = statistics.mean(sizes)
        print(f"    steps 1+ (span anchored)       : {m:.1f} tokens = {100*m/V:.3f}% of vocab")
        print(f"    median {statistics.median(sizes):.0f}, max {max(sizes)}")
    print(f"    allowed() latency: mean {statistics.mean(lat):.3f} ms, "
          f"p95 {sorted(lat)[int(.95*len(lat))]:.3f} ms")

    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
