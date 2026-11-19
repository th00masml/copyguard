"""The difficulty hypothesis, as PREREGISTRATION.md fixes it: does the constraint's benefit
concentrate in fields that are hard to copy?

Features are computed from the gold value alone, before any model output is looked at:

  non_ascii   the value contains a character above U+007F (diacritics, CJK, ...)
  long        the value is at least LONG characters
  hard        non_ascii or long          <- the preregistered primary stratum

Per model, on present fields, it compares the prompted and constrained arms (paired) and
reports strict-exact fixes and breaks per stratum, an exact McNemar test within each
stratum, and a two-sided Fisher exact test of "fixed" against stratum. --power runs the
simulation PREREGISTRATION.md uses to size the confirmatory corpus.

Run:  python benchmarks/analyze_difficulty.py --results benchmarks/results_xfund_de.json \
          --fixture benchmarks/fixtures/extraction_xfund_de.json
      python benchmarks/analyze_difficulty.py --pair R1.json F1.json --pair R2.json F2.json   # pooled
      python benchmarks/analyze_difficulty.py --power

Pooled runs concatenate the records and documents of every pair (document ids must not
collide; the XFUND ids are language-prefixed). Per-language McNemar p-values come with a
Holm adjustment across the languages present, as PREREGISTRATION.md H2 specifies.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys

LONG = 20  # characters; fixed in PREREGISTRATION.md before any new data was collected


def features(value: str) -> dict:
    non_ascii = any(ord(c) > 127 for c in value)
    long = len(value) >= LONG
    return {"non_ascii": non_ascii, "long": long, "hard": non_ascii or long}


def binom_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """2x2 table [[a, b], [c, d]]; sum of probabilities no larger than the observed one."""
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d

    def p(x):
        return math.comb(r1, x) * math.comb(r2, c1 - x) / math.comb(n, c1)

    obs = p(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= obs * (1 + 1e-9)))


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    order = sorted(ps, key=ps.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * ps[k]))
        out[k] = round(running, 4)
    return out


def analyse(results: dict, fixture: dict) -> dict:
    docs = {d["id"]: d for d in fixture["documents"]}
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in results["records"]:
        if r["present"]:
            by[r["model"]][r["arm"]][(r["doc"], r["field"])] = r["outcome"] == "exact"
    out = {}
    for model, arms in by.items():
        if "prompted" not in arms or "constrained" not in arms:
            continue
        cells = collections.defaultdict(lambda: [0, 0, 0])  # stratum -> [n, fixes, breaks]
        for key, p in arms["prompted"].items():
            c = arms["constrained"][key]
            doc = docs[key[0]]
            f = features(doc["fields"][key[1]]["value"])
            for stratum in ("hard" if f["hard"] else "easy",
                            "non_ascii" if f["non_ascii"] else "ascii",
                            f"lang:{doc.get('lang', '?')}"):
                cell = cells[stratum]
                cell[0] += 1
                cell[1] += c and not p
                cell[2] += p and not c
        hard, easy = cells["hard"], cells["easy"]
        lang_p = {s: binom_two_sided(min(fx, br), fx + br) for s, (n, fx, br) in cells.items() if s.startswith("lang:")}
        out[model] = {
            "lang_mcnemar_holm": holm(lang_p),
            "strata": {s: {"n": n, "fixes": fx, "breaks": br, "mcnemar_p": round(binom_two_sided(min(fx, br), fx + br), 4)}
                       for s, (n, fx, br) in sorted(cells.items())},
            "fisher_hard_vs_easy_p": round(fisher_two_sided(hard[1], hard[0] - hard[1], easy[1], easy[0] - easy[1]), 4),
        }
    return out


def power(n_hard: int, n_easy: int, p_hard: float, p_easy: float, sims: int = 2000, seed: int = 0) -> float:
    """Share of simulated corpora in which Fisher's test rejects at 0.05."""
    rng = random.Random(seed)
    hits = 0
    for _ in range(sims):
        a = sum(rng.random() < p_hard for _ in range(n_hard))
        c = sum(rng.random() < p_easy for _ in range(n_easy))
        hits += fisher_two_sided(a, n_hard - a, c, n_easy - c) < 0.05
    return hits / sims


def mcnemar_power(n: int, p10: float, p01: float, sims: int = 2000, seed: int = 0) -> float:
    """Paired arms on n trials; discordance probabilities p10 and p01."""
    rng = random.Random(seed)
    hits = 0
    for _ in range(sims):
        n10 = n01 = 0
        for _ in range(n):
            u = rng.random()
            n10 += u < p10
            n01 += p10 <= u < p10 + p01
        hits += binom_two_sided(min(n10, n01), n10 + n01) < 0.05
    return hits / sims


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results")
    ap.add_argument("--fixture")
    ap.add_argument("--pair", nargs=2, action="append", metavar=("RESULTS", "FIXTURE"),
                    help="repeatable; pools every pair into one analysis")
    ap.add_argument("--power", action="store_true", help="print the sample-size simulations")
    args = ap.parse_args()
    if args.power:
        print("difficulty (Fisher, fixed rate hard vs easy, alpha 0.05, 2000 sims):")
        for n in (150, 300, 500, 800):
            print(f"  n={n:4d} per stratum  p_hard=0.04 p_easy=0.005 -> power {power(n, n, 0.04, 0.005):.2f}")
        print("abstention (exact McNemar, constrained vs abstain-tuned, discordance as at 7B: 2/30 vs 9/30):")
        for n in (30, 50, 100, 150, 200, 300):
            print(f"  n={n:4d} absent fields -> power {mcnemar_power(n, 2 / 30, 9 / 30):.2f}")
        return 0
    pairs = list(args.pair or [])
    if args.results and args.fixture:
        pairs.append((args.results, args.fixture))
    if not pairs:
        ap.error("--results and --fixture, --pair, or --power")
    results, fixture = {"records": []}, {"documents": []}
    for rp, fp in pairs:
        with open(rp, encoding="utf-8") as f:
            results["records"] += json.load(f)["records"]
        with open(fp, encoding="utf-8") as f:
            fixture["documents"] += json.load(f)["documents"]
    ids = [d["id"] for d in fixture["documents"]]
    if len(ids) != len(set(ids)):
        ap.error("document ids collide across the pooled fixtures")
    print(json.dumps(analyse(results, fixture), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
