"""Significance testing and per-model breakdown over bench_extraction results.

The headline claim of REPORT.md §4.3 -- that constraining strictly dominates
prompting -- rests on a paired test, not on the raw rate difference. The arms run on
identical trials, so the correct comparison is McNemar's on discordant pairs: how
often does constraining FIX a trial the other arm got wrong, versus BREAK one it got
right. A rate difference alone cannot distinguish "fixed 8, broke 0" from
"fixed 30, broke 22", and those mean very different things.

Exact binomial rather than the chi-square approximation, because discordant-pair
counts here are small enough that the approximation is not trustworthy.

Run:  python benchmarks/analyze_extraction.py [--results FILE]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys

DEFAULT = os.path.join(os.path.dirname(__file__), "results_extraction.json")
ARM_ORDER = ["naive", "prompted", "constrained", "abstain-tuned"]
CORE = ["naive", "prompted", "constrained"]


def mcnemar_exact(b01: int, b10: int) -> float:
    """Two-sided exact binomial on discordant pairs. b01 = b fixes, b10 = b breaks."""
    n = b01 + b10
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b01, b10) + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def load(path: str) -> dict[str, dict[tuple[str, str], dict]]:
    with open(path, encoding="utf-8") as f:
        recs = json.load(f)["records"]
    by_model: dict[str, dict[tuple[str, str], dict]] = collections.defaultdict(dict)
    for r in recs:
        by_model[r["model"]][(r["arm"], r["doc"], r["field"])] = r
    # regroup: model -> arm -> {(doc, field): record}
    out: dict[str, dict[str, dict]] = {}
    for model, d in by_model.items():
        arms: dict[str, dict] = collections.defaultdict(dict)
        for (arm, doc, field), r in d.items():
            arms[arm][(doc, field)] = r
        out[model] = dict(arms)
    return out


def short(model: str) -> str:
    return model.split("/")[-1].replace("-Instruct", "").replace("Qwen2.5-", "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=DEFAULT)
    args = ap.parse_args()

    if not os.path.exists(args.results):
        print(f"no results at {args.results}")
        return 1
    data = load(args.results)
    models = sorted(data, key=lambda m: len(data[m].get("naive", {})))
    # order by parameter count parsed from the name, falling back to name order
    def size(m: str) -> float:
        s = short(m).split("B")[0]
        try:
            return float(s)
        except ValueError:
            return 1e9
    models = sorted(data, key=size)

    print("=" * 76)
    print("EXACT MATCH, present fields")
    print("=" * 76)
    print(f"{'model':<10} {'n':>4}  {'naive':>8} {'prompted':>9} {'constrained':>12}  {'Δ vs prompted':>14}")
    for m in models:
        arms = data[m]
        if not all(a in arms for a in CORE):
            continue
        keys = [k for k, r in arms["naive"].items() if r["present"]]
        rates = []
        for a in CORE:
            hit = sum(arms[a][k]["outcome"] == "exact" for k in keys)
            rates.append(hit / len(keys))
        extra = ""
        if "abstain-tuned" in arms:
            t = sum(arms["abstain-tuned"][k]["outcome"] == "exact" for k in keys) / len(keys)
            extra = f"   abstain-tuned {t:.1%}"
        print(f"{short(m):<10} {len(keys):>4}  {rates[0]:>7.1%} {rates[1]:>9.1%} "
              f"{rates[2]:>12.1%}  {rates[2]-rates[1]:>+13.1%}{extra}")

    print()
    print("=" * 76)
    print("PAIRED TEST -- prompted vs constrained (McNemar, exact binomial)")
    print("=" * 76)
    print(f"{'model':<10} {'fixes':>6} {'breaks':>7} {'p':>9}   verdict")
    for m in models:
        arms = data[m]
        if not all(a in arms for a in CORE):
            continue
        keys = [k for k, r in arms["naive"].items() if r["present"]]
        ex = lambda a, k: arms[a][k]["outcome"] == "exact"
        fixes = sum(1 for k in keys if not ex("prompted", k) and ex("constrained", k))
        breaks = sum(1 for k in keys if ex("prompted", k) and not ex("constrained", k))
        p = mcnemar_exact(fixes, breaks)
        verdict = "significant" if p < 0.05 else "not significant"
        print(f"{short(m):<10} {fixes:>6} {breaks:>7} {p:>9.4f}   {verdict}")

    print()
    print("=" * 76)
    print("ERROR COMPOSITION, present fields (constrained arm)")
    print("=" * 76)
    print(f"{'model':<10} {'exact':>8} {'missel':>8} {'halluc':>8}   "
          f"{'halluc->exact':>14} {'halluc->missel':>15}")
    for m in models:
        arms = data[m]
        if not all(a in arms for a in CORE):
            continue
        keys = [k for k, r in arms["naive"].items() if r["present"]]
        c = collections.Counter(arms["constrained"][k]["outcome"] for k in keys)
        n = len(keys)
        rescued = sum(1 for k in keys if arms["prompted"][k]["outcome"] == "hallucinated"
                      and arms["constrained"][k]["outcome"] == "exact")
        moved = sum(1 for k in keys if arms["prompted"][k]["outcome"] == "hallucinated"
                    and arms["constrained"][k]["outcome"] == "misselected")
        print(f"{short(m):<10} {c['exact']/n:>7.1%} {c['misselected']/n:>8.1%} "
              f"{c['hallucinated']/n:>8.1%}   {rescued:>14} {moved:>15}")

    print()
    print("=" * 76)
    print("ABSENT FIELDS -- correct answer is an empty span")
    print("=" * 76)
    print(f"{'model':<10} {'arm':<12} {'correct':>8} {'spur-grnd':>10} {'spur-inv':>9}")
    for m in models:
        arms = data[m]
        for a in ARM_ORDER:
            if a not in arms:
                continue
            keys = [k for k, r in arms[a].items() if not r["present"]]
            if not keys:
                continue
            c = collections.Counter(arms[a][k]["outcome"] for k in keys)
            n = len(keys)
            print(f"{short(m):<10} {a:<12} {c['correct']/n:>7.1%} "
                  f"{c['spurious_grounded']/n:>10.1%} {c['spurious_invented']/n:>9.1%}")

    q3a = [m for m in models if "abstain-tuned" in data[m]]
    if q3a:
        print()
        print("=" * 76)
        print("Q3a -- can a hardened prompt buy abstention without the constraint?")
        print("=" * 76)
        print(f"{'model':<10} {'arm':<14} {'correct':>8} {'spur-grnd':>10} {'spur-inv':>9}"
              f"   {'exact (present)':>16}")
        for m in q3a:
            arms = data[m]
            for a in ("prompted", "abstain-tuned", "constrained"):
                if a not in arms:
                    continue
                ab = [k for k, r in arms[a].items() if not r["present"]]
                pr = [k for k, r in arms[a].items() if r["present"]]
                c = collections.Counter(arms[a][k]["outcome"] for k in ab)
                ex = sum(arms[a][k]["outcome"] == "exact" for k in pr) / len(pr)
                print(f"{short(m):<10} {a:<14} {c['correct']/len(ab):>7.1%} "
                      f"{c['spurious_grounded']/len(ab):>10.1%} "
                      f"{c['spurious_invented']/len(ab):>9.1%}   {ex:>15.1%}")

    print()
    print("=" * 76)
    print("STRUCTURAL GUARANTEE -- constrained output must always be verbatim")
    print("=" * 76)
    ok = True
    for m in models:
        arms = data[m]
        if "constrained" not in arms:
            continue
        c = collections.Counter(r["outcome"] for r in arms["constrained"].values())
        h, s = c["hallucinated"], c["spurious_invented"]
        if h or s:
            ok = False
        print(f"  {short(m):<10} hallucinated={h:<3} spurious_invented={s:<3} "
              f"-> {'HOLDS' if not (h or s) else 'VIOLATED'}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
