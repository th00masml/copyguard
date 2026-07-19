"""Significance testing and per-model breakdown over bench_extraction results.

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
ARM_ORDER = ["naive", "prompted", "constrained", "abstain-tuned", "constrained-tuned"]
CORE = ["naive", "prompted", "constrained"]
MASKED = ["constrained", "constrained-tuned"]


def mcnemar_exact(fixes: int, breaks: int) -> float:
    """Two-sided exact binomial on the discordant pairs.

    Paired, because the arms run identical trials: what matters is how often one
    fixes a trial the other got wrong versus breaks one it got right. "Fixed 8,
    broke 0" and "fixed 30, broke 22" can share a rate delta. Exact rather than
    chi-square because the counts are small.
    """
    n = fixes + breaks
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(fixes, breaks) + 1))
    return min(1.0, 2.0 * tail / 2 ** n)


def load(path: str) -> dict[str, dict[str, dict]]:
    """model -> arm -> {(doc, field): record}"""
    out: dict = collections.defaultdict(lambda: collections.defaultdict(dict))
    with open(path, encoding="utf-8") as f:
        for r in json.load(f)["records"]:
            out[r["model"]][r["arm"]][(r["doc"], r["field"])] = r
    return {m: dict(arms) for m, arms in out.items()}


def short(model: str) -> str:
    return model.split("/")[-1].replace("-Instruct", "").replace("Qwen2.5-", "")


def by_size(model: str) -> float:
    """Billions of parameters, read off the name; unparseable names sort last."""
    try:
        return float(short(model).split("B")[0])
    except ValueError:
        return float("inf")


def rate(arms: dict, arm: str, keys: list, outcome: str = "exact") -> float:
    return sum(arms[arm][k]["outcome"] == outcome for k in keys) / len(keys)


def split(arms: dict, arm: str) -> tuple[list, list]:
    """(present, absent) trial keys for one arm."""
    items = arms[arm].items()
    return ([k for k, r in items if r["present"]],
            [k for k, r in items if not r["present"]])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=DEFAULT)
    args = ap.parse_args()

    if not os.path.exists(args.results):
        print(f"no results at {args.results}")
        return 1

    data = load(args.results)
    models = sorted(data, key=by_size)
    core = [m for m in models if all(a in data[m] for a in CORE)]
    present = {m: split(data[m], "naive")[0] for m in core}

    print("[1] exact match, present fields")
    print(f"    {'model':<10} {'n':>4}  {'naive':>8} {'prompted':>9} "
          f"{'constrained':>12}  {'Δ vs prompted':>14}")
    for m in core:
        arms, keys = data[m], present[m]
        naive, prompted, constrained = (rate(arms, a, keys) for a in CORE)
        extra = ""
        if "abstain-tuned" in arms:
            extra = f"   abstain-tuned {rate(arms, 'abstain-tuned', keys):.1%}"
        print(f"    {short(m):<10} {len(keys):>4}  {naive:>7.1%} {prompted:>9.1%} "
              f"{constrained:>12.1%}  {constrained - prompted:>+13.1%}{extra}")

    print("\n[2] paired test: prompted vs constrained (McNemar, exact binomial)")
    print(f"    {'model':<10} {'fixes':>6} {'breaks':>7} {'p':>9}   verdict")
    for m in core:
        arms, keys = data[m], present[m]
        hit = {a: {k for k in keys if arms[a][k]["outcome"] == "exact"}
               for a in ("prompted", "constrained")}
        fixes = len(hit["constrained"] - hit["prompted"])
        breaks = len(hit["prompted"] - hit["constrained"])
        p = mcnemar_exact(fixes, breaks)
        print(f"    {short(m):<10} {fixes:>6} {breaks:>7} {p:>9.4f}   "
              f"{'significant' if p < 0.05 else 'not significant'}")

    print("\n[3] error composition, present fields (constrained arm)")
    print(f"    {'model':<10} {'exact':>8} {'missel':>8} {'halluc':>8}   "
          f"{'halluc->exact':>14} {'halluc->missel':>15}")
    for m in core:
        arms, keys = data[m], present[m]
        now = collections.Counter(arms["constrained"][k]["outcome"] for k in keys)
        was_halluc = [k for k in keys if arms["prompted"][k]["outcome"] == "hallucinated"]
        became = collections.Counter(arms["constrained"][k]["outcome"] for k in was_halluc)
        n = len(keys)
        print(f"    {short(m):<10} {now['exact']/n:>7.1%} {now['misselected']/n:>8.1%} "
              f"{now['hallucinated']/n:>8.1%}   {became['exact']:>14} "
              f"{became['misselected']:>15}")

    print("\n[4] absent fields (correct answer is an empty span)")
    print(f"    {'model':<10} {'arm':<18} {'correct':>8} {'spur-grnd':>10} {'spur-inv':>9}")
    for m in models:
        for a in ARM_ORDER:
            if a not in data[m]:
                continue
            absent = split(data[m], a)[1]
            if not absent:
                continue
            c = collections.Counter(data[m][a][k]["outcome"] for k in absent)
            n = len(absent)
            print(f"    {short(m):<10} {a:<18} {c['correct']/n:>7.1%} "
                  f"{c['spurious_grounded']/n:>10.1%} {c['spurious_invented']/n:>9.1%}")

    tuned = [m for m in models if any(a in data[m] for a in ("abstain-tuned",
                                                            "constrained-tuned"))]
    if tuned:
        print("\n[5] can a hardened prompt buy abstention without the constraint?")
        print(f"    {'model':<10} {'arm':<18} {'correct':>8} {'spur-inv':>9}"
              f"  {'exact (present)':>16}")
        for m in tuned:
            arms = data[m]
            for a in ("prompted", "abstain-tuned", "constrained", "constrained-tuned"):
                if a not in arms:
                    continue
                shown, absent = split(arms, a)
                c = collections.Counter(arms[a][k]["outcome"] for k in absent)
                n = len(absent)
                print(f"    {short(m):<10} {a:<18} {c['correct']/n:>7.1%} "
                      f"{c['spurious_invented']/n:>9.1%}  {rate(arms, a, shown):>15.1%}")

    print("\n[6] structural guarantee: masked output must always be verbatim")
    violations = 0
    for m in models:
        for a in MASKED:
            if a not in data[m]:
                continue
            c = collections.Counter(r["outcome"] for r in data[m][a].values())
            bad = c["hallucinated"] + c["spurious_invented"]
            violations += bad
            print(f"    {short(m):<10} {a:<18} hallucinated={c['hallucinated']:<3} "
                  f"spurious_invented={c['spurious_invented']:<3} "
                  f"-> {'HOLDS' if not bad else 'VIOLATED'}")

    return 0 if violations == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
