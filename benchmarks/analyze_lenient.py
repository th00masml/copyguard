"""Three readings of the cached results that REPORT.md relies on and the other scripts do not print.

Run:  python benchmarks/analyze_lenient.py [--results FILE ...]

[1] prompted -> constrained discordant pairs under two scorers, present fields only:
    strict (outcome == "exact") and contains-gold (the gold string occurs anywhere in the output,
    the `contains_gold` flag bench_extraction.py records). "Never breaks a field" is a claim about
    the strict scorer; this prints what the lenient one says.
[2] what the "spurious, invented" outputs on absent fields actually are: a placeholder word
    ("nothing", "none", "N/A", "---", ...) or a fabricated value.
[3] hallucinations on present fields the constraint removed, and what each became.
Standard library only; deterministic.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = [os.path.join(HERE, f) for f in
           ("results_mlx.json", "results_cord.json", "results_xfund_de.json", "results_hf_1.5b.json")]
PLACEHOLDER = re.compile(r"^[\s\-–—_.*'\"`]*(nothing( at all)?|none|n/?a|not (specified|found|present|"
                         r"available|provided|given)|unknown|null|empty|missing)?[\s\-–—_.*'\"`]*$", re.I)


def load(path: str) -> dict:
    out: dict = collections.defaultdict(lambda: collections.defaultdict(dict))
    with open(path, encoding="utf-8") as f:
        for r in json.load(f)["records"]:
            out[r["model"]][r["arm"]][(r["doc"], r["field"])] = r
    return {m: dict(a) for m, a in out.items()}


def short(model: str) -> str:
    return model.split("/")[-1].replace("-Instruct", "").replace("Qwen2.5-", "").replace("-bf16", "")


def size(model: str) -> float:
    try:
        return float(short(model).split("B")[0])
    except ValueError:
        return float("inf")


def is_placeholder(output: str) -> bool:
    return bool(PLACEHOLDER.match(output.strip()))


def discordant(arms: dict, hit) -> tuple[int, int]:
    keys = [k for k, r in arms["prompted"].items() if r["present"]]
    p = {k for k in keys if hit(arms["prompted"][k])}
    c = {k for k in keys if hit(arms["constrained"][k])}
    return len(c - p), len(p - c)


def analyse(path: str) -> dict:
    data = load(path)
    out = {"file": os.path.basename(path), "models": {}}
    for m in sorted(data, key=size):
        arms = data[m]
        row: dict = {}
        if "prompted" in arms and "constrained" in arms:
            keys = [k for k, r in arms["prompted"].items() if r["present"]]
            row["n_present"] = len(keys)
            row["strict_fixes_breaks"] = discordant(arms, lambda r: r["outcome"] == "exact")
            row["contains_gold_fixes_breaks"] = discordant(arms, lambda r: bool(r["contains_gold"]))
            row["contains_gold_rate"] = {a: sum(bool(arms[a][k]["contains_gold"]) for k in keys) / len(keys)
                                        for a in ("prompted", "constrained")}
            was = [k for k in keys if arms["prompted"][k]["outcome"] == "hallucinated"]
            row["hallucinations_removed"] = len(was)
            row["hallucinations_became"] = dict(sorted(collections.Counter(
                arms["constrained"][k]["outcome"] for k in was).items()))
        row["absent"] = {}
        for a, recs in arms.items():
            absent = [r for r in recs.values() if not r["present"]]
            if not absent:
                continue
            inv = [r["output"] for r in absent if r["outcome"] == "spurious_invented"]
            ph = [o for o in inv if is_placeholder(o)]
            row["absent"][a] = {"n": len(absent), "invented": len(inv), "placeholder": len(ph),
                                "fabricated": len(inv) - len(ph),
                                "top_outputs": collections.Counter(o.strip() for o in inv).most_common(3)}
        out["models"][short(m)] = row
    return out


def render(res: dict) -> str:
    L = [f"== {res['file']}", "[1] prompted -> constrained, present fields: fixes / breaks",
         f"    {'model':<6} {'n':>4}  {'strict':>8}  {'contains-gold':>14}  {'contains-gold rate p -> c':>26}"]
    for m, row in res["models"].items():
        if "strict_fixes_breaks" not in row:
            continue
        s, c, g = row["strict_fixes_breaks"], row["contains_gold_fixes_breaks"], row["contains_gold_rate"]
        L.append(f"    {m:<6} {row['n_present']:>4}  {s[0]:>3} / {s[1]:<3}  {c[0]:>6} / {c[1]:<6}  "
                 f"{g['prompted']:>11.1%} -> {g['constrained']:<10.1%}")
    L.append("[2] absent fields, 'spurious, invented': placeholder word vs fabricated value")
    for m, row in res["models"].items():
        for a, v in row["absent"].items():
            L.append(f"    {m:<6} {a:<18} n={v['n']:<3} invented={v['invented']:<3} placeholder={v['placeholder']:<3} "
                     f"fabricated={v['fabricated']:<3} top={v['top_outputs']}")
    L.append("[3] present-field hallucinations the constraint removed, and what they became")
    for m, row in res["models"].items():
        if "hallucinations_removed" in row:
            L.append(f"    {m:<6} removed={row['hallucinations_removed']:<3} became={row['hallucinations_became']}")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=DEFAULT)
    ap.add_argument("--json", action="store_true", help="print the numbers as JSON instead of tables")
    a = ap.parse_args(argv)
    results = [analyse(p) for p in a.results if os.path.exists(p)]
    if a.json:
        print(json.dumps(results, indent=1, ensure_ascii=False))
    else:
        print("\n\n".join(render(r) for r in results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
