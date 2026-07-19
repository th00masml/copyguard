"""End-to-end extraction accuracy: does the constraint help, hurt, or neither?

This is the experiment §4.3 of REPORT.md says has not been run. It measures what the
constraint benchmark cannot: whether a *constrained model selects the right span*.

Three arms, identical decoding (greedy, temp=0) except for the intervention:

  naive       plain instruction, unconstrained decoding
  prompted    + "copy exactly, do not paraphrase or reformat"
  constrained + the same verbatim prompt, plus CopyGuard masking the logits

Arms 2 and 3 share a prompt on purpose. naive->prompted isolates what prompting buys;
prompted->constrained isolates what the constraint buys *on top of* prompting, which is
the only comparison that speaks to the research claim.

Outcomes per trial (present fields):

  exact          output == gold span
  misselected    output is a real span of the document, but the wrong one  (§5)
  hallucinated   output is not in the document at all
  abstained      empty output where a value exists

and for absent fields, where the correct answer is an empty span (§2.4):

  correct        empty
  spurious_grounded   non-empty, occurs in the document -- the failure mode the
                      constraint converts invention into rather than removing
  spurious_invented   non-empty, does not occur in the document

The structural claim under test: the constrained arm must show
`hallucinated == 0` and `spurious_invented == 0`. Those are guarantees, not
tendencies -- a single nonzero count falsifies §2.1.

Run:  python benchmarks/bench_extraction.py [--models ID ...] [--limit N] [--out FILE]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from copyguard.constraint import VocabTrie
from validate_fixture import FIXTURE, resolve

# The size ladder for Q2 (does the benefit shrink as models get reliable?).
# Only the first is run by default -- the rest are multi-GB downloads, opt in explicitly.
LADDER = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
]

ABSTAIN = "If the document does not contain this field, reply with nothing at all."
VERBATIM = (
    "Copy the value exactly as it appears in the document. Do not paraphrase, "
    "translate, reformat, correct, or normalise it in any way."
)

ARMS = {
    "naive": lambda field: (
        f"Extract the {field} from the document below. Reply with the value only.\n{ABSTAIN}"
    ),
    "prompted": lambda field: (
        f"Extract the {field} from the document below. Reply with the value only.\n"
        f"{VERBATIM}\n{ABSTAIN}"
    ),
}
ARMS["constrained"] = ARMS["prompted"]  # same prompt; the constraint is the variable
ARM_ORDER = ["naive", "prompted", "constrained"]


def humanize(field_name: str) -> str:
    """`nip_sprzedawcy` -> `nip sprzedawcy`. Mechanical, so no label cherry-picking."""
    return field_name.replace("_", " ")


def generate_field(model, tokenizer, decoded, vocab, source, instruction,
                   constrained: bool, max_tokens: int) -> str:
    """One field extraction. Greedy decoding; the only variable is the logits processor."""
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    from copyguard.decoder import CopyGuard

    messages = [{"role": "user", "content": f"{instruction}\n\n---\n{source}\n---"}]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True
    )
    eos = getattr(tokenizer, "eos_token_ids", None) or [tokenizer.eos_token_id]
    stop_ids = set(eos)

    processors = None
    if constrained:
        processors = [CopyGuard(source, vocab, decoded, stop_ids)]

    ids = []
    for tok, _ in generate_step(
        mx.array(prompt),
        model,
        max_tokens=max_tokens,
        sampler=make_sampler(temp=0.0),
        logits_processors=processors,
    ):
        tok = int(tok)
        if tok in stop_ids:
            break
        ids.append(tok)

    # Decode the whole sequence, not per-token. Joining per-token strings would render
    # byte-fragment tokens as U+FFFD and corrupt the *unconstrained* arm's output --
    # penalising it for an artifact of our measurement rather than a model error.
    return tokenizer.decode(ids).strip() if ids else ""


def classify(output: str, trial: dict, source: str) -> str:
    out = output.strip()
    if trial["present"]:
        if out == "":
            return "abstained"
        if out == trial["value"]:
            return "exact"
        return "misselected" if out in source else "hallucinated"
    if out == "":
        return "correct"
    return "spurious_grounded" if out in source else "spurious_invented"


def run_model(model_id: str, trials: list[dict], texts: dict[str, str],
              max_tokens: int, verbose: bool) -> list[dict]:
    from mlx_lm import load

    from copyguard.decoder import decoded_vocab

    print(f"\n=== {model_id} ===")
    t0 = time.perf_counter()
    model, tokenizer = load(model_id)
    print(f"  loaded in {time.perf_counter() - t0:.1f}s")

    decoded = decoded_vocab(tokenizer, model_id)
    vocab = VocabTrie(decoded)
    print(f"  vocab {len(decoded)} tokens, trie built")

    records = []
    for arm in ARM_ORDER:
        t0 = time.perf_counter()
        for i, trial in enumerate(trials, 1):
            source = texts[trial["doc"]]
            instruction = ARMS[arm](humanize(trial["field"]))
            out = generate_field(
                model, tokenizer, decoded, vocab, source, instruction,
                constrained=(arm == "constrained"), max_tokens=max_tokens,
            )
            outcome = classify(out, trial, source)
            records.append({
                "model": model_id, "arm": arm, "doc": trial["doc"],
                "field": trial["field"], "lang": trial["lang"],
                "present": trial["present"], "gold": trial["value"],
                "output": out, "outcome": outcome,
                # Diagnostic: the unconstrained arm often wraps the right answer in
                # prose ("The invoice number is A-4471."). Separates "could not find it"
                # from "found it but did not emit it bare".
                "contains_gold": bool(trial["present"] and trial["value"] in out),
            })
            if verbose and i % 25 == 0:
                print(f"    {arm}: {i}/{len(trials)}")
        dt = time.perf_counter() - t0
        print(f"  {arm:12} {len(trials)} trials in {dt:.0f}s ({dt/len(trials):.2f}s/trial)")

    return records


def aggregate(records: list[dict]) -> dict:
    """(model, arm) -> rates."""
    out = {}
    by = collections.defaultdict(list)
    for r in records:
        by[(r["model"], r["arm"])].append(r)

    for key, rs in by.items():
        present = [r for r in rs if r["present"]]
        absent = [r for r in rs if not r["present"]]
        c = collections.Counter(r["outcome"] for r in rs)
        np_, na = len(present), len(absent)
        out[key] = {
            "n_present": np_, "n_absent": na,
            "exact": c["exact"] / np_ if np_ else 0.0,
            "misselected": c["misselected"] / np_ if np_ else 0.0,
            "hallucinated": c["hallucinated"] / np_ if np_ else 0.0,
            "abstained_wrongly": c["abstained"] / np_ if np_ else 0.0,
            "contains_gold": sum(r["contains_gold"] for r in present) / np_ if np_ else 0.0,
            "abstention_correct": c["correct"] / na if na else 0.0,
            "spurious_grounded": c["spurious_grounded"] / na if na else 0.0,
            "spurious_invented": c["spurious_invented"] / na if na else 0.0,
            "counts": dict(c),
        }
    return out


def report(agg: dict) -> bool:
    """Print the table. Returns True if the structural guarantee held."""
    models = sorted({m for m, _ in agg})
    ok = True

    print("\n" + "=" * 78)
    print("PRESENT FIELDS (n per cell shown once per model)")
    print("=" * 78)
    print(f"{'model':<28} {'arm':<12} {'exact':>7} {'missel':>7} {'halluc':>7} "
          f"{'absta':>7} {'has-gold':>9}")
    for m in models:
        for arm in ARM_ORDER:
            a = agg.get((m, arm))
            if not a:
                continue
            print(f"{m.split('/')[-1]:<28} {arm:<12} "
                  f"{a['exact']:>6.1%} {a['misselected']:>7.1%} {a['hallucinated']:>7.1%} "
                  f"{a['abstained_wrongly']:>7.1%} {a['contains_gold']:>9.1%}")

    print("\n" + "=" * 78)
    print("ABSENT FIELDS -- correct answer is an empty span (§2.4)")
    print("=" * 78)
    print(f"{'model':<28} {'arm':<12} {'correct':>8} {'spur-grnd':>10} {'spur-inv':>9}")
    for m in models:
        for arm in ARM_ORDER:
            a = agg.get((m, arm))
            if not a:
                continue
            print(f"{m.split('/')[-1]:<28} {arm:<12} "
                  f"{a['abstention_correct']:>7.1%} {a['spurious_grounded']:>10.1%} "
                  f"{a['spurious_invented']:>9.1%}")

    print("\n" + "=" * 78)
    print("STRUCTURAL GUARANTEE (§2.1) -- constrained output must always be verbatim")
    print("=" * 78)
    for m in models:
        a = agg.get((m, "constrained"))
        if not a:
            continue
        h = a["counts"].get("hallucinated", 0)
        s = a["counts"].get("spurious_invented", 0)
        verdict = "HOLDS" if h == 0 and s == 0 else "VIOLATED"
        if h or s:
            ok = False
        print(f"  {m.split('/')[-1]:<30} hallucinated={h}  spurious_invented={s}  -> {verdict}")

    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=LADDER[:1],
                    help=f"model ids; ladder is {LADDER}")
    ap.add_argument("--limit", type=int, help="first N trials only (smoke test)")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results_extraction.json"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    with open(FIXTURE, encoding="utf-8") as f:
        fixture = json.load(f)
    trials, errors, _ = resolve(fixture)
    if errors:
        print("fixture does not validate; refusing to run:")
        for e in errors[:10]:
            print(f"  x {e}")
        return 1
    texts = {d["id"]: d["text"] for d in fixture["documents"]}
    if args.limit:
        trials = trials[: args.limit]

    print(f"fixture : {len(trials)} trials "
          f"({sum(t['present'] for t in trials)} present, "
          f"{sum(not t['present'] for t in trials)} absent)")
    print(f"arms    : {', '.join(ARM_ORDER)}   (greedy, temp=0)")
    print(f"models  : {', '.join(args.models)}")

    records = []
    for model_id in args.models:
        records += run_model(model_id, trials, texts, args.max_tokens, not args.quiet)

    agg = aggregate(records)
    ok = report(agg)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {"trials": len(trials), "arms": ARM_ORDER, "records": records,
             "aggregate": {f"{m}|{a}": v for (m, a), v in agg.items()}},
            f, ensure_ascii=False, indent=2,
        )
    print(f"\nper-trial records written to {os.path.relpath(args.out)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
