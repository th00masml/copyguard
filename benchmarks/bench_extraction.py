"""End-to-end extraction accuracy: does the constraint help, hurt, or neither?

This is the experiment §4.3 of REPORT.md says has not been run. It measures what the
constraint benchmark cannot: whether a *constrained model selects the right span*.

Four arms, identical decoding (greedy, temp=0) except for the intervention:

  naive         plain instruction, unconstrained decoding
  prompted      + "copy exactly, do not paraphrase or reformat"
  constrained   the same verbatim prompt, plus CopyGuard masking the logits
  abstain-tuned unconstrained, with a hardened absent-field instruction (Q3a)

Arms 2 and 3 share a prompt on purpose. naive->prompted isolates what prompting buys;
prompted->constrained isolates what the constraint buys *on top of* prompting, which is
the only comparison that speaks to the research claim.

Arm 4 is the control for that claim on absent fields. Reporting "the constraint
abstains where prompting does not" is only meaningful if a competent abstention
prompt also fails; otherwise the comparison was against a strawman. It is scored on
present fields too, because an instruction forceful enough to buy abstention can also
make the model withhold values that are genuinely there.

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
#
# MLX-native bf16 builds, not the `Qwen/...` HF repos. Two reasons. Uniform precision
# across the ladder keeps Q2 clean: a quantised top end would confound quantisation
# with size. And mlx_lm converts HF safetensors to MLX format at load time, holding
# source and destination simultaneously -- roughly 2x the model in memory, which on a
# 32GB machine sends the 7B load into swap and never returns.
LADDER = [
    "mlx-community/Qwen2.5-0.5B-Instruct-bf16",
    "mlx-community/Qwen2.5-1.5B-Instruct-bf16",
    "mlx-community/Qwen2.5-3B-Instruct-bf16",
    "mlx-community/Qwen2.5-7B-Instruct-bf16",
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

# Q3a. At 7B the constrained arm abstains correctly 36.7% of the time while the
# prompted arm abstains 0% and invents a value 93.7% of the time. That gap is only
# evidence for the constraint if a competent abstention prompt cannot close it --
# otherwise the finding is "the constraint beats one weak instruction".
#
# This arm is the strongest unconstrained abstention prompt worth writing: it names
# the placeholder strings models actually reach for, and states the empty output as
# a positive instruction rather than a conditional. It must be scored on present
# fields too -- an instruction this forceful can buy abstention by making the model
# withhold values that are genuinely there.
ABSTAIN_STRICT = (
    "This field may be absent from the document. Do not guess, and do not write a "
    "placeholder such as \"N/A\", \"none\", \"not specified\", \"unknown\", \"-\", or "
    "\"not found\". If the value does not appear literally in the document, output "
    "nothing at all: no words, no punctuation, an empty response."
)
ARMS["abstain-tuned"] = lambda field: (
    f"Extract the {field} from the document below. Reply with the value only.\n"
    f"{VERBATIM}\n{ABSTAIN_STRICT}"
)

ARM_ORDER = ["naive", "prompted", "constrained", "abstain-tuned"]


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


def progress(i: int, total: int, label: str, t0: float, tty: bool) -> None:
    """Per-arm progress with an ETA.

    Falls back to periodic lines when stdout is not a terminal. The background and
    piped invocations this benchmark is usually run under are not TTYs, and a
    carriage-return bar written into a pipe produces one unreadable line.
    """
    frac = i / total
    elapsed = time.perf_counter() - t0
    eta = (elapsed / i) * (total - i) if i else 0.0
    if tty:
        filled = int(24 * frac)
        bar = "#" * filled + "." * (24 - filled)
        print(f"\r  {label:<30} [{bar}] {i:>4}/{total} {frac:>4.0%}  eta {eta:>4.0f}s",
              end="", flush=True)
    elif i % 25 == 0 or i == total:
        print(f"  {label:<30} {i:>4}/{total} {frac:>4.0%}  eta {eta:>4.0f}s", flush=True)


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
              max_tokens: int, verbose: bool, position: str = "",
              arms: list[str] | None = None) -> list[dict]:
    from mlx_lm import load

    from copyguard.decoder import decoded_vocab

    tty = sys.stdout.isatty()
    print(f"\n=== {model_id} {position} ===")
    t0 = time.perf_counter()
    model, tokenizer = load(model_id)
    print(f"  loaded in {time.perf_counter() - t0:.1f}s")

    decoded = decoded_vocab(tokenizer, model_id)
    vocab = VocabTrie(decoded)
    print(f"  vocab {len(decoded)} tokens, trie built")

    records = []
    for arm in (arms or ARM_ORDER):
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
            if verbose:
                progress(i, len(trials), arm, t0, tty)
        dt = time.perf_counter() - t0
        if verbose and tty:
            print("\r" + " " * 78, end="\r")  # clear the bar before the summary line
        print(f"  {arm:12} {len(trials)} trials in {dt:.0f}s ({dt/len(trials):.2f}s/trial)",
              flush=True)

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


def write_results(path: str, trials: list[dict], records: list[dict]) -> None:
    """Persist after every model, not once at the end.

    A run that only writes on completion loses every finished model when the last one
    fails -- which is exactly what happened here: a 7B load thrashed swap for twenty
    minutes and took three completed models down with it when killed.
    """
    agg = aggregate(records)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {"trials": len(trials), "arms": ARM_ORDER, "records": records,
             "aggregate": {f"{m}|{a}": v for (m, a), v in agg.items()}},
            f, ensure_ascii=False, indent=2,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=LADDER[:1],
                    help=f"model ids; ladder is {LADDER}")
    ap.add_argument("--limit", type=int, help="first N trials only (smoke test)")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results_extraction.json"))
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=list(ARMS),
                    help="run only these arms (default: all)")
    ap.add_argument("--append", action="store_true",
                    help="merge into an existing --out file, replacing only the "
                         "models named in --models (lets one model be re-run alone)")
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
    if args.append and os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            prior = json.load(f).get("records", [])
        arms_run = set(args.arms or ARM_ORDER)
        rerun = {(m, a) for m in args.models for a in arms_run}
        records = [r for r in prior if (r["model"], r["arm"]) not in rerun]
        kept = sorted({r["model"] for r in records})
        print(f"append  : carried {len(records)} records from {len(kept)} model(s)")
        for m in kept:
            print(f"          {m}")

    for n, model_id in enumerate(args.models, 1):
        pos = f"[model {n}/{len(args.models)}]" if len(args.models) > 1 else ""
        records += run_model(model_id, trials, texts, args.max_tokens,
                             not args.quiet, pos, args.arms)
        write_results(args.out, trials, records)
        print(f"  checkpoint -> {os.path.relpath(args.out)} ({len(records)} records)")

    ok = report(aggregate(records))
    print(f"\nper-trial records in {os.path.relpath(args.out)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
