"""End-to-end extraction accuracy: naive, prompted, constrained, abstain-tuned,
constrained-tuned. Arms differ only in the intervention; decoding is greedy.

Run:  python benchmarks/bench_extraction.py [--backend {mlx,hf}] [--models ID ...]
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
from provenance import collect
from validate_fixture import FIXTURE, resolve

# Size ladder for Q2, MLX-native bf16: uniform precision, no 2x-memory HF conversion.
LADDER = {
    # MLX converts HF safetensors at load, holding both copies -- swaps at 7B on 32GB.
    "mlx": [
        "mlx-community/Qwen2.5-0.5B-Instruct-bf16",
        "mlx-community/Qwen2.5-1.5B-Instruct-bf16",
        "mlx-community/Qwen2.5-3B-Instruct-bf16",
        "mlx-community/Qwen2.5-7B-Instruct-bf16",
    ],
    # transformers cannot read the mlx-community repos: same weights, MLX layout.
    "hf": [
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "Qwen/Qwen2.5-3B-Instruct",
        "Qwen/Qwen2.5-7B-Instruct",
    ],
}

# Every MLX ladder, by family. Qwen is what REPORT.md §4 measured. The others are the
# preregistered replication (PREREGISTRATION.md, H3): repo existence and licences were
# checked on the Hub on 2026-11-19, and none of them has been run yet. Licences differ:
# Llama 3.x and Gemma carry their own community licences, Phi-3.5 is MIT, and
# Qwen2.5-3B is under the Qwen Research licence, unlike the other three Qwen rungs (Apache-2.0).
FAMILIES = {
    "qwen": LADDER["mlx"],
    "llama": [
        "mlx-community/Llama-3.2-1B-Instruct-bf16",
        "mlx-community/Llama-3.2-3B-Instruct-bf16",
        "mlx-community/Meta-Llama-3.1-8B-Instruct-bf16",
    ],
    "gemma": ["mlx-community/gemma-3-1b-it-bf16"],
    "phi": ["mlx-community/Phi-3.5-mini-instruct-bf16"],
}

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

# Q3a control: the abstention advantage means nothing unless a good prompt cannot match it.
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

# Q3b: does the prompt's abstention compose with the mask's non-invention?
ARMS["constrained-tuned"] = ARMS["abstain-tuned"]

ARM_ORDER = ["naive", "prompted", "constrained", "abstain-tuned", "constrained-tuned"]
CONSTRAINED_ARMS = {"constrained", "constrained-tuned"}


def humanize(field_name: str) -> str:
    """`nip_sprzedawcy` -> `nip sprzedawcy`. Mechanical, so no label cherry-picking."""
    return field_name.replace("_", " ")


def generate_field_hf(model, tokenizer, decoded, vocab, source, instruction,
                      constrained: bool, max_tokens: int) -> str:
    """One field extraction under transformers. Greedy; the processor is the variable."""
    from transformers import LogitsProcessorList

    from copyguard.decoder_hf import CopyGuardHF

    messages = [{"role": "user", "content": f"{instruction}\n\n---\n{source}\n---"}]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=False
    ).to(model.device)
    eos = tokenizer.eos_token_id
    stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])

    processors = None
    if constrained:
        processors = LogitsProcessorList(
            [CopyGuardHF(source, vocab, decoded, stop_ids)]
        )

    out = model.generate(
        prompt, max_new_tokens=max_tokens, do_sample=False, num_beams=1,
        logits_processor=processors, pad_token_id=tokenizer.eos_token_id,
    )
    ids = [t for t in out[0, prompt.shape[1]:].tolist() if t not in stop_ids]
    return tokenizer.decode(ids).strip() if ids else ""


def generate_field(model, tokenizer, decoded, vocab, source, instruction,
                   constrained: bool, max_tokens: int) -> str:
    """One field extraction under MLX. Greedy; the processor is the variable."""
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

    # Decode the sequence, not each token: per-token joins render byte fragments as U+FFFD.
    return tokenizer.decode(ids).strip() if ids else ""


def progress(i: int, total: int, label: str, t0: float, tty: bool) -> None:
    """Per-arm progress with an ETA; periodic lines when stdout is not a TTY."""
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


def load_backend(model_id: str, backend: str, revision: str | None = None):
    """Return (model, tokenizer, generate_fn) for the requested backend."""
    if backend == "mlx":
        from mlx_lm import load
        model, tokenizer = load(model_id, revision=revision)
        return model, tokenizer, generate_field
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype="bfloat16", device_map="auto", revision=revision
    )
    model.eval()
    return model, tokenizer, generate_field_hf


def run_model(model_id: str, trials: list[dict], texts: dict[str, str],
              max_tokens: int, verbose: bool, position: str = "",
              arms: list[str] | None = None, backend: str = "mlx",
              revision: str | None = None) -> list[dict]:
    from copyguard.vocab import decoded_vocab

    tty = sys.stdout.isatty()
    print(f"\n=== {model_id} {position} ===")
    t0 = time.perf_counter()
    model, tokenizer, generate = load_backend(model_id, backend, revision)
    print(f"  loaded in {time.perf_counter() - t0:.1f}s  [{backend}]")

    decoded = decoded_vocab(tokenizer, model_id)
    vocab = VocabTrie(decoded)
    print(f"  vocab {len(decoded)} tokens, trie built")

    records = []
    for arm in (arms or ARM_ORDER):
        t0 = time.perf_counter()
        for i, trial in enumerate(trials, 1):
            source = texts[trial["doc"]]
            instruction = ARMS[arm](humanize(trial["field"]))
            out = generate(
                model, tokenizer, decoded, vocab, source, instruction,
                constrained=(arm in CONSTRAINED_ARMS), max_tokens=max_tokens,
            )
            outcome = classify(out, trial, source)
            records.append({
                "model": model_id, "arm": arm, "doc": trial["doc"],
                "field": trial["field"], "lang": trial["lang"],
                "present": trial["present"], "gold": trial["value"],
                "output": out, "outcome": outcome,
                # Separates "did not find it" from "did not emit it bare".
                "contains_gold": bool(trial["present"] and trial["value"] in out),
            })
            if verbose:
                progress(i, len(trials), arm, t0, tty)
        dt = time.perf_counter() - t0
        if verbose and tty:
            print("\r" + " " * 78, end="\r")  # clear the bar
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

    print("\n[1] present fields")
    print(f"    {'model':<28} {'arm':<12} {'exact':>7} {'missel':>7} {'halluc':>7} "
          f"{'absta':>7} {'has-gold':>9}")
    for m in models:
        for arm in ARM_ORDER:
            a = agg.get((m, arm))
            if not a:
                continue
            print(f"    {m.split('/')[-1]:<28} {arm:<12} "
                  f"{a['exact']:>6.1%} {a['misselected']:>7.1%} {a['hallucinated']:>7.1%} "
                  f"{a['abstained_wrongly']:>7.1%} {a['contains_gold']:>9.1%}")

    print("\n[2] absent fields (correct answer is an empty span, §2.4)")
    print(f"    {'model':<28} {'arm':<12} {'correct':>8} {'spur-grnd':>10} {'spur-inv':>9}")
    for m in models:
        for arm in ARM_ORDER:
            a = agg.get((m, arm))
            if not a:
                continue
            print(f"    {m.split('/')[-1]:<28} {arm:<12} "
                  f"{a['abstention_correct']:>7.1%} {a['spurious_grounded']:>10.1%} "
                  f"{a['spurious_invented']:>9.1%}")

    print("\n[3] structural guarantee (§2.1): constrained output must be verbatim")
    for m in models:
        a = agg.get((m, "constrained"))
        if not a:
            continue
        h = a["counts"].get("hallucinated", 0)
        s = a["counts"].get("spurious_invented", 0)
        verdict = "HOLDS" if h == 0 and s == 0 else "VIOLATED"
        if h or s:
            ok = False
        print(f"    {m.split('/')[-1]:<30} hallucinated={h}  spurious_invented={s}  -> {verdict}")

    return ok


def write_results(path: str, trials: list[dict], records: list[dict],
                  provenance: dict | None = None) -> None:
    """Persist after every model; writing only on completion loses finished ones."""
    agg = aggregate(records)
    out = {"trials": len(trials), "arms": ARM_ORDER, "records": records,
           "aggregate": {f"{m}|{a}": v for (m, a), v in agg.items()}}
    if provenance:
        out["provenance"] = provenance
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("mlx", "hf"), default="mlx",
                    help="mlx (Apple silicon) or hf (CUDA/CPU via transformers)")
    ap.add_argument("--models", nargs="+",
                    help="model ids; defaults to the first rung of the backend's ladder")
    ap.add_argument("--family", choices=sorted(FAMILIES),
                    help="run a whole MLX ladder (qwen, llama, gemma, phi) instead of --models")
    ap.add_argument("--revision",
                    help="pin the model revision (commit hash) for every model run; "
                         "the resolved hash is recorded in the results file either way")
    ap.add_argument("--limit", type=int, help="first N trials only (smoke test)")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results_extraction.json"))
    ap.add_argument("--fixture", default=FIXTURE, help="gold fixture to score against")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=list(ARMS),
                    help="run only these arms (default: all)")
    ap.add_argument("--append", action="store_true",
                    help="merge into an existing --out file, replacing only the "
                         "models named in --models (lets one model be re-run alone)")
    args = ap.parse_args()
    if args.family:
        if args.backend != "mlx":
            ap.error("--family names MLX ladders; use --models with --backend hf")
        args.models = FAMILIES[args.family]
    if not args.models:
        args.models = LADDER[args.backend][:1]

    with open(args.fixture, encoding="utf-8") as f:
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
    print(f"backend : {args.backend}")
    print(f"models  : {', '.join(args.models)}")

    records = []
    prior_models: dict = {}
    if args.append and os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            prior_file = json.load(f)
        prior = prior_file.get("records", [])
        prior_models = (prior_file.get("provenance") or {}).get("models", {})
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
                             not args.quiet, pos, args.arms, args.backend, args.revision)
        prov = collect(args.models[:n], {m: args.revision for m in args.models})
        prov["models"] = {**prior_models, **prov["models"]}
        prov["fixture"] = os.path.relpath(args.fixture, os.path.dirname(__file__))
        write_results(args.out, trials, records, prov)
        print(f"  checkpoint -> {os.path.relpath(args.out)} ({len(records)} records)")

    ok = report(aggregate(records))
    print(f"\nper-trial records in {os.path.relpath(args.out)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

