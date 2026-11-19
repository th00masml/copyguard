# CopyGuard

A decoding-time constraint that makes verbatim extraction structural instead of behavioural.

When an LLM extracts a field from a document (a name, an invoice number, a diagnosis code), nothing stops it from producing a plausible answer instead of the correct one. `Almeida` becomes `Almelda`. An invoice total is silently rounded. A date is normalised into a format that never appeared in the source. Prompting ("copy exactly, do not paraphrase") reduces this but cannot rule it out, and post-hoc validation can only reject a bad answer once it exists.

CopyGuard removes one failure mode, invention, at its source. While a field marked `verbatim` is being decoded, the logit vector is masked down to exactly those tokens that keep the emitted text a literal substring of the source document. The model still decides what to copy and when to stop. It becomes structurally incapable of emitting anything the source does not contain.

What the evaluation says, in one paragraph, because it is not what the mechanism suggests. The guarantee holds: no masked output in 2,901 generations left its source. But the constraint mostly moves errors instead of removing them. Most hallucinations it eliminates turn into verbatim but wrong spans, which a downstream substring check can no longer catch. It is not an accuracy intervention: the only significant gains are at 0.5B, on two of three corpora, and the headline gain of the synthetic corpus does not replicate on CORD receipts, where the constraint changes no answer at 0.5B, 1.5B or 7B. The mechanism is not new either (see Prior work below). The full account, as a preprint, is [`REPORT.md`](REPORT.md).

```
source:  "Sofia Almeida, 41 Grange Road"
emitted: "Alme"
                 vocabulary masked to continuations of "Alme" in the source
allowed: "ida"  "i"                     the only literal continuations
blocked: "Almelda"  "q"  "da"  ...      unreachable, not just unlikely
```

## Why character-level, not token-level

The obvious implementation, a trie over the tokens of the source document, does not work. Tokenization is context-dependent: `Almeida` is segmented differently after a quotation mark than after a space, and byte-level BPE splits diacritics (`ś`, `ü`) across multiple tokens. A token-level trie built from one segmentation of the source will reject valid continuations that arise under another.

CopyGuard therefore matches on decoded strings. Every token id is mapped to the literal text it emits, and those strings are inserted into a character trie. Matching walks the trie against the raw source text, so tokenization boundaries stop mattering. The cost is one vocabulary decode per model (cached) and a trie build measured in milliseconds.

## Results

Measured against the full 151,643-token Qwen2.5 vocabulary, on five semi-structured documents in English, German and Polish. The numbers are the executed outputs committed in `notebooks/02_at_scale.ipynb` (seed 0; 40 walks for correctness, 150 for selectivity); `python benchmarks/bench_constraint.py` re-runs the same checks with 150 walks for both.

| Property | Measurement |
| --- | --- |
| Correctness vs. brute-force reference | 0 mismatches / 171 decode steps |
| Vocabulary surviving the mask (anchored span) | 2.2 tokens mean, 0.001% of vocabulary (median 1, max 36) |
| Vocabulary surviving at span start | 145.6 tokens, 0.096% |
| Masking latency per decode step | 0.0046 ms mean, 0.0244 ms p95 |
| Trie build (one-off, amortised) | 98 ms |

The correctness figure is a differential test. `CopySpan` tracks candidate source offsets incrementally and is checked at every step against a deliberately naive reference that rescans the source and tests all 151k tokens by direct string comparison.

The selectivity figure is the one that carries the research claim. Once a span is anchored, roughly two tokens in the entire vocabulary remain legal, so the constraint binds hard and not just nominally.

Masking cost is around 5µs against a forward pass measured in milliseconds, so the constraint is effectively free relative to inference.

## Start here

The two notebooks are the fastest way in. Both ship with outputs already executed, so they can be read without running anything.

| Notebook | What it shows |
| --- | --- |
| [`notebooks/01_how_it_works.ipynb`](notebooks/01_how_it_works.ipynb) | The mechanism on a 13-token toy vocabulary, every step inspectable |
| [`notebooks/02_at_scale.ipynb`](notebooks/02_at_scale.ipynb) | The same against the real 151,643-token Qwen2.5 vocabulary: correctness, selectivity, cost |

## Install

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

That installs everything (bindings, benchmarks, the llguidance baseline, notebooks) at exact versions: the ones the full suite passed on, 51 of 51 items with nothing skipped. `requirements-lock.txt` freezes the whole verified environment (Linux, Python 3.13). Or install only what you need:

```bash
pip install -e .
```

```bash
pip install -e ".[mlx]"
```

```bash
pip install -e ".[hf,bench,baseline,dev]"
```

The first is the core constraint with zero dependencies; `mlx` adds the MLX binding (Metal on macOS, CPU on Linux); `hf` the `transformers` binding; `bench` the tokenizers and dataset loaders; `baseline` llguidance; `dev` pytest.

The core constraint is pure Python over strings and has no dependencies, so it ports to any inference stack that exposes a logits hook (vLLM, HF `transformers`, llama.cpp). Only the binding in `decoder.py` is MLX-specific.

## Usage

```python
from copyguard.constraint import VocabTrie, CopySpan

vocab = VocabTrie(decoded_vocab)          # {token_id: decoded_string}
span  = CopySpan("Sofia Almeida, 41 Grange Road", vocab)

span.allowed()      # -> set of token ids that keep the span a literal substring
span.accept("Alm")  # advance state by the chosen token's string
span.text           # "Alm"
span.is_valid()     # True
```

End-to-end with MLX:

```python
from copyguard.decoder import copy_field, decoded_vocab
from copyguard.constraint import VocabTrie

decoded = decoded_vocab(tokenizer, "Qwen/Qwen2.5-0.5B-Instruct")
vocab   = VocabTrie(decoded)

name = copy_field(model, tokenizer, decoded, vocab,
                  source=document,
                  instruction="Extract the full name of the person.")
# `name` is guaranteed to occur verbatim in `document`
```

### Abstention

Stop tokens are never masked. The model can always end the field, so when the requested information is absent it can return empty instead of being forced to emit something. An empty span is treated as valid: it encodes "the model declined to copy", which is the honest answer for a missing field. A constraint that forced non-empty output would convert hallucination into a different error instead of eliminating it.

## Layout

```
copyguard/
  constraint.py   VocabTrie + CopySpan, the method, dependency-free
  decoder.py      MLX logits-processor binding
  decoder_hf.py   transformers (CUDA/CPU) binding
tests/
  test_constraint.py   8 tests:  trie matching, span state, abstention
  test_decoder.py      11 tests: masking, token replay, stop-token handling (skipped without mlx)
  test_decoder_hf.py   9 tests:  the same for the transformers binding (skipped without torch)
  test_results.py      9 tests:  every number REPORT.md §4.3–4.6 quotes, pinned to results_*.json
  test_difficulty.py   3 tests:  the field-level split of §4.6 and PREREGISTRATION.md §1
  test_llguidance_baseline.py  2 tests: §4.7, pinned and live (live skips without llguidance)
  test_provenance.py   3 tests:  model revisions read from the HF cache, offline
  test_builders.py     3 tests:  fixture-builder options, against a stand-in for the Hub
benchmarks/
  bench_constraint.py  differential correctness + selectivity/latency
  bench_extraction.py  end-to-end accuracy: naive vs prompted vs constrained (+ tuned arms);
                       --family qwen|llama|gemma|phi, records versions and model revisions
  bench_llguidance.py  CopyGuard against llguidance substring_chars, mask for mask
  analyze_extraction.py  McNemar and per-model tables over a results file
  analyze_lenient.py   contains-gold scoring, what 'invented' outputs are, hallucination removals
  analyze_difficulty.py  field-level difficulty split, Fisher and Holm, power simulations
  provenance.py        package versions and model commit hashes from the local HF cache
  validate_fixture.py  gold-span invariants; run before trusting any number
  build_cord_fixture.py / build_xfund_fixture.py   human-annotated fixtures (XFUND: 7 languages)
  fixtures/            extraction_gold.json: 30 model-authored documents, 177 field extractions;
                       extraction_cord.json (239), extraction_xfund_de.json (265)
  results_*.json       cached per-trial records: mlx ladder, cord, xfund_de, hf_1.5b, llguidance
notebooks/
  01_how_it_works.ipynb  the mechanism, on a toy vocabulary
  02_at_scale.ipynb      the same at 151k vocabulary scale
REPORT.md            the preprint: method, related work, evaluation, limitations, corrections
PREREGISTRATION.md   the tests the current data cannot settle, fixed before their data exists
DATA_LICENSES.md     which file carries which licence (XFUND-derived files are CC BY-NC-SA 4.0)
requirements.txt     exact pins; requirements-lock.txt freezes the verified environment
```

Run the tests:

```bash
python -m pytest
```

48 tests, 51 pytest items (one is parametrised over the four results files). In the pinned environment none skips; without mlx, torch or llguidance the tests that need them skip.

## Prior work

This mechanism is not novel, and neither is evaluating it. The report says so ([`REPORT.md` §3](REPORT.md), written against primary sources).

Masking logits to the tokens that keep generation a contiguous substring of a per-request source document was published by DeepMind in 2022, in [GopherCite](https://arxiv.org/abs/2203.11147) Appendix J, and ships today as `guidance.substring()` and llguidance's `substring_chars`. The vocabulary-indexing machinery is standard: [Outlines](https://arxiv.org/abs/2307.09702) precomputes automaton-state to token-set indices, and [XGrammar](https://arxiv.org/abs/2411.15100) and llguidance both build tries over decoded vocabulary strings. llguidance's byte-level `TokTrie` plus pluggable recognizer is architecturally what `constraint.py` implements at character level, and byte-level is the better choice. Mask for mask, the two allow the same tokens except byte fragments ([`REPORT.md` §4.7](REPORT.md)).

Span-constrained decoding has also been evaluated. [Castel et al. (AKBC 2022)](https://arxiv.org/abs/2108.05857) compare exact span-constrained decoding with greedy decoding for extractive QA and find the gap closes from 11.3 F1 zero-shot to 0.3 with 1,024 training examples, the same shape as this repository's size cliff. [CHyD (Signé et al., 2026)](https://arxiv.org/abs/2609.10046) applies the same hard mask to Llama-3.1-8B, Mistral-Nemo and Qwen3-4B for document-grounded QA.

What is left is narrower: schema-driven field extraction with absent fields, in three languages and on two human-annotated corpora; counting where the hallucinations the mask removes go; and how the mask interacts with an abstention prompt. That evaluation is what this repository contains, and its limits are in [`REPORT.md` §4.8](REPORT.md).

## Status and limitations

This is a research prototype. What is and is not established:

- Verified: the constraint's correctness and cost, against a real 151k vocabulary, by differential testing (above), and its equivalence to llguidance's `substring_chars` up to byte-fragment tokens, on a locally trained vocabulary ([`REPORT.md` §4.7](REPORT.md)).
- The guarantee holds end to end. Across 2,901 masked generations (Qwen2.5 0.5B to 7B, three corpora) no output left its source; `tests/test_results.py` checks every record.
- It relocates errors more than it removes them. At 0.5B, 28 of the 36 hallucinations it removes on the synthetic corpus and 79 of 86 on German XFUND become verbatim but wrong spans. From 1.5B up, on the synthetic corpus, every one does. Those are errors a downstream substring check would have caught before the mask and cannot catch after it.
- It is not an accuracy intervention. Exact-match gains are significant only at 0.5B: +5.4 points on the synthetic corpus (8 fixes, 0 breaks, p = 0.0078) and +3.2 on XFUND (7 / 0, p = 0.016). The synthetic result does not replicate on CORD receipts: zero discordant pairs at 0.5B, 1.5B and 7B, two fixes at 3B (p = 0.50). Under exact match it has never broken a correct answer in twelve model-corpus cells; under a contains-gold scorer it does, on XFUND.
- Abstention, on 30 absent fields at 7B: the mask alone abstains on 36.7%, a hardened prompt alone on 60.0% (9 against 2 discordant pairs, p = 0.065, so the prompt's lead is not established), both together on 80.0%, significantly above either. Only masked arms reach 0% invention. On CORD the mask alone abstains on 1 of 50, and the tuned arms were not run there.
- Not established, and preregistered in [`PREREGISTRATION.md`](PREREGISTRATION.md): whether the benefit tracks how hard a field is to copy (the committed data point both ways), whether any of this holds outside the Qwen family, and the abstention comparisons on a sample large enough to decide them.
- Known limitation, substring and not span-identity, and it dominates. The guarantee is that the output occurs somewhere in the source, not that it is the right occurrence.
- Known limitation, no normalisation. Fields that legitimately require reformatting (dates to ISO, currency parsing) cannot be produced under a verbatim constraint and must be handled as a separate post-processing stage.
- Known limitation, byte-fragment tokens are unreachable. Tokens holding part of a multi-byte UTF-8 character decode to U+FFFD in isolation and are permanently masked (0.96% of the Qwen2.5 vocabulary). This costs legal routes and never admits illegal ones, so the guarantee holds. Inert for Latin-script text; may bind for scripts relying on byte fallback.
- Known limitation, single field per span. Structured multi-field output requires composing CopyGuard with a schema constraint, and the interaction is not yet implemented here (llguidance does it).
- The MLX binding assumes the 1-D token array that `mlx_lm.generate_step` passes to logits processors. Batched decoding would need the replay logic revisited.
- The cached results predate version pinning; their package versions and model revisions were never recorded ([`REPORT.md` §7](REPORT.md)).

## License

Code: MIT (`LICENSE`). Data: not uniformly MIT. The CORD-derived fixture and results are CC BY 4.0; the XFUND-derived ones are CC BY-NC-SA 4.0, non-commercial and share-alike. See [`DATA_LICENSES.md`](DATA_LICENSES.md).

## Citation

`CITATION.cff` carries the metadata; GitHub renders it as "Cite this repository".
