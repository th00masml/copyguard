# Verbatim-Constrained Decoding for Faithful Information Extraction

**Technical report and research proposal**
Bartłomiej Nawara

---

## 1. Problem

Large language models are increasingly used to extract structured fields from unstructured documents: names and addresses from contracts, totals and line items from invoices, diagnosis codes from clinical notes. In these settings the model is not asked to *write* anything. It is asked to *locate and reproduce* text that already exists.

Generative decoding does not distinguish between the two. At each step the model samples from a distribution over the entire vocabulary, and nothing in that process encodes the requirement that the output already occurred in the input. The result is a characteristic and dangerous failure mode: outputs that are fluent, plausible, and wrong.

- `Kowalski` → `Kowalskl` — a single-character corruption that survives spell-check and looks like OCR noise.
- An invoice total of `1.249,90 EUR` → `1,249.90 EUR` — silently normalised into a different convention.
- A field absent from the document → a confidently invented value, because the decoder has no way to express "not present".

The severity is domain-dependent but the structure is constant: **the error is invisible without access to the source document**. A downstream consumer sees a well-formed name and has no signal that it is corrupted. In legal, medical, and financial extraction — precisely the domains where document extraction is commercially deployed — this is the difference between a useful system and an unusable one.

Two standard mitigations are insufficient:

1. **Prompting** ("copy exactly; do not paraphrase or normalise") shifts the output distribution but provides no guarantee. It reduces error frequency without changing error *possibility*, and it degrades under distribution shift, long contexts, and smaller models.
2. **Post-hoc validation** (check the output against the source; reject on mismatch) detects the error but only after generation. It offers no recovery path other than resampling, which is expensive and not guaranteed to converge. It also cannot distinguish "the model hallucinated" from "the field is genuinely absent".

This report argues for a third approach: make the failure mode **structurally unreachable** by constraining the decoder itself.

## 2. Method

### 2.1 The guarantee

While decoding a field marked `verbatim`, mask the logit vector at every step to exactly the set of tokens whose emission keeps the generated text a literal substring of the source document. Tokens that would break the substring property receive probability zero — not a penalty, but structural unreachability.

The model retains full agency over the two decisions that matter: **what** to copy (which span of the source) and **when to stop** (including stopping immediately, i.e. abstaining). It loses only the ability to emit text that is not in the source.

Formally, let `S` be the source string, `V` the vocabulary, and `str(t)` the decoded string of token `t`. After emitting text `w`, define the surviving offset set

```
E(w) = { i + |w|  :  S[i : i+|w|] = w }
```

i.e. the end positions of every occurrence of `w` in `S`. The allowed token set is

```
A(w) = { t ∈ V  :  ∃ e ∈ E(w) such that S starts with str(t) at position e }
```

with `E(ε) = {0, 1, …, |S|}` — before anything is emitted, the span may begin anywhere. Stop tokens are unioned into `A` unconditionally (§2.4).

`CopySpan` maintains `E` incrementally: accepting a token filters `E` to those offsets where the token's string actually matched, and advances them by its length. This is `O(|E|)` per step, with `|E|` shrinking rapidly — typically to 1 within a few characters.

### 2.2 Why character-level rather than token-level

The natural implementation is a trie over the *tokens* of the source document. It does not work, for a reason that is easy to miss and fatal in practice: **subword tokenization is context-dependent**.

The same surface string is segmented differently depending on what precedes it. `Kowalski` after a space, after a quotation mark, and at the start of a line may be three different token sequences. Byte-level BPE additionally splits non-ASCII characters — `ś`, `ü`, `ż` — across multiple tokens, and the split depends on surrounding bytes. A trie built from one tokenization of the source will therefore reject continuations that are perfectly valid under another, causing the constraint to dead-end mid-field on text that demonstrably exists in the document.

CopyGuard sidesteps this entirely by matching on **decoded strings**. Each token id is mapped to the literal text it emits (via `tokenizer.decode`, which resolves byte-level BPE artifacts such as the `Ġ`/`Ċ` markers into real characters), and those strings populate a character trie. Matching walks the trie against the *raw source text*, so token boundaries never enter the comparison. Tokenization becomes an implementation detail of the model rather than a constraint on the method.

The cost is one full vocabulary decode per model — a few seconds, cached to disk — and a trie build measured in milliseconds (§4).

### 2.3 Complexity

Querying the allowed set at a given offset costs `O(L)` where `L` is the longest token string, **independent of vocabulary size**: the trie walk consumes one source character per step and collects token ids at terminal nodes. Total per-decode-step cost is `O(|E| · L)`.

This matters for the practicality claim. A naive implementation testing all `|V|` tokens by string comparison is `O(|V| · |S|)` per step — on a 151k vocabulary this is far too slow to sit inside a decode loop. The trie makes the constraint essentially free relative to a forward pass (§4).

### 2.4 Abstention

Stop tokens are never masked. This is a deliberate design decision, not an implementation convenience.

A constraint that forced non-empty output would not eliminate hallucination — it would convert it into a different error. Faced with a document that does not contain the requested field, a model forced to emit *something* from the source would emit an arbitrary substring: a *grounded* error rather than an invented one, but an error nonetheless, and arguably a more insidious one because it passes verbatim validation.

By leaving the stop token always reachable, the empty span becomes expressible and is treated as valid. It encodes "the model declined to copy" — the correct answer when the field is absent. This makes the constraint's guarantee conditional but honest: *whatever is emitted is verbatim*, and the model may emit nothing.

## 3. Related work

> **This section is deliberately unwritten.** The citations have not yet been verified against primary sources, and unverified citations in a research proposal are worse than an acknowledged gap. What follows is the survey plan, not the survey. It must be completed before this document is circulated as a proposal.

The novelty claim of this work depends entirely on this section, and it should be approached skeptically. **The most likely honest outcome is that the *mechanism* is not novel and the *application* is the contribution.** Specifically, building an index over the decoded vocabulary to mask logits is plausibly standard practice in existing structured-generation libraries; if so, that must be stated plainly rather than glossed over.

Three bodies of work need to be surveyed and positioned against:

**3.1 Grammar- and schema-constrained decoding.** Outlines (Willard & Louf), Microsoft Guidance, llama.cpp GBNF grammars, XGrammar, SynCode. The critical question: **how do these align a character-level automaton with a subword vocabulary?** Outlines in particular is understood to precompute an index mapping automaton states to allowed token ids. If that mechanism is materially the same as the trie described in §2.2, then §2.2 is a re-derivation of known technique, and the report must say so. This is the single most important thing to check.

**3.2 Constrained semantic decoding.** PICARD (Scholak et al., EMNLP 2021) for incremental parsing during SQL decoding, and Synchromesh (Poesia et al., ICLR 2022). These established the general pattern of rejecting tokens during decoding to enforce a target-language property; the relationship to enforcing a *substring-of-input* property needs articulating.

**3.3 Copy mechanisms.** Pointer networks (Vinyals et al.), CopyNet (Gu et al.), pointer-generator networks (See et al.). These are the closest *conceptual* ancestor and the contrast is likely the sharpest framing available: copy mechanisms give the model an *architectural bias* toward copying, learned at training time and still probabilistic. The present method imposes copying as a *decoding-time constraint* on an unmodified, off-the-shelf model — no retraining, and a hard guarantee rather than a bias. If that contrast holds up, it is the strongest honest positioning.

**3.4 The direct-hit search.** Prior work specifically on constraining generation to verbatim spans of a source document for hallucination prevention in extraction. This must be searched hard and in good faith — terms such as "verbatim constrained decoding", "extractive constrained decoding", "substring-constrained generation", "grounded decoding for faithfulness". If this exists, it is direct prior art and the contribution reduces to the evaluation (§6) rather than the method.

**Provisional positioning, to be confirmed or retracted.** The likely defensible claim is *not* "a new constrained-decoding mechanism" but "the application of established constrained-decoding machinery to the verbatim-copy property, with abstention as a first-class design element (§2.4), evaluated as a faithfulness intervention for small models (§6, Q2)." The novelty should be claimed at that altitude until §3.1 and §3.4 are settled.

## 4. Evaluation

Two properties are evaluated: **correctness** of the incremental constraint logic, and **cost and selectivity** against a production-scale vocabulary. Both are measured without model weights, because the constraint is a property of the tokenizer vocabulary and the source text — not of the network.

**Setup.** Full Qwen2.5 vocabulary (151,643 decodable token ids). Five semi-structured documents in English, German and Polish, chosen to include diacritics, mixed numeric conventions, and the record-like shape the method targets. 150 randomized decode walks, seed fixed. Reproduce with `python benchmarks/bench_constraint.py`.

### 4.1 Correctness (differential testing)

`CopySpan` maintains its candidate offset set incrementally, which is where subtle bugs live. It is checked at every decode step against a deliberately naive reference implementation that keeps no state: it rescans the source for all occurrences of the emitted text, then tests all 151k tokens by direct string comparison. The reference is far too slow to ship, which is exactly why it is trustworthy as an oracle.

Additionally, every accepted token is checked against the core invariant — that the emitted text remains a substring of the source.

| | |
|---|---|
| Decode steps checked | 658 |
| Random walks | 150 |
| Divergences from reference | **0** |
| Invariant violations (text escaped source) | **0** |

### 4.2 Selectivity and cost

Selectivity is the measurement that carries the research claim. A constraint that admitted a large fraction of the vocabulary would bind only nominally, and the guarantee would be weak in practice.

| Metric | Value | As % of vocabulary |
|---|---|---|
| Allowed tokens, span start (may begin anywhere) | 154 | 0.10% |
| Allowed tokens, span anchored (steps 1+) | **2.1** mean, 2 median, 23 max | **0.001%** |
| `allowed()` latency | 0.004 ms mean, 0.025 ms p95 | — |
| Trie build (one-off, amortized over all requests) | 101 ms | — |

Once a span is anchored, roughly **two tokens in the entire 151k vocabulary** remain legal. The constraint is not a soft preference; it collapses the decision space almost completely, and what remains is precisely the set of genuine continuations of the source.

Masking costs ~4µs per step against a forward pass measured in milliseconds — three orders of magnitude smaller, i.e. free in any practical sense. The one-off trie build is amortized across every request for that model.

### 4.3 What is not evaluated

No end-to-end extraction experiment with a live model has been run. **No accuracy, F1, or hallucination-rate reduction is claimed** in this report. The results above establish that the constraint is correct, tight, and cheap — they say nothing about whether a constrained model selects the *right* span, which is the central open empirical question (§6).

This gap is stated plainly because it determines what the next phase of work must be.

## 5. Limitations

**Substring, not span-identity.** The guarantee is that the output occurs *somewhere* in the source. It does not guarantee the model copied the *contextually correct* occurrence. A document naming two people permits either name; a document with several dates permits any of them. The constraint eliminates *invention*, not *misselection* — and misselection remains a real error mode that this method does not address.

**No normalisation.** Fields that legitimately require reformatting — dates to ISO 8601, currency strings to decimals, name reordering — are by construction impossible under a verbatim constraint. These must be handled as a separate post-processing stage over the extracted verbatim span. The method therefore applies to *extraction*, not to *transformation*.

**Single field per span.** Structured multi-field output (a JSON record with several verbatim fields) requires composing this constraint with a schema/grammar constraint, so that the decoder is simultaneously restricted to well-formed JSON and to verbatim field values. This composition is not yet implemented and its interaction is non-trivial: the two constraint sets must intersect, and an empty intersection would stall the decoder.

**Adversarial and degenerate sources.** A source containing near-arbitrary character sequences (base64 blobs, long digit strings) weakens the constraint, because a large fraction of plausible strings genuinely *are* substrings. Selectivity is a function of source entropy; the 0.001% figure holds for natural documents, not universally.

**Batched decoding.** The MLX binding assumes the 1-D token array `mlx_lm.generate_step` passes to logits processors. Batched decoding would require revisiting the token-replay logic, which currently indexes a single sequence.

## 6. Research directions

The prototype establishes feasibility. The open questions are empirical and are what a thesis would address.

**Q1 — Does constraint help or hurt accuracy?** The central question. Masking guarantees verbatimness but *changes the distribution the model samples from*. It is not obvious that this improves end-to-end field accuracy: constraint may rescue a model from corruption, or it may force a confused model into a confidently wrong real substring. Requires a benchmark with gold spans (CORD, FUNSD, SROIE, or a clinical set) comparing unconstrained, prompted, and constrained decoding on exact-match accuracy, hallucination rate, and abstention correctness.

**Q2 — How does the benefit scale with model size?** Hypothesis: constraint is most valuable for *small* models, which corrupt verbatim copying most often, and asymptotically less valuable as models grow reliable. If true, this is a strong practical argument — it makes small local models viable for high-stakes extraction, which is a meaningful deployment claim.

**Q3 — Does the constraint improve or degrade abstention?** Does an always-available stop token make models more willing to correctly return empty on absent fields, or does the collapsed decision space make spurious copying *more* likely by removing the fluent alternatives?

**Q4 — Composition with schema constraints.** Extending to whole structured records requires intersecting verbatim and grammar constraints (§5). This is the most substantial engineering contribution available and is where the method would become practically deployable.

**Q5 — From substring to span-identity.** Addressing the misselection limitation: constrain not merely to *a* substring but to a contextually licensed one, e.g. by conditioning on attention over source positions or by restricting candidate offsets using a retrieval or tagging prior.

## 7. Reproducibility

```bash
pip install -e ".[dev,bench]"
python -m pytest                        # 15 tests
python benchmarks/bench_constraint.py   # regenerates every number in §4
```

The core constraint (`copyguard/constraint.py`) has zero dependencies and is pure Python over strings, so it ports to any inference stack exposing a logits hook. Only `copyguard/decoder.py` is MLX-specific. All §4 results are produced by the benchmark script under a fixed seed.
