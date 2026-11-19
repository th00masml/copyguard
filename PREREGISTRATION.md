# Preregistration: difficulty, model family, and abstention

Written and committed on 2026-11-19, before any of the data in §3 was built or any model in
§4 was run on it. The git commit that adds this file is the timestamp. Any change after that
commit is a deviation and goes into §9 with its date and reason; the hypotheses, thresholds
and analysis below are not edited in place.

Why this exists. REPORT.md §4.5 offered the difficulty account (the constraint helps where
copying is hard) after seeing that CORD did not replicate the synthetic corpus. §4.6 tested
it on one German corpus. One corpus chosen by the person who formed the hypothesis, with
7 fixes against 0 breaks at one model size, is weak confirmation. This document fixes in
advance what would count as confirmation and what would count as refutation, on data large
enough to tell them apart.

## 1. What has already been seen

Everything here is exploratory and informed the hypotheses. None of it is confirmatory.

- REPORT.md §4.3, §4.5, §4.6: all results on the synthetic corpus (177 trials), CORD
  (50 receipts, 239 trials) and XFUND German (45 forms from the train split, 265 trials),
  Qwen2.5 0.5B to 7B, three arms everywhere and five on the synthetic corpus.
- The field-level split below, computed with `benchmarks/analyze_difficulty.py` (the
  definition of `hard` was written before this split was computed, but on data already seen):

  | Corpus, Qwen2.5-0.5B | hard: n, fixes | easy: n, fixes | Fisher p |
  | --- | --- | --- | --- |
  | synthetic | 43, 2 | 104, 6 | 1.00 |
  | CORD | 0, 0 | 189, 0 | n/a |
  | XFUND de | 68, 5 | 152, 2 | 0.03 |

  On XFUND the fixes sit in hard fields. On the synthetic corpus they do not: 6 of the 8
  fixes are on short ASCII fields, all six in Polish documents. So whatever made Polish
  documents benefit at 0.5B, it is not a property of the field being copied as defined here.
  That is why §2 separates a field-level hypothesis (H1) from a language-level one (H2).
- 7B, synthetic corpus, absent fields: constrained against abstain-tuned is 2 against 9
  discordant pairs in 30, exact McNemar p = 0.065. The REPORT's "the prompt beats the
  constraint on abstention" rests on that.

## 2. Hypotheses

Alpha 0.05, two-sided exact tests throughout. Within H2 and within H3, Holm correction
across the tests listed. The strict scorer (output equals gold) is primary; the
contains-gold scorer of `analyze_lenient.py` is reported alongside and decides nothing.

A fix is a present field the constrained arm gets exactly right and the prompted arm does
not; a break is the reverse. The two arms share the prompt, so the pair isolates the mask.

H1, field-level difficulty (primary). On Qwen2.5-0.5B-Instruct, pooled over the new XFUND
fixtures of the five Latin-script languages (German, French, Spanish, Italian, Portuguese;
§3), the fix rate is higher among hard present fields than among easy ones. `hard` means
the gold value contains a character above U+007F or is at least 20 characters long
(`analyze_difficulty.features`, `LONG = 20`). Japanese and Chinese are left out of H1
because every one of their fields is hard by that definition, so pooling them would
compare languages, not fields; they enter H2.
Test: Fisher's exact test on the 2x2 table stratum by fixed
(`analyze_difficulty.py --pair … --pair …`, five pairs).
Supported if p < 0.05 and the hard rate is the higher one. Refuted if p >= 0.05 or the easy
rate is higher; REPORT.md §4.6 and §6 Q6 then withdraw the claim that the account was
predictive, and say so.

H2, language-level effect (secondary). On Qwen2.5-0.5B-Instruct, in each of the seven
XFUND languages, fixes exceed breaks. Test: exact McNemar per language, Holm across seven (`lang_mcnemar_holm` in the output of
`analyze_difficulty.py` over all seven pairs).
Supported if at least five languages have more fixes than breaks and no language has
significantly more breaks than fixes. No directional prediction is made about CJK against
Latin-script languages; that comparison is reported as exploratory.

H3, the pattern is not a Qwen property (secondary). Run on the Llama ladder
(Llama-3.2-1B, Llama-3.2-3B, Llama-3.1-8B, all `mlx-community/*-bf16`) over the synthetic,
CORD-400 and all XFUND fixtures:
- H3a. In every model-corpus cell, breaks are at most 1% of present fields.
- H3b. Pooled over corpora, the fix rate at 1B is higher than at 8B (Fisher).
- H3c. Of the hallucinations the mask removes, more become misselections than become exact,
  pooled over corpora, at each size from 3B up (sign test on the two counts).
Gemma-3-1B and Phi-3.5-mini are run on the same fixtures and reported descriptively, one
point per family, without tests.

H4, abstention on a powered sample (secondary). On CORD-400 and the pooled XFUND fixtures,
each with at least 100 absent fields (power 0.97 at the discordance observed at 7B, §6), at
the largest rung of each family (Qwen2.5-7B, Llama-3.1-8B), all five arms:
- H4a. abstain-tuned abstains correctly more often than constrained (McNemar), which is
  what REPORT.md Q3a found on 30 trials.
- H4b. constrained-tuned abstains correctly more often than abstain-tuned (McNemar), which
  is Q3b.

Checks, not hypotheses. Every non-empty output of a masked arm is a substring of its
document (`tests/test_results.py` asserts this for every committed file); a single violation
is a bug and stops the analysis until it is explained. Fixture validation
(`validate_fixture.py`) must pass before any run.

## 3. Data

All built with the committed builders at the commit that adds this file, then committed
themselves before any model sees them (a second timestamp).

- XFUND, seven languages (German, French, Spanish, Italian, Portuguese, Japanese, Chinese),
  train and validation splits, every form:
  `build_xfund_fixture.py --lang L --split all --docs 1000 --max-fields 8 --absent-per-doc 2`.
  Exclusion fixed in advance: the 45 German forms already used in REPORT.md §4.6 (the ids in
  the committed `extraction_xfund_de.json`) are dropped with `--exclude`. Applied to every
  language it removes nothing outside German, since the ids are language-prefixed.
- CORD-400: `build_cord_fixture.py --docs 400 --absent-per-doc 2 --exclude …`. The 50
  receipts already used are dropped by id in the same way.
- The synthetic corpus as committed, for H3 only.

Minimum sizes. H1 needs 300 present fields per stratum for power 0.80 at a fix rate of 4%
against 0.5% (`analyze_difficulty.py --power`). H4 needs 100 absent fields per corpus. If a
fixture comes out smaller, it is run anyway and the shortfall is reported; no documents are
added after any result is seen.

The XFUND-derived fixtures are CC BY-NC-SA 4.0 (DATA_LICENSES.md).

## 4. Models and decoding

Qwen2.5 0.5B, 1.5B, 3B, 7B Instruct and the Llama, Gemma and Phi models of
`bench_extraction.FAMILIES`, all MLX bf16. Greedy, temperature 0, `--max-tokens 64`, the five
arms of `bench_extraction.ARMS` with their prompts as committed. Package versions are those
of `requirements.txt`. Model revisions are whatever the Hub serves on the day of the run, and
`bench_extraction.py` records the resolved commit hash of each in the results file.

## 5. Analysis

`analyze_difficulty.py` for H1 and H2, `analyze_extraction.py` and `analyze_lenient.py` for
H3 and H4, at the commit that adds this file. Any new analysis code written after data
collection is exploratory and labelled so.

## 6. Sample-size reasoning

`python benchmarks/analyze_difficulty.py --power` prints the simulations. In short: 150
fields per stratum give power 0.35 for H1 at the effect sizes above, 300 give 0.80. On
absent fields, the 30 trials of REPORT.md §4.3 give power 0.47 for the 7B abstention
comparison; 100 give 0.97.

## 7. What will be reported regardless of outcome

Every hypothesis, supported or not; every model-corpus cell, including empty ones; the
fixture sizes; the deviations in §9. REPORT.md is updated in the same commit that adds the
results files.

## 8. How to run

```bash
pip install -r requirements.txt
```

Every output goes to a `prereg_*` name, so nothing overwrites the committed fixtures the
tests pin. `--exclude` drops the documents already used.

```bash
for L in German French Spanish Italian Portuguese Japanese Chinese; do python benchmarks/build_xfund_fixture.py --lang $L --split all --docs 1000 --max-fields 8 --absent-per-doc 2 --exclude benchmarks/fixtures/extraction_xfund_de.json --out benchmarks/fixtures/prereg_xfund_$L.json; done
```

```bash
python benchmarks/build_cord_fixture.py --docs 400 --absent-per-doc 2 --exclude benchmarks/fixtures/extraction_cord.json --out benchmarks/fixtures/prereg_cord400.json
```

Commit the fixtures, then, per fixture and family:

```bash
python benchmarks/bench_extraction.py --family qwen --fixture benchmarks/fixtures/prereg_xfund_French.json --out benchmarks/results_prereg_xfund_French_qwen.json
```

8B at bf16 needs about 16 GB for weights alone; 32 GB of unified memory is the practical floor.

## 9. Deviations

- 2026-11-19, the same day, before any data was built. §1 said of the synthetic corpus that
  "6 of the 8 fixes are on short ASCII fields, all six in Polish documents". The six easy
  fixes are four Polish, one German, one English; the two hard fixes are Polish names. Polish
  documents hold 6 of the 8 fixes, 2 of them on hard fields. §1 is left as committed, and
  this entry corrects it. The hypotheses, data, models and analysis are unchanged; the
  correction does not bear on them, since H1 and H2 were already split for exactly this
  reason. `tests/test_difficulty.py` now pins the per-fix breakdown.
