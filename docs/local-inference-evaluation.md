# Local inference evaluation (oMLX)

Working notes from evaluating local models served by oMLX as a replacement for the Codex
(OpenAI) categorization backend. The goal is to stop sending documents to OpenAI while keeping
label quality close to the Codex baseline. Classification runs as a batch job, so latency
matters much less than quality.

The evaluation harness is in `evals/`. Documents, reference labels and run outputs live in
`evals/data/`, which is git-ignored because it contains private documents. This file holds only
aggregate, non-identifying results.

Status (2026-12-12): evaluation complete. With guidance that states the archive's facts, the local
pipeline scores 85% all-four-correct on held-out documents, against 82% for Codex, and a blind
judge prefers its answers 46 to 38. See "Conclusion".

## Setup

- **Server:** oMLX on a 16 GB Apple Silicon Mac. The memory guard is set to a custom 13 GB
  ceiling, which fits roughly one 9B 4-bit chat model, one 4-bit decision model and a small
  embedding model at the same time.
- **Baseline:** the production Codex configuration (`gpt-6-luna`, reasoning effort low,
  5,000 OCR characters, original file attached).
- **Sample:** 150 documents stratified across document types, storage paths, tags, emails,
  images and documents with empty OCR. Documents already marked as failed are excluded. The
  development subset is every third document of the sample (50 documents); the other 100 are
  held out for the final comparison.
- **Fields scored:** document type, tags (exact set), correspondent, storage path, document
  date. "All 4" means type, tags, correspondent and storage path are all correct.

## Reference ("gold") labels

The existing Paperless labels were assigned by Codex without supervision, so they were not used
directly as ground truth.

1. An Opus reviewer checked the existing labels for each document against the production
   labelling rules (`metadata_guidance`), opening page images where needed. 92 of 150 documents
   had at least one field corrected, most often the date (scan or import dates instead of issue
   dates), a missing storage path, or tags applied where an address only appeared incidentally.
2. `gpt-6.2-sol` labelled every document independently, without seeing the existing or Opus
   labels. It agreed with Opus on 92–99% of type, tag, correspondent and storage-path labels
   but only 76% of dates.
3. `gpt-6.1-terra` settled the 54 documents where they disagreed, looking at the document
   itself. Tags the two labellers disagreed on count as correct either way, and alternatives
   the reviewers marked as defensible are also accepted.

**Caveat:** the existing labels came from Codex, and two of the three reviewers are OpenAI
models, so the reference may favour Codex's style of labelling. A blind, non-OpenAI comparison
on the documents where Codex and the local pipeline disagree is still to do.

## Results (development subset, 50 documents)

| Pipeline | Type | Tags | Corr. | Path | Date | All 4 | s/doc |
|---|---|---|---|---|---|---|---|
| Codex baseline | 96% | 100% | 96% | 100% | 74% | **92%** | 10 |
| Qwen3.5-9B, single prompt, ID answers | 78% | 32% | 78% | 74% | 70% | 16% | 19 |
| Qwen3.5-9B, single prompt, name answers | 80% | 32% | 90% | 76% | 72% | 20% | 18 |
| Qwen3.5-9B + 8 similar documents | 92% | 76% | 98% | 100% | 70% | 70% | 37 |
| Qwen3.5-9B + similar docs + thinking (budget 3000) | 94% | 94% | 98% | 96% | **82%** | 84% | 206 |
| Qwen 4B facts → Clef-flash-4bit decisions | 96% | 88% | 88% | 96% | 72% | 70% | 32 |
| … + 8 similar documents | 94% | 94% | 96% | 94% | 72% | 78% | 41 |
| … with Clef-flash-8bit | 94% | 90% | 98% | 94% | 72% | 76% | 44 |
| … with OpenJev-Flash-9B-4bit | 94% | 90% | 98% | 90% | 72% | 74% | 39 |
| … with Qwen 9B extracting facts instead of 4B | 94% | 94% | 96% | 92% | 76% | 76% | 47 |
| Clef type/tags + Qwen 9B (similar docs) correspondent/path | 94% | 94% | 98% | 100% | 72% | **86%** | 78 |
| Vote of Clef, OpenJev and Qwen 9B (all with similar docs) | 94% | 94% | 98% | 96% | 72% | 84% | 118 |

On the full 150-document sample, the Codex baseline gets 85% all four correct (type 95%,
tags 97%, correspondent 94%, path 98%, date 73%).

With 50 documents, one document is 2 percentage points, so differences of a few points are
within noise.

## End-to-end results (production agent, all 150 documents)

`agent-v1b` is the production `OmlxAgent` with default settings: Qwen 9B for vision,
extraction and classification, Clef-flash-4bit for type and tags, 8 similar documents, and the
new-correspondent confirmation step. It ran through `evals/run_agent.py` exactly as production
would.

| Run | Subset | Type | Tags | Corr. | Path | Date | All 4 | s/doc |
|---|---|---|---|---|---|---|---|---|
| Codex baseline | held-out 100 | 94% | 96% | 93% | 97% | 73% | **82%** | 11 |
| agent-v1b | held-out 100 | 93% | 95% | 93% | 93% | 68% | 77% | 64 |
| Codex baseline | emails (29) | 97% | 97% | 97% | 97% | 62% | 86% | 9 |
| agent-v1b | emails (29) | 90% | 90% | 93% | 97% | 69% | 72% | 57 |
| Codex baseline | images / no OCR (13) | 85% | 100% | 100% | 100% | 100% | 85% | 9 |
| agent-v1b | images / no OCR (13) | 85% | 100% | 92% | 85% | 69% | 69% | 69 |

### Blind check, with a judge outside the OpenAI family

To check for bias in the reference labels, Claude Sonnet judged every field where Codex and
agent-v1b disagreed (108 items across 79 documents). The two answers were shown as anonymous
"A" and "B" in random order. Overall: Codex 54, local 37, equally good 13, both wrong 4.

| Field | Codex better | Local better | Equal | Neither |
|---|---|---|---|---|
| Correspondent | 4 | 8 | 0 | 1 |
| Document type | 10 | 11 | 5 | 1 |
| Tags | 10 | 8 | 2 | 0 |
| Storage path | 14 | 3 | 4 | 0 |
| Document date | 16 | 7 | 2 | 2 |

So the reference labels were not hiding a local advantage. The local pipeline is level with or
better than Codex on correspondent, type and tags, and loses mainly on two fields:

- **Storage path:** it gave an owner to documents that name no one (retail receipts, product
  photos), and followed similar documents' paths when this document was addressed to one
  person.
- **Date:** it returned a date where none is printed (due dates, birth dates, promotion dates,
  period starts) and sometimes mis-copied the year from screenshot filenames.

The classification prompt now covers both cases explicitly: decide storage path from who this
document is addressed to (null when it names no one), and return a null date rather than a due,
birth, promotion or period-start date.

### After the prompt fix (agent-v1c)

| Run | Subset | Type | Tags | Corr. | Path | Date | All 4 | s/doc |
|---|---|---|---|---|---|---|---|---|
| Codex baseline | all 150 | 95% | 97% | 94% | 98% | 73% | **85%** | 11 |
| agent-v1c | all 150 | 92% | 95% | 95% | 98% | 72% | 82% | 64 |
| Codex baseline | held-out 100 | 94% | 96% | 93% | 97% | 73% | **82%** | 11 |
| agent-v1c | held-out 100 | 93% | 95% | 92% | 98% | 69% | **81%** | 65 |
| agent-v1c | emails (29) | 90% | 90% | 93% | 97% | 66% | 72% | 58 |
| agent-v1c | images / no OCR (13) | 85% | 100% | 92% | 100% | 69% | 77% | 70 |

Blind Sonnet judge on the 96 fields where Codex and agent-v1c disagree: Codex 45, local 37,
equally good 8, both wrong 6.

| Field | Codex better | Local better | Equal | Neither |
|---|---|---|---|---|
| Correspondent | 4 | 8 | 0 | 1 |
| Document type | 12 | 11 | 4 | 0 |
| Tags | 10 | 9 | 1 | 0 |
| Storage path | 8 | 4 | 0 | 0 |
| Document date | 11 | 5 | 3 | 5 |

**Where it stands:** on held-out documents the local pipeline is within about one point of
Codex on the reference labels. Blind judging still prefers Codex slightly, mostly on dates.
The clearest remaining weakness is cover emails ("your statement is attached", "your energy
transfer is complete"). The decision model labels these as the attached document's type and
tags instead of Notice.

## Findings

- **Small chat models over-tag.** On its own, Qwen3.5-9B adds tags whose rules plainly don't
  apply, for example "utilities" on a furniture receipt. Constraining answers to option names
  (instead of numeric ids) did not fix this; the model genuinely believes the tags apply.
- **Answer with names, not ids.** Small models also mix up numeric option ids. Prompts for local
  models list options by name, the output schema constrains names with enums, and the code maps
  names back to ids.
- **Similar-document examples are the biggest single improvement.** Showing the eight most
  similar already-labelled documents (embedding search over filename + OCR) teaches the
  archive's conventions: which correspondent name is used for a sender, whose storage path a
  recurring account belongs to, which tags recurring documents get. Correspondent and storage
  path accuracy jump to 96–100%.
- **Decision models (Clef, OpenJev) are good at document type and tags.** They return a
  probability per option instead of generating text, which avoids over-tagging. They are weaker
  on correspondents, and slow when given hundreds of options. A single 251-option correspondent
  question took about 77 s, so correspondents are now offered as a shortlist of about 15 likely
  candidates.
- **Thinking helps a lot, but only when set up correctly.**
  - A `response_format` JSON-schema grammar applies from the first generated token and
    silently suppresses reasoning (0 reasoning tokens). In thinking mode the schema has to go in
    the prompt, and the answer is parsed after the reasoning.
  - Greedy decoding (temperature 0) with thinking loops and never finishes. Qwen's recommended
    sampling (temperature 0.6, top_p 0.95, top_k 20) with presence penalty 1.0 and an oMLX
    `thinking_budget` of 3,000 tokens produces answers.
  - With examples, thinking fixes most over-tagging and gives the best dates of any setup.
    It costs about 3.5 minutes per document.
- **Bigger or different decision models didn't help.** Clef-8bit (about 10.7 GB) was no better
  than 4-bit and is slower. OpenJev was slightly worse than Clef. oMLX doesn't expose OpenJev's
  per-size calibration settings, so its probabilities may be miscalibrated.
- **The 9B model can do every chat stage.** Using Qwen 9B for fact extraction instead of 4B made
  no difference, so one chat model can handle vision, extraction and classification, which keeps
  memory within the 13 GB ceiling.
- **Per-tag threshold tuning isn't worth it.** Moving the decision threshold between 0.5 and
  0.6 changed tag accuracy by one document.
- **Prompt caching matters.** Putting the long option list before the document text lets oMLX
  reuse the cached prefix between documents, which cut a 5,000-token prompt from about 40 s to
  about 10 s.
- **Memory guard pitfalls.** Two models loading at once, or another process loading an embedding
  model, causes 507 "projected memory would exceed the ceiling" errors. Eval runs load one model
  setup at a time.

## Production implementation

`agent: omlx` selects `llm/omlx/agent.py`. The defaults mirror the "Clef type/tags + Qwen
correspondent/path" setup above:

1. Paperless OCR, or a Qwen 9B vision transcription or description when OCR is missing or the
   file is an image.
2. The 8 most similar labelled documents from an embedding index. Embeddings come from
   Qwen3-Embedding-0.6B and are cached locally, keyed by document id and modified time.
3. Fact extraction (Qwen 9B).
4. Classification of title, date, correspondent and storage path (Qwen 9B, names
   schema-constrained).
5. Document type and tags from Clef-flash-4bit decisions (threshold 0.5).

Thinking mode is available through `omlx.thinking`, `thinking_budget` and the sampling
settings.

### Thinking mode end to end (agent-v2c)

This run used Qwen 9B with thinking (budget 3,000, temperature 0.6, top_p 0.95, top_k 20,
presence penalty 1.0), no decision model, and the same prompt fixes. It covered the 100
held-out documents.

| Run | Type | Tags | Corr. | Path | Date | All 4 | s/doc |
|---|---|---|---|---|---|---|---|
| Codex baseline | 94% | 96% | 93% | 97% | 73% | **82%** | 11 |
| agent-v1c (defaults) | 93% | 95% | 92% | 98% | 69% | **81%** | 65 |
| agent-v2c (thinking) | 95% | 92% | 93% | 96% | 74% | 77% | 260 |
| v2c with v1c's tags | 95% | 95% | 93% | 96% | 74% | 80% | 325 |

Thinking gives slightly better document types and dates, but over-tags again (tag precision 79%)
and is four times slower. It is not the default.

## Date extraction experiments

Dates were the weakest field for every system. `evals/date_eval.py` tests ways of answering
only the document-date question, on all 150 documents, against the reference dates (including
alternatives the reviewers accepted).

| Method | All 150 | Held-out 100 |
|---|---|---|
| Codex baseline (as part of full categorization) | 73% | 73% |
| agent-v1c (date from the combined classification prompt) | 72% | 69% |
| NuExtract3 (4-bit), template extraction | 69% | 68% |
| Qwen 9B, dedicated date prompt, OCR text only | 77% | 76% |
| Ministral 3 14B (MXFP4), dedicated date prompt, OCR text only | 65% | 64% |
| Gemma 4 E4B (4-bit), dedicated date prompt, OCR text only | 72% | 72% |
| Clairic-flash used as a plain chat model, OCR text only | 77% | 77% |
| Clairic-flash used as a plain chat model, OCR + first page image | 77% | 74% |
| Qwen 9B, dedicated date prompt, OCR + first page image | **83%** | **80%** |

The dedicated prompt spells out which date counts for each document kind (letter date, invoice
date not due date, statement date, email sent date, receipt transaction date, capture date for
screenshots and photos) and allows null. Showing the first page image as well adds about
5 points: letterhead dates often end up out of order in OCR text. Both are now part of the agent
(`omlx.date_model`, `omlx.date_vision`). Qwen 9B with thinking was stopped after 17 documents:
at about 130 s per document it was not worth finishing for a field that already reaches 83%
without it. Other model families did not beat Qwen 9B.

**Clairic** (Cloudflare's structured-extraction model, which answers dates through a
dedicated typed head) cannot be evaluated properly through oMLX. oMLX loads it as an ordinary
vision chat model, and its typed date head needs Clairic's own runtime (`clairic_mlx`, which
also pulls in PyTorch). Using it would mean running that runtime as a separate service on the
Mac.

## Email awareness and the date stage (agent-v1d)

Changes from agent-v1c:
- Emails are detected from their header lines. Both the classifier and the decision model are
  told to classify the email itself, not the document it announces.
- The date comes from the dedicated date question, which also sees the first page image.

| Run | Subset | Type | Tags | Corr. | Path | Date | All 4 | s/doc |
|---|---|---|---|---|---|---|---|---|
| Codex baseline | held-out 100 | 94% | 96% | 93% | 97% | 73% | 82% | 11 |
| agent-v1c | held-out 100 | 93% | 95% | 92% | 98% | 69% | 81% | 65 |
| **agent-v1d** | held-out 100 | 94% | 95% | 93% | 99% | **75%** | **83%** | 84 |
| Codex baseline | all 150 | 95% | 97% | 94% | 98% | 73% | 85% | 11 |
| agent-v1d | all 150 | 93% | 95% | 95% | 99% | 78% | 83% | 83 |
| Codex baseline | emails (29) | 97% | 97% | 97% | 97% | 62% | 86% | 9 |
| agent-v1c | emails (29) | 90% | 90% | 93% | 97% | 66% | 72% | 58 |
| agent-v1d | emails (29) | 97% | 90% | 93% | 97% | 97% | 76% | 75 |

Blind Sonnet judge on the 107 fields where Codex and agent-v1d disagree: **local 53, Codex 43**,
equally good 11, both wrong 0. Earlier versions lost: v1b 37–54, v1c 37–45.

| Field | Codex better | Local better | Equal | Neither |
|---|---|---|---|---|
| Correspondent | 3 | 7 | 3 | 0 |
| Document type | 9 | 12 | 4 | 0 |
| Tags | 10 | 9 | 2 | 0 |
| Storage path | 7 | 4 | 0 | 0 |
| Document date | 14 | 21 | 2 | 0 |

On held-out documents the local pipeline now edges out Codex on all four fields, and does
better on dates. Both the reference labels and the blind judge agree. Email document types and dates improved sharply. Email tags (90%) remain the
main gap to Codex.

## Other model families (whole pipeline)

The same agent ran with every chat stage (vision, extraction, classification, date) switched
from Qwen3.5-9B to another model family, keeping Clef-flash-4bit for type and tags. Results are
on the 50-document development subset.

| Chat model | Type | Tags | Corr. | Path | Date | All 4 | Errors | s/doc |
|---|---|---|---|---|---|---|---|---|
| Codex baseline | 96% | 100% | 96% | 100% | 74% | 92% | 0 | 10 |
| Qwen3.5-9B 4-bit (agent-v1d) | 90% | 96% | 100% | 98% | 84% | 84% | 0 | 81 |
| Gemma 4 E4B 4-bit | 96% | 92% | 96% | 100% | 80% | 84% | 0 | 51 |
| Ministral 3 14B MXFP4 | 72% | 86% | 68% | 74% | 52% | 64% | 14 | 93 |

- **Gemma 4 E4B** matched Qwen on the development subset but fell behind on the held-out
  documents: 78% all-four-correct, against 83% for Qwen (agent-v1d) and 82% for Codex. Most of
  the loss is document type (90% vs 94%). It is about 40% faster (51 vs 84 s per document).
  Qwen stays the default.
- **Ministral 3 14B** (a 7 GB download) does not fit on a 16 GB Mac even on its own. Loaded, it
  occupies about 11.9 GB, and the classification prompts need about 1 GB more, which exceeds the
  prefill limit (12.35 GB under a 13 GB ceiling). Run alongside Clef, 14 of 50 documents were
  aborted. Run alone through the staged runner, every classification prompt was rejected. Its
  date answers were also the weakest (65% in the date-only test).

## Staged evaluation runner

`evals/run_staged.py` runs each agent stage across all documents before the next, with only that
stage's model loaded. It caches stage outputs keyed by model, settings, upstream stages and a
hash of the prompt code, so an experiment recomputes only the stages it changes. Trying a
different decision model, for example, takes minutes instead of hours. On the 50-document
development subset it reproduced the per-document agent-v1d run: identical scores, with one
field of 300 different.

Running it surfaced several oMLX behaviours that the client now handles:
- Unloads are asynchronous. A model that is still unloading answers 409 (busy), and a new model
  can fail to load (507) until the memory is released. The client retries both with backoff.
- Memory held by a loaded model grows over long runs (caches). Eventually its prefill memory
  guard rejects prompts. The client unloads the model and retries once.
- Two concurrent Clef decisions over long inputs push memory past the hard limit, and oMLX then
  aborts requests and reloads the model. The decision stage runs one request at a time.

**Run-to-run variation is about 3 points.** The same default configuration scored 83%
(agent-v1d, per document) and 80% (staged, all stages recomputed) all-four-correct on the
held-out documents. Differences of that size between configurations are within noise.

## Decision model comparison (all 150 documents, other stages shared)

| Decision model | Held-out type | Held-out tags | Held-out all 4 | Notes |
|---|---|---|---|---|
| Clef-flash-4bit (default) | 94% | 95% | 80–83% | |
| OpenJev-Flash-9B-4bit | 92% | 89% | 72% | over-tags (tag precision 72%) |
| Clef-flash-8bit | — | — | — | does not fit: 10.4 GB model plus the longer decision inputs exceeds the memory guard; oMLX drops the connections |

## Real filenames, guidance v2 and reproducibility

**Eval harness fix.** Until this point, the harness named attachments after the local copies
(`original.pdf`, `archive.pdf`), so the agent never saw the document's real filename (for
example "Screenshot 2025-01-31 at 9.00.00 am.png"). In production the attachment carries the
Paperless filename. Codex was not affected, because it received the filename as the document
title. All local results before this section were measured without the filename.

**Guidance v2.** Most remaining tag and storage-path misses came from facts the production
guidance never states. v2 adds them without changing any rule's intent:
- the name variants each person appears under (initials, maiden names);
- property identifiers such as strata plan and lot numbers;
- that tax includes PAYG payment summaries and annual tax statements;
- exclusions for utility transfer and welcome emails, and for medical invoices that show a
  health-fund rebate;
- that a bill for the shared home addressed to one person belongs to that person.

The file is private: it is a variant of the production config, not committed.

| Run (staged, real filenames) | Held-out type | Tags | Corr. | Path | Date | **Held-out all 4** | All-150 all 4 |
|---|---|---|---|---|---|---|---|
| Codex baseline | 94% | 96% | 93% | 97% | 73% | 82% | 85% |
| Production guidance (2 identical runs) | 93% | 95% | 91% | 96% | 80% | 80% | 81% |
| **Guidance v2** | 93% | **98%** | 92% | **98%** | **80%** | **85%** | **86%** |

Blind Sonnet judge on the 102 fields where Codex and guidance v2 disagree: **local 46, Codex
38**, equally good 16, both wrong 2. Local is better on dates (21 vs 11) and tags (9 vs 5),
level on correspondent (6 vs 6) and type (8 vs 9), and still behind on storage path (2 vs 7).
The storage-path losses are mostly receipts and photos that name no one but were given an
owner anyway. One judge batch returned boilerplate reasons and was redone with stricter
instructions (open the page image for every date, type and path item).

**Reproducibility.** Once the staged runner restarted oMLX whenever it held excess memory, two
fresh runs of the same configuration gave identical predictions. The earlier run-to-run
variation (about 3–6 points) coincided with the server degrading over long sessions: it held
memory with no model loaded, and the memory guard aborted requests. Because results are now
deterministic, a 5-point gap between configurations is a real difference.

## Technique experiments on guidance v2 (all 150 documents, staged)

| Experiment | Held-out all 4 | All-150 all 4 | Notes |
|---|---|---|---|
| Guidance v2 baseline | 85% | 86% | |
| E3: Clef also chooses storage path | 80% | 83% | worse; adding the question also shifted Clef's type answers |
| E2: 5 classifier samples, majority vote (temperature 0.7) | 87% | 88% | correspondent 3 fixed / 1 broken, path 1/1; ~15-20% slower |
| E2 repeat (fresh samples) | 86% | 86% | voting averages about +1-1.5 points; small and sample-dependent |
| E1: thinking for classification (budget 3000), Clef keeps type/tags | 80% | 83% | worse storage paths (95% vs 98%); 2.4x slower |
| E4: 16 similar documents instead of 8 | 84% | 85% | type slightly better, tags slightly worse (precision 90%); no net gain |
| E5: 10,000 OCR characters instead of 5,000 | 86% | 86% | +1 correspondent on held-out; within one document of baseline; no slower |
| Guidance v3 = v2 + Certificate exclusions (tickets, labels, images) | 85% | 86% | 1 type fixed / 1 broken; Clef largely ignores the added exclusion |
| Combined: v2 + 5-sample vote + 10,000 characters | 86% | 86% | no better than the parts |

Every variant lands at 85–87% held-out and 86–88% on all 150 documents. The improvement over
Codex comes from the guidance; the extra techniques add at most a point or two, inconsistently.

## Conclusion

**The local pipeline is more accurate than Codex on this archive, given guidance that states the
archive's facts.**

| Held-out 100 documents | Type | Tags | Corr. | Path | Date | All 4 | s/doc |
|---|---|---|---|---|---|---|---|
| Codex (`gpt-6-luna`) | 94% | 96% | 93% | 97% | 73% | 82% | 11 |
| Local defaults + guidance v2 | 93% | **98%** | 92% | **98%** | **80%** | **85%** | ~85–135 |

- The blind Sonnet judge prefers the local answers 46 to 38 where the two disagree. The local
  pipeline is better on dates and tags, level on correspondents and document types, and still
  slightly behind on storage paths.
- Results are reproducible: repeated runs give identical predictions, provided oMLX is restarted
  when it starts retaining memory.

**Recommended configuration.** `agent: omlx` with the current defaults:
- Qwen3.5-9B 4-bit for vision, fact extraction, classification and the dedicated date question
  (which also sees the first page image);
- Clef-flash-4bit for document type and tags;
- 8 similar-document examples;
- email awareness;
- correspondent confirmation.

Add guidance that states your archive's facts:
- the name variants each person appears under;
- property identifiers such as strata plan and lot numbers;
- which statements count as tax documents;
- explicit exclusions for the common false positives (utility transfer and welcome emails,
  medical invoices showing a health-fund rebate);
- the rule that a bill addressed to one person goes to that person.

**Not worth it, or worse:**
- thinking mode;
- Clef choosing the storage path;
- 16 examples instead of 8;
- 5-sample voting (+1–1.5 points, inconsistent, ~15–20% slower; available as
  `omlx.classify_samples`);
- 10,000 OCR characters (no change);
- other model families (Gemma 4 E4B, Ministral 3 14B);
- other decision models (OpenJev, Clef-8bit);
- extraction models for dates (NuExtract3, Clairic as a chat model).

**Cost.** About 1.5–2 minutes per document on a 16 GB M1 Pro, compared with 11 s for Codex.
That suits incremental inbox processing; a full backfill of about 1,300 documents takes one to
two days.

## Possible next steps

- Adopt guidance v2's additions in the production `metadata_guidance` (private; not in this repo).
- Throughput: process the backlog stage by stage, like the staged eval runner, instead of
  document by document. That avoids per-document model swaps and allows larger batches.
- Storage path on documents that name no one remains the main weakness versus Codex.
