# The two question sets

| File | Questions | Papers with questions | Origin |
| --- | ---: | ---: | --- |
| `eval/golden.jsonl` | 45 answerable, 15 unanswerable | 6 | Original set. Evidence quotes were picked by `gpt-4o-mini` (`build_golden.py`) and spot-checked by hand. |
| `eval/golden_drafted.jsonl` | 135 answerable, 32 unanswerable | 31 | **Machine-drafted, not human-reviewed.** Evidence checked automatically. |

Results are always reported per file. They are never pooled, because the two sets differ in difficulty and in how they were labelled.

## How the drafted set was made

1. Up to five passages per paper were drawn at random (fixed seed) from the parsed text, skipping very short and mostly numeric ones. The retriever was not used to pick them, so the questions don't lean towards what it already finds.
2. A language model drafted questions from those passages, a reference answer, and one short supporting quote per fact. Types: 44 factual, 43 numeric, 26 paraphrased (worded to avoid the source's key terms), 13 multi-passage (two facts, usually from two papers), 9 comparison.
3. Papers repeat themselves: an abstract, a results section and a table can all state the same number. For each fact, the paper's other passages were searched with a keyword pattern, and those that also answer the question were added as `alternatives`. Finding any one of them counts as a hit.
4. 32 unanswerable questions were drafted. Unlike the original 15 (weather, stock prices), most are close to the corpus: real methods the papers don't explain, or false premises about a paper in it. Key terms were searched for in the corpus to check that it holds no answer.
5. The file was split 40/60 into dev and test, stratified by type with a fixed seed, before any retrieval run. Tuning uses dev. Test is for reporting.

## What is checked, and what is not

`python -m scirag.eval.check_drafted` fails unless every quote is verbatim in the parsed text of its paper (after the same whitespace, case and hyphenation normalization used in scoring) and fits in a single chunk, ids and questions are unique, and every item has a split and a provenance note.

On 2026-12-19, before any test run of a changed retriever, a language model reviewed every item against the paper texts, without access to retrieval results. It is a model review, not a human one. It led to changes in 37 questions: 40 added alternatives, 5 reworded questions, 5 longer quotes and 4 corrected answers. Nine suggestions were not adopted. All 32 unanswerable questions were judged to have no answer in the corpus. Every change is in `eval/drafted_review_log.jsonl`. Baselines measured before this review (`ablation_2026-12-19_base_dev` and `base_test`) use the earlier labels, so the before/after comparison uses new baseline runs.

Nobody has reviewed the questions by hand. Expect some awkward wording, and some facts whose other mentions were missed, which would make recall look lower than it is. Because each question was written from a passage, wording overlap with the source is higher than in real user queries, except for the paraphrased type.
