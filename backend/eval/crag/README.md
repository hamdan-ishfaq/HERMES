# Plain versus corrective RAG: data and method

## Where the questions come from

| Source | Used for | Licence |
|---|---|---|
| [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/), dev set (Rajpurkar, Jia and Liang, 2018) | direct, reworded and unanswerable questions | CC BY-SA 4.0 |
| [HotpotQA](https://hotpotqa.github.io/), distractor validation set (Yang et al., 2018) | multi-part questions | CC BY-SA 4.0 |

`corpus.jsonl` and `questions.jsonl` are subsets of those data sets, made by
`build_dataset.py` with a fixed seed, and are shared under the same licence.
Both sets are built from Wikipedia text.

## Categories

- **direct**: answerable, in the third of questions that share the most words with their passage.
- **reworded**: answerable, in the third that shares the fewest words.
- **multipart**: HotpotQA, needs two passages.
- **unanswerable_near**: SQuAD 2.0 "impossible" questions. The passage on the topic is indexed but does not state the answer.
- **unanswerable_far**: SQuAD questions about articles that were never indexed.

## Splits

450 questions over 1,576 passages: 150 for tuning and 300 held out. The two
splits use different SQuAD articles and different HotpotQA questions, and share
one index. Thresholds and the choice of grader were made on the tuning split.

## Arms

All arms use the same hybrid search, RRF, reranker, top 3 passages and prompts.
Multi-query expansion and graph search are off.

- **nofilter**: textbook RAG, every top passage reaches the LLM. Added after the first held-out run, to show what the filter alone does; nothing was tuned on it.
- **plain**: `HERMES_CORRECTIVE=0`. Search, rerank, the existing passage score filter, generate.
- **score**: grade with the cross-encoder score, one retry, refuse. The app ships with this grader and no retry, because the retry changed no decision.
- **llm**: as `score`, but a small LLM grades the unclear scores.

## Measures

- *All gold passages found*: the passages that reach the grader include every passage marked as evidence.
- *Correct answer*: a reference answer appears in the reply (yes/no questions: the reply starts with it). This is a string check, not a human or LLM judge. It can mark a right answer in other words as wrong, and a wrong sentence that mentions the right words as right.
- *Refused*: the retrieval gate refused, or the reply says the context does not have the answer (the pattern is `REFUSAL` in `report.py`).

## Run it

```bash
cd backend
export QDRANT_PATH=~/.cache/hermes-crag-qdrant
ollama pull nomic-embed-text && ollama pull llama3.2:3b
python eval/crag/run_eval.py index
python eval/crag/run_eval.py retrieve --split tune --arm probe
python eval/crag/report.py calibrate
for arm in nofilter plain score llm; do
  python eval/crag/run_eval.py retrieve --split heldout --arm $arm
  python eval/crag/run_eval.py generate --arm $arm
done
python eval/crag/report.py
```

Delete `results/` first for a fresh run; finished questions are skipped.

## Notes on this run

- The settings were frozen in a commit before the held-out questions were run.
- A second retry was tried on 33 tuning questions (`tune_llm_retry2.jsonl`, stopped early). The second rewrite usually repeated the first and changed no decision.
- The Ollama server was killed once for lack of memory during the `nofilter` answers, which were run last. The run resumed and finished; timings for that arm are the least reliable.
- Embedded Qdrant (local mode) was used in place of the server.

## BM25 with IDF

`results.md` was made with a sparse index that had no IDF modifier and with
questions embedded like documents. `results_idf.md` repeats the retrieval
measures with both corrected (`results/*_idf.jsonl`). The two changes were not
measured separately. Answers were not generated again.

The old index cannot be built with the current code, so keep the one you have,
or build it from the commit before the change, and make a second one:

```bash
export QDRANT_PATH=~/.cache/hermes-crag-qdrant-idf
python eval/crag/run_eval.py index
python eval/crag/run_eval.py retrieve --split tune --arm probe --out tune_probe_idf
python eval/crag/report.py calibrate idf
for arm in plain score; do
  python eval/crag/run_eval.py retrieve --split tune --arm $arm --out tune_${arm}_idf
done
for arm in nofilter plain score; do
  python eval/crag/run_eval.py retrieve --split heldout --arm $arm --out heldout_${arm}_idf
done
python eval/crag/report.py idf
python eval/crag/sparse_check.py --old COPY_OF_OLD_INDEX --new "$QDRANT_PATH" > eval/crag/results/sparse_check.txt
```

- The thresholds chosen from the tuning split with IDF are the same as before
  (-2.0, -3.5, 7.0), so nothing was tuned again.
- The plain held-out arm of the old code was run again on a copy of the old
  index: all 300 decisions matched the stored results.
- Timings of the two runs are not comparable: the laptop was loaded differently.
- The LLM grader arm was not repeated.

