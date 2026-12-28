# RAG and Coaching

This stage evaluates each call against the bank's policy rules. For every call it:

1. **Searches** the policy manuals of the predicted intents for the rules that apply to the call.
2. **Judges** the call: an LLM (Llama 4 Scout) checks which rules the agent broke.
3. **Scores** the call: 0.5 compliance + 0.3 resolution + 0.2 communication.
4. **Coaches** the agent: strengths, improvements, and better wording.

Everything the pipeline needs is in this folder.

## Folders

| Folder / File | Description |
| --- | --- |
| `main.py` | Runs the pipeline |
| `config.py` | Paths, model names, and search settings |
| `requirements.txt` | Python packages, with the tested versions |
| `input/` | The calls to evaluate |
| `knowledge_base/` | The policy rules and their search indexes |
| `ground_truth/` | The correct answers, used only to check the results |
| `output/` | Saved results |
| `pipeline/` | Code of the search, judge, scoring, and coaching steps |
| `scripts/` | Scripts that build the indexes and evaluate the results |

### `input/`

`transcribed_calls_128_with_predicted_intents.json` holds the 128 calls (64 clean and 64 noisy). Each call has its speech-to-text transcript and its three most likely intents.

It is a copy of the intent-classification output, `intent_classification/output/asr_128_evaluation/asr_predictions_for_rag.json`.

### `knowledge_base/`

| Folder | Description |
| --- | --- |
| `manuals/` | The policy rules as text, one file for each of the 77 intents. `baseline/` holds the general rules that apply to every call. `neutral.txt` is empty. |
| `indexes/` | One FAISS search index per intent, built from the manuals. `global/` holds a single index of all rules, used only for comparison. |
| `maps/` | The rule code and text behind each index entry, one JSON file per intent |

The manuals were written for this research. They are not official policies of a financial institution.

After changing a manual, rebuild the indexes and maps:

```bash
python scripts/build_search/build_indexes.py
python scripts/build_search/build_single_index.py
```

### `ground_truth/`

One JSON file for each of the 64 scripted calls: its true intent, the rules that apply (`needed_rules`), the rules the agent breaks (`broken_rules`), and a description of each mistake.

### `output/`

| File | Description |
| --- | --- |
| `judge_calls_64_true*` | Judge results on the 64 reference transcripts, using the true intent |
| `judge_128_transcribed_calls_first_intent*` | Judge results on the 128 speech-to-text calls, using the first predicted intent |
| `judge_128_transcribed_calls_top3_intents*` | The same calls, using the three predicted intents |
| `scores_128_calls_top3_intents*` | Scores and the judge's reasons for the 128 calls, as tables |
| `retrieval_calls_64.json` | Comparison of the policy-search methods |
| `pipeline/` | Created by `main.py` when you run it |

In the judge results, `.json` is the full result, `_violation_table.csv` compares it with the ground truth, `_scores_per_call.csv` has one row per call, and `_first1.json` is a single-call test run.

## Run

Use Python 3.11.

1. Create a `.env` file in the repository root with `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` ([Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/)).
2. From the repository root, install and run:

```bash
python -m pip install -r rag_and_coaching/requirements.txt
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
cd rag_and_coaching
python main.py --top3 --dry-run   # policy search only, no API calls
python main.py --top3 --limit 1   # try one call
python main.py --top3             # all 128 calls
```

Results are saved in `output/pipeline/`. To evaluate your own calls, use `--input`; the file format is described at the top of `main.py`.

## Evaluate

These scripts make no API calls. First download `transcripts/` from Figshare into `Data/transcripts/` (see `Data/README.md`).

```bash
# Compare the policy-search methods
python scripts/evaluation/evaluate_retrieval.py

# Compare the violations found with the ground truth (after running all 128 calls)
python scripts/evaluation/violation_table.py --results output/pipeline/transcribed_calls_128_with_predicted_intents/top3_intents/results.json
```

`scripts/evaluation/evaluate_real_call.py` splits the longer staged call into topics and predicts the intent of each part. It needs two things that are not included in the repository: the call transcript, `Data/real_call/real_call_analysis.json`, and the trained intent classifier in `rag_and_coaching/model/`.
