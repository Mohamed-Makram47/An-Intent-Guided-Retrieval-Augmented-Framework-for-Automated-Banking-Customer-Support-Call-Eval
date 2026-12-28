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
| `manuals/` | The policy rules as text, one file for each of the 77 intents. `baseline/` holds the general rules that apply to every call. |
| `indexes/` | One FAISS search index per intent, built from the manuals. `global/` holds a single index of all rules, used only for comparison. |
| `maps/` | The rule code and text behind each index entry, one JSON file per intent |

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
| `retrieval_calls_64.json` | Table 9: comparison of the policy-search methods |
| `judge_calls_64_true.json` | The judge's full results on the 64 reference transcripts, using the true intent |
| `judge_calls_64_true_violation_table.csv` | Table 10, calculated from the judge's results |
| `judge_128_transcribed_calls_top3_intents.json` | The judge's full results on the 128 speech-to-text calls, using the three predicted intents. The scores in `full_pipeline_evaluation/` come from these results. |
| `pipeline/` | Created by `main.py` when you run it |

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

## Reproduce the Tables

Run from `rag_and_coaching/`. No API calls are made.

```bash
python scripts/evaluation/evaluate_retrieval.py   # policy search
python scripts/evaluation/violation_table.py      # violation detection
```

The first script needs `transcripts/` from Figshare in `Data/transcripts/` (see `Data/README.md`).

## Topic-Segmentation Pilot

`pipeline/split_call_by_topic.py` splits a call where the customer changes the topic. It was used only in the pilot, and `main.py` does not use it.
