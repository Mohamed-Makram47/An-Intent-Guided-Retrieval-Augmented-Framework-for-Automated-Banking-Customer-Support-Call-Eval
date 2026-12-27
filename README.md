# An Intent-Guided Retrieval-Augmented Framework for Automated Banking Customer-Support Call Evaluation

This repository accompanies a research study on automated quality assessment of banking customer-support calls. The proposed framework combines audio transcription, speaker diarization, banking intent classification, intent-scoped policy retrieval, and LLM-assisted evaluation to identify policy violations, generate call-quality scores, and provide structured coaching feedback.

The study uses a controlled evaluation corpus of 64 scripted banking conversations, each with a clean and a noise-injected recording (128 audio recordings in total). The policy manuals were developed for research purposes and are not official policies of a financial institution.

## Repository Structure

```text
.
├── Data/                       # Audio recordings and reference transcripts
├── audio_to_text/              # Audio processing and speaker diarization
├── intent_classification/      # Model training and intent inference
├── rag_and_coaching/           # Policy retrieval, evaluation, and coaching
├── full_pipeline_evaluation/   # System–human agreement analysis
└── README.md
```

The main processing flow is:

```text
Audio → Speaker-attributed transcript → Ranked banking intents
      → Intent-scoped policy retrieval → Compliance and quality evaluation
      → Final score and coaching report
```

The individual components are evaluated separately using reference inputs where appropriate. In the full pipeline, the output of each processing stage is passed to the next. The final system scores are compared with human ratings in the agreement analysis.

## 1. Data

The audio recordings and reference transcripts are available on [Google Drive](https://drive.google.com/drive/folders/1i510qKYusTKAcB1tm9kpz7BO_C1jjVQD).

| File / Directory | Description |
| --- | --- |
| `audio/clean/` | 64 clean audio recordings |
| `audio/noise/` | 64 noise-injected versions of the same calls |
| `transcripts/` | 64 reference transcripts with scenario metadata |
| `real_call.wav` | Staged conversation used in the topic-segmentation pilot |

For instructions on using the dataset, refer to the corresponding component sections below.

## 2. Audio-to-Text

The `audio_to_text/` directory contains the audio-processing, speaker-diarization, and deterministic behavioral-metrics component (`Whisper small` + `pyannote/speaker-diarization-3.1`). It converts raw call recordings into speaker-attributed transcripts, evaluates ASR and diarization accuracy, and extracts conversational timing metrics. The generated transcripts serve as inputs to the intent-classification stage of the full pipeline.

### Files

| File / Directory | Description |
| --- | --- |
| `Phase1pipeline.py` | Reusable Python module (`run_phase1`) for single-call preprocessing, transcription, diarization, and silence detection |
| `01_callhome_diarization_eval.ipynb` | Staged-call demonstration (`real_call.wav`) and dual-setting CALLHOME diarization evaluation (Setting A: 0.25 s collar, overlap scored; Setting B: 0.50 s collar, overlap excluded) with 95% confidence intervals |
| `02_banking_wer_eval.ipynb` | 128-recording ASR evaluation (WER, CER, clean vs. noisy, agent vs. customer, intent and handling tiers, and 10,000-resample cluster-bootstrap 95% CIs) |
| `03_behavioral_metrics_eval.ipynb` | Batch speaker-attributed transcription and deterministic behavioral floor metrics (talking ratios, interruptions, silences, turn counts) across all 128 recordings |
| `requirements.txt` | Python package dependencies for GPU execution |
| `output/` | Saved ASR evaluation metrics (`evaluation_results.json`), timestamped transcripts with behavioral metrics (`system_transcripts_128.json`), and clean speaker-attributed transcripts (`transcripts_only_128.json`) |

### Run on Kaggle or Google Colab

1. Import the target notebook (`01_callhome_diarization_eval.ipynb`, `02_banking_wer_eval.ipynb`, or `03_behavioral_metrics_eval.ipynb`) into a GPU-enabled Kaggle or Google Colab runtime (T4 GPU) with Internet access enabled.

2. Accept the model terms for `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0` on HuggingFace, and expose your access token via the `HF_TOKEN` environment variable (or platform Secrets manager).

3. For `02_banking_wer_eval.ipynb` and `03_behavioral_metrics_eval.ipynb`, attach the banking dataset (`clean/`, `noisy/`, and `transcripts/` from `Data/README.md`) and update `DATASET_DIR` / `AUDIO_DIR` to the mounted path. (`01_callhome_diarization_eval.ipynb` streams the first five CALLHOME English recordings directly from HuggingFace.)

4. Run the cells in order. To compute the ASR cluster-bootstrap CIs or behavioral metric summaries locally without a GPU, run the summary cells directly on `audio_to_text/output/evaluation_results.json` and `audio_to_text/output/system_transcripts_128.json`.

For full component details and programmatic usage, see `audio_to_text/README.md`.

## 3. Intent Classification

The `intent_classification/` directory contains the training and evaluation notebook for the four intent-classification stages:

1. Flat BERT.
2. Hierarchical BERT.
3. Confidence-based SBERT routing.
4. Weighted semantic fusion.

The notebook also implements whole-call intent inference using the final intent-ranking procedure.

### Files

| File / Directory | Description |
| --- | --- |
| `intent_classification.ipynb` | Model training, evaluation, confidence intervals, and call-level inference |
| `train.csv` | 10,957 development examples, split into training and validation sets within the notebook |
| `test.csv` | 3,115 utterance-level test examples |
| `banking77_calls_expected_intents.json` | 64 reference call transcripts with expected intent labels |
| `transcripts_only_128.json` | 128 speaker-attributed ASR transcripts, covering both acoustic conditions |
| `output/` | Experimental results and visualizations |

### Run on Kaggle

1. Create a Kaggle notebook and import `intent_classification.ipynb`.

2. Create or attach Kaggle datasets containing the following files:

   ```text
   train.csv
   test.csv
   banking77_calls_expected_intents.json
   transcripts_only_128.json
   ```

   Keep the filenames unchanged.

3. Enable GPU acceleration and Internet access in the notebook settings.

4. In the Kaggle working copy, set `DATA_DIR` to the directory containing the training data, test data, and reference transcripts, and `ASR_DATA_DIR` to the directory containing `transcripts_only_128.json`. Use the actual mounted dataset paths shown under `/kaggle/input/`.

5. Run the notebook cells in order. The installation cell prepares the required dependencies.

### Evaluation and Outputs

The notebook covers three evaluation settings:

- **Utterance-level classification:** Training and evaluation of the four classification stages on the Banking77 data, including confidence intervals and paired performance comparisons.
- **Reference call-level classification:** Evaluation of whole-call intent predictions on the 64 reference transcripts.
- **ASR-based call-level classification:** Evaluation of whole-call intent predictions on the 128 ASR-generated transcripts (64 clean and 64 noisy). The ranked intent candidates and speaker-attributed transcripts are exported for the RAG and coaching stage of the full pipeline.

The repository includes the following output directories:

| Directory | Description |
| --- | --- |
| `output/asr_128_evaluation/` | Evaluation results for the 128 ASR-generated transcripts and predictions for the next pipeline stage |
| `output/final_whole_call_top3/` | Call-level intent predictions and evaluation results for the 64 reference transcripts |
| `output/plots/` | Plots and visualizations of the intent-classification results |

## 4. RAG and Coaching

The `rag_and_coaching/` directory contains the intent-scoped policy retrieval, compliance assessment, scoring, topic segmentation, and coaching components.

In the full pipeline, the retrieval component receives the speaker-attributed transcripts and the three highest-ranked intent candidates from the preceding stage. Relevant policy rules are retrieved to support LLM-assisted compliance evaluation, call-quality scoring, and structured coaching feedback.

### Run the Main Pipeline

`main.py` runs four steps for each call:

1. **Search:** the whole call is used as one query against the policy index of its predicted intent.
2. **Judge:** the LLM checks the call against the baseline rules and the retrieved rules.
3. **Score:** 0.5 × compliance + 0.3 × resolution + 0.2 × communication.
4. **Coaching:** the LLM writes strengths, improvements, and better phrasing.

#### Setup

1. Download the project data from [Google Drive](https://drive.google.com/drive/folders/1i510qKYusTKAcB1tm9kpz7BO_C1jjVQD) into `Data/`. The pipeline reads `Data/manuals/`, `Data/indexes/`, `Data/maps/`, and `Data/speech_to_text_calls_128/`.

2. Install the required packages (tested with Python 3.11):

   ```bash
   python -m pip install sentence-transformers faiss-cpu numpy httpx python-dotenv
   ```

3. Create a `.env` file in the repository root with your [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/) credentials. The judge and the coach use Llama 4 Scout.

   ```text
   CLOUDFLARE_ACCOUNT_ID=your_account_id
   CLOUDFLARE_API_TOKEN=your_api_token
   ```

4. Download the embedding model once. `main.py` runs the Hugging Face libraries offline by default.

   ```bash
   python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
   ```

#### Run

Run the commands from the `rag_and_coaching/` directory:

```bash
cd rag_and_coaching
python main.py --dry-run --limit 1   # search only: shows the prompt, no API calls
python main.py --top3 --limit 1      # evaluate one call
python main.py --top3                # evaluate all calls
```

Each evaluated call takes three API requests.

| Option | Description |
| --- | --- |
| `--top3` | Search the manuals of the three predicted intents instead of only the first |
| `--input FILE` | Use another calls file |
| `--limit N` | Evaluate only the first N calls |
| `--parallel N` | Number of calls evaluated at the same time (default: 5) |
| `--dry-run` | Search only; nothing is sent to the API or saved |
| `--fresh` | Evaluate again, even if a result is already saved |

If a run stops, run the same command again; finished calls are not evaluated twice.

#### Input

The default input is `Data/speech_to_text_calls_128/transcribed_calls_128_with_predicted_intents.json`. A custom calls file is a JSON list in this format:

```json
[
  {
    "record_id": "call_001",
    "predicted_intents": ["card_arrival", "card_delivery_estimate", "order_physical_card"],
    "transcript": [
      {"speaker": "Agent", "text": "Thank you for calling. How can I help?"},
      {"speaker": "Customer", "text": "My new card has not arrived yet."}
    ]
  }
]
```

#### Output

Results are saved in `Data/results/pipeline/<input file name>/top3_intents/` (or `first_intent/` without `--top3`):

| File | Contents |
| --- | --- |
| `results.json` | Retrieved rules, violations, scores, and coaching for each call |
| `scores.csv` | Scores for each call |
| `judge_reasons.xlsx` | The judge's reasons |

## 5. Full-Pipeline Evaluation

The `full_pipeline_evaluation/` directory contains the saved system-generated scores and human ratings used to assess agreement between the automated framework and two human evaluators across the 128 recordings.

This directory is dedicated to the statistical agreement analysis. The stages of the full pipeline itself are implemented in their respective component directories.

### Files

| File | Description |
| --- | --- |
| `calls detailed score.csv` | Detailed system-generated scores for the 128 recordings |
| `system and annotators.csv` | Paired overall system and human ratings on the five-point scale |
| `agreement_analysis.ipynb` | Pairwise agreement analysis and confidence intervals |

### Run Locally

1. Install the required Python packages:

   ```bash
   python -m pip install jupyter numpy pandas matplotlib
   ```

2. From the repository root, navigate to the evaluation directory:

   ```bash
   cd full_pipeline_evaluation
   ```

3. Open the evaluation notebook:

   ```bash
   jupyter notebook agreement_analysis.ipynb
   ```

4. Run all notebook cells. No GPU or LLM API key is required.

### Evaluation Metrics

The notebook reads `system and annotators.csv` and computes four metrics for each of the three pairwise comparisons (System vs. Human 1, System vs. Human 2, and Human 1 vs. Human 2):

- Mean Absolute Error (MAE).
- Unweighted Cohen's kappa.
- Linear-weighted Cohen's kappa.
- Pearson correlation.

It also computes 95% confidence intervals using 5,000 cluster-bootstrap samples over the 64 unique conversations, preserving the paired clean and noisy observations.

## Reproducing the Results

The component-level experiments can be run independently using their corresponding inputs.

To execute the complete pipeline, follow the processing stages in order: audio-to-text, intent classification, and RAG and coaching.

To reproduce the system–human agreement results, run the evaluation notebook using the supplied score file without repeating the preceding stages.