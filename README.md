
# An Intent-Guided Retrieval-Augmented Framework for Automated Banking Customer-Support Call Evaluation

This repository accompanies a research study on automated quality assessment of banking customer-support calls. The framework combines audio transcription, speaker diarization, banking intent classification, intent-scoped policy retrieval, and LLM-assisted evaluation. It generates policy-compliance findings, an overall call-quality score, and structured coaching feedback.

The study uses a controlled evaluation corpus of 64 scripted banking conversations, each with a clean and a noise-injected audio recording (128 audio recordings in total). The policy manuals were developed for research purposes and are not official policies of a financial institution. The framework is intended as a quality-assurance decision-support prototype.

## Repository Structure

```text
.
├── Data/                          # Audio recordings and reference transcripts
├── audio_to_text/                 # Audio processing and speaker diarization
├── intent_classification/         # Model training and intent inference
├── rag_and_coaching/                           # Policy retrieval, evaluation, and coaching
├── full_pipeline_evaluation/      # System–human agreement analysis
└── README.md
```

The main processing flow is:

```text
Audio → Speaker-attributed transcript → Ranked banking intents
      → Intent-scoped policy retrieval → Compliance and quality evaluation
      → Final score and coaching report
```

Timing-based conversational metrics are reported separately. The controlled component-level experiments use reference inputs where appropriate, while the integrated evaluation uses transcripts produced by the audio-processing component and model-predicted intent candidates.

## 1. Data

The large audio files and reference transcript archive are hosted on [Google Drive](https://drive.google.com/drive/folders/1i510qKYusTKAcB1tm9kpz7BO_C1jjVQD). See [Data/README.md](Data/README.md) for the download link.

| File | Description |
| --- | --- |
| `audio/clean` | 64 clean audio recordings |
| `audio/noise` | 64 noise-injected versions of the same calls |
| `transcripts` | 64 reference transcripts with scenario metadata |
| `real_call.wav` | Staged conversation recorded for the topic-segmentation pilot, if available for release |

For instructions on using the dataset, refer to the corresponding component sections below.

## 2. Audio-to-Text

The `audio_to_text/` directory contains the component that converts call recordings into speaker-attributed transcripts and extracts conversational timing metrics.

<!-- Audio-to-text setup and execution instructions: to be supplied by the component maintainer. -->

## 3. Intent Classification

The `intent_classification/` directory contains the training and evaluation notebook for the four intent-classification stages:

1. Flat BERT.
2. Hierarchical BERT.
3. Confidence-based SBERT routing.
4. Weighted semantic fusion.

It also includes whole-call inference using the final intent-ranking procedure.

### Files

| File | Description |
| --- | --- |
| `intent_classification.ipynb` | Training, evaluation, confidence intervals, and call-level inference |
| `train.csv` | 10,957 development examples, split into training and validation within the notebook |
| `test.csv` | 3,115 utterance-level test examples |
| `banking77_calls_expected_intents.json` | 64 reference call transcripts with expected intent labels |
| `transcripts_only_128.json` | 128 ASR-generated transcripts, paired by call ID and acoustic condition |

### Run on Kaggle

1. Create a Kaggle notebook and import `intent_classification.ipynb`.

2. Create or attach a Kaggle dataset containing the following files:

   ```text
   train.csv
   test.csv
   banking77_calls_expected_intents.json
   ```

   Keep their filenames unchanged.

3. Enable GPU acceleration and Internet access in the notebook settings. The original run used a Tesla T4 GPU.

4. In your Kaggle working copy, set `DATA_DIR` in the configuration cell to the directory containing the attached dataset. Use the actual mounted path shown by Kaggle under `/kaggle/input/`.

5. Run the notebook cells in order. The installation cell prepares the notebook dependencies.

### Evaluation and Outputs

The notebook trains the classification models, evaluates the four stages on the utterance-level test set, and calculates confidence intervals and paired improvements.

It then evaluates Top-1 and Top-3 call-level accuracy on the 64 reference transcripts. Reference intent labels are used only for scoring the reference-call predictions, not as classifier inputs.

Outputs are saved under:

```text
/kaggle/working/bert_sbert_ensemble/
```

These outputs include test metrics, confidence intervals, predictions, and plots.

The `final_whole_call_top3/` subdirectory contains the ranked predictions and evaluation results for the 64 reference calls.

The separate `transcripts_only_128.json` file provides the ASR-generated transcripts used in the integrated evaluation; it is not an input to the current reference-call evaluation notebook.

> **Note:** Exact numerical reruns may depend on the runtime, model dependencies, and hardware.

## 4. RAG and Coaching

The `rag/` directory contains intent-scoped policy retrieval, compliance assessment, scoring, topic segmentation, and coaching components.

The integrated pipeline restricts policy retrieval to the three highest-ranked intent candidates, retrieves relevant policy rules, and evaluates the call against the retrieved context.

<!-- RAG setup and execution instructions: to be supplied by the component maintainer. -->

## 5. Full-Pipeline Evaluation

The `full_pipeline_evaluation/` directory contains the saved call-quality scores and the statistical comparison between the automated system and two independent human evaluators.

It reproduces the agreement analysis from the paper using the provided scores; it does not rerun audio processing, intent classification, or LLM evaluation.

### Files

| File | Description |
| --- | --- |
| `scores_128_calls_top3_intents_with_test_id.csv` | Detailed system scores for the 128 audio instances |
| `system and annotators.csv` | Paired overall system and human ratings on the five-point scale |
| `agreement_analysis.ipynb` | Pairwise agreement statistics and confidence intervals |

### Run Locally

From the repository root, install the required Python packages:

```bash
python -m pip install jupyter numpy pandas matplotlib
```

Navigate to the evaluation directory:

```bash
cd full_pipeline_evaluation
```

Open the evaluation notebook:

```bash
jupyter notebook agreement_analysis.ipynb
```

Run all notebook cells. No GPU or LLM API key is required.

### Evaluation Metrics

The notebook reads `system and annotators.csv` and computes the following metrics for each of the three pairwise comparisons:

- Mean Absolute Error (MAE).
- Unweighted Cohen's kappa.
- Linear-weighted Cohen's kappa.
- Pearson correlation.

It also computes 95% confidence intervals using 5,000 cluster-bootstrap samples over the 64 unique call IDs, preserving the paired clean and noisy observations.

The notebook displays the agreement results and plots.

## Reproducing the Results

The intent-classification and agreement-analysis notebooks can be run independently using the supplied inputs.

For the complete workflow, use the audio-processing outputs and the ranked intent candidates as inputs to the downstream policy-evaluation component.

Use the saved score files to reproduce the statistical agreement results without repeating LLM inference.

## Scope and Limitations

The evaluation includes 64 unique scripted conversations and their 128 paired acoustic realizations.

Results should be interpreted within the scope of the controlled research study, rather than as validation on operational banking calls.
