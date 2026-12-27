# Audio-to-Text, Speaker Diarization, and Behavioral Metrics

This directory contains the audio-processing component of the framework, which converts raw call recordings into speaker-attributed transcripts (`Whisper small` + `pyannote/speaker-diarization-3.1`), evaluates speech-recognition and diarization accuracy, and extracts deterministic conversational timing metrics.

The generated speaker-attributed transcripts serve as inputs to the downstream `intent_classification/` and `rag_and_coaching/` stages of the full pipeline.

## Files

| File / Directory | Description |
| --- | --- |
| `Phase1pipeline.py` | Reusable modular Python pipeline (`run_phase1`) for single-call preprocessing, transcription, diarization, alignment, and silence detection |
| `01_callhome_diarization_eval.ipynb` | Single-call pipeline demonstration (`real_call.wav`) and dual-setting CALLHOME diarization evaluation with 95% confidence intervals |
| `02_banking_wer_eval.ipynb` | Banking corpus ASR evaluation across 128 recordings (WER, CER, acoustic conditions, speaker roles, intent/handling breakdowns, and cluster-bootstrap 95% CIs) |
| `03_behavioral_metrics_eval.ipynb` | Batch transcription, deterministic behavioral timing metrics extraction across 128 recordings, and transcript exports for downstream stages |
| `requirements.txt` | Python dependencies for Kaggle / Colab GPU execution |
| `output/evaluation_results.json` | Saved per-call WER and CER metrics for all 128 recordings (64 clean, 64 noisy) |
| `output/system_transcripts_128.json` | Saved timestamped speaker-attributed transcripts and behavioral metrics for all 128 recordings |
| `output/transcripts_only_128.json` | Clean speaker-attributed ASR transcripts (`call_id`, `condition`, `transcript`) exported for downstream intent classification |

## Prerequisites

1. **System dependency:** `ffmpeg` (`apt-get install -y ffmpeg` on Linux/Colab/Kaggle).
2. **HuggingFace gated-model access:** Request access to [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1) and [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0), then expose your token via an environment variable (never hardcode tokens in notebooks):

   ```bash
   export HF_TOKEN="your_huggingface_token"
   ```

   On Kaggle or Google Colab, set `os.environ["HF_TOKEN"] = ...` using the platform's Secrets manager before running the authentication cell.
3. **Dataset:** Download the banking evaluation corpus (`audio/clean/`, `audio/noise/`, `transcripts/`, `real_call.wav`) from the link in `Data/README.md`.

## How to Use

### 1. Single-Call Pipeline & CALLHOME Diarization Evaluation

1. Open `01_callhome_diarization_eval.ipynb` on a GPU runtime (e.g., Kaggle or Google Colab T4) with Internet access enabled.
2. Run the installation and patching cells, restart the kernel if prompted, and authenticate with `HF_TOKEN`.
3. To test on a single recording, point `REAL_CALL_PATH` to `real_call.wav` (or any `.wav`/`.mp3` file) and run Sections 4–5 to produce `call_analysis.json` and `call_transcript.txt`.
4. To run the CALLHOME diarization evaluation, run Section 6 (streams the first five English recordings, indices `0–4`, from `diarizers-community/callhome` and evaluates both `0.25 s` overlap-scored and `0.50 s` overlap-excluded settings, saving `callhome_der_both_settings.json`). Run Section 6.1 to compute call-level 95% confidence intervals.

### 2. ASR Evaluation (WER & CER)

1. Open `02_banking_wer_eval.ipynb` on a GPU runtime, set `DATASET_DIR` to your local/mounted banking dataset directory (`clean/`, `noisy/`, and `transcripts/`), and run all cells in order to compute per-call WER/CER and export `evaluation_results.json`.
2. To run only the intent/handling breakdowns and 10,000-resample cluster-bootstrap 95% CIs locally without a GPU, run the last two cells directly using `output/evaluation_results.json`.

### 3. Batch Transcription & Behavioral Metrics

1. Open `03_behavioral_metrics_eval.ipynb` on a GPU runtime, set `AUDIO_DIR` to the directory containing `clean/` and `noisy/` recordings, and run the batch cells to generate `output/system_transcripts_128.json`.
2. Run the export and summary cells at the end of the notebook (CPU-only) to generate `output/transcripts_only_128.json` and `output/agent_customer_128.json` and inspect condition-level behavioral metric summaries (talking ratios, interruptions, silences, and turn counts).

## Programmatic Usage

To call the single-file pipeline directly from Python:

```python
import os
from Phase1pipeline import run_phase1

result = run_phase1(
    audio_path="path/to/call.wav",
    hf_token=os.environ["HF_TOKEN"],
    model_size="small",
)
```
