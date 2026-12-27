# Audio-to-Text, Speaker Diarization, and Behavioral Metrics

This directory contains the audio-processing component of the framework (**Phase 1**), which converts raw call recordings into speaker-attributed transcripts (`Whisper small` + `pyannote/speaker-diarization-3.1`), evaluates speech-recognition and diarization accuracy, and extracts deterministic conversational timing metrics.

The generated speaker-attributed transcripts serve as inputs to the downstream `intent_classification/` and `rag_and_coaching/` stages of the full pipeline.

## Files

| File / Directory | Description |
| --- | --- |
| `Phase1pipeline.py` | Reusable modular Python pipeline (`run_phase1`) for single-call preprocessing, transcription, diarization, alignment, and silence detection |
| `01_callhome_diarization_eval.ipynb` | Core pipeline demonstration (`real_call.wav`) and dual-setting CALLHOME diarization evaluation (**Table 5**) with 95% confidence intervals |
| `02_banking_wer_eval.ipynb` | 128-file banking corpus ASR evaluation (**Table 3**: WER, CER, clean vs. noisy, agent vs. customer, intent & handling tiers, and 10,000-resample cluster-bootstrap 95% CIs) |
| `03_behavioral_metrics_eval.ipynb` | Batch transcription and deterministic behavioral floor-metrics extraction across all 128 recordings (**Table 6**) plus transcript exports for downstream stages |
| `requirements.txt` | Python dependencies for Kaggle / Colab GPU execution |
| `output/evaluation_results.json` | Saved per-call WER and CER metrics for all 128 recordings (64 clean, 64 noisy) used to reproduce Table 3 and its 95% CIs locally |
| `output/system_transcripts_128.json` | Saved timestamped transcripts and deterministic behavioral metrics for all 128 recordings (Table 6) |
| `output/transcripts_only_128.json` | Clean speaker-attributed ASR transcripts (`call_id`, `condition`, `transcript`) exported for downstream intent classification |

## Prerequisites

1. **System dependency:** `ffmpeg` (`apt-get install -y ffmpeg` on Linux/Colab/Kaggle).
2. **HuggingFace gated-model access:** Request access to [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1) and [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0), then expose your token via an environment variable (never hardcode tokens in notebooks):

   ```bash
   export HF_TOKEN="your_huggingface_token"
   ```

   On Kaggle or Google Colab, set `os.environ["HF_TOKEN"] = ...` via the platform's Secrets manager before running the authentication cell.
3. **Evaluation corpus:** Download the banking evaluation corpus (`audio/clean/`, `audio/noise/`, `transcripts/`, `real_call.wav`) from the link in `Data/README.md`.

## Reproducing the Paper Results

### 1. CALLHOME Diarization Pilot (Table 5)

Run `01_callhome_diarization_eval.ipynb` on a T4 GPU (Kaggle or Google Colab). The notebook automatically streams the first five English recordings in dataset order (`indices 0–4`, no filtering, all two-speaker) from `diarizers-community/callhome` (`eng`, `data` split) and scores both raw `pyannote.audio 3.1` output and the post-alignment merged Whisper+`pyannote` transcript under:

- **Setting A (conventional):** `0.25 s` collar, overlapped speech scored (`skip_overlap=False`) — Raw pooled DER **15.38%** (bootstrap 95% CI `[11.43%, 20.05%]`; Conf. 4.24%, Miss 9.15%, FA 1.98%); Merged pooled DER **26.29%**.
- **Setting B (lenient):** `0.50 s` collar, overlapped speech excluded (`skip_overlap=True`) — Raw pooled DER **10.80%** (bootstrap 95% CI `[7.70%, 15.90%]`; Conf. 3.22%, Miss 5.74%, FA 1.84%); Merged pooled DER **15.76%**.

### 2. Banking Corpus ASR Evaluation (Table 3)

1. Open `02_banking_wer_eval.ipynb` on a GPU runtime and point `DATASET_DIR` to the downloaded banking dataset directory containing `clean/`, `noisy/`, and `transcripts/`.
2. Run all cells in order to recompute per-call WER/CER from raw audio, **or** run Cells 4–5 directly on `output/evaluation_results.json` (no GPU required) to reproduce the per-intent/tier breakdowns and 10,000-resample cluster-bootstrap 95% CIs over the 64 unique scripts:
   - **Full Corpus WER (128 files / 64 scripts):** **4.04%** (95% CI `[3.42%, 4.70%]`)
   - **Full Corpus CER (128 files / 64 scripts):** **3.06%** (95% CI `[2.55%, 3.59%]`)
   - **Clean Calls WER (64 files):** **3.75%** (95% CI `[3.16%, 4.37%]`)
   - **Noisy Calls WER (64 files):** **4.32%** (95% CI `[3.62%, 5.13%]`) — Paired noise delta `+0.57 pp` (`[+0.10, +1.13]`)
   - **Agent-Only WER:** **2.59%** (`[2.05%, 3.15%]`) | **Customer-Only WER:** **6.93%** (`[5.69%, 8.26%]`)

### 3. Deterministic Behavioral Metrics & Downstream Transcripts (Table 6)

1. Open `03_behavioral_metrics_eval.ipynb`, set `AUDIO_DIR` to the banking dataset directory, and run all cells to generate `system_transcripts_128.json`, `transcripts_only_128.json`, and `agent_customer_128.json`.
2. To verify the reported averages without re-running GPU inference, run the final summary cell directly on `output/system_transcripts_128.json`:
   - **Clean 64 calls (Table 6):** Agent talking ratio **48.07%**, Customer talking ratio **29.38%**, Agent interruptions **0.00**, Silence ratio **0.12%**, Long silences (`> 2.0 s`) **0.02**, Avg. turns/call **11.23** (0 failures).
   - **Full 128 calls (Clean + Noisy):** Agent talking ratio **48.58%**, Customer talking ratio **29.70%**, Agent interruptions **0.00**, Silence ratio **0.12%**, Long silences **0.02**, Avg. turns/call **11.18** (0 failures).

## Programmatic Usage

```python
import os
from Phase1pipeline import run_phase1

result = run_phase1(
    audio_path="path/to/call.wav",
    hf_token=os.environ["HF_TOKEN"],
    model_size="small",
)
```
