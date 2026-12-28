# Dataset

The project's dataset: scripted banking customer-support calls, their audio recordings, and one longer staged call. Inputs and outputs of the models are not here; each one is in the folder of the stage that uses it.

The audio and the reference transcripts are on [Figshare](https://figshare.com/s/60ecf5108250a7f7ead4).

| Data | Where | Description |
| --- | --- | --- |
| `audio/clean/` | Figshare | 64 clean recordings |
| `audio/noisy/` | Figshare | The same 64 calls with background noise added |
| `audio/real_call.wav` | Figshare | One longer staged call that covers several topics |
| `audio/generate_call_audio.ipynb` | Figshare | Notebook that generated the recordings |
| `transcripts/` | Figshare | The 64 scripts the recordings were made from, one JSON file per call |
| `real_call/` | This folder | Transcript of `real_call.wav`, as JSON and as text. Used in the topic-segmentation pilot |

## Do I need to download anything?

- **To run the RAG and coaching pipeline:** no. Its input is already in `rag_and_coaching/input/`.
- **To run the RAG evaluation scripts:** download `transcripts/` and place it here, as `Data/transcripts/`.
- **To transcribe the calls again:** download `audio/` as well. See `audio_to_text/README.md`.
