# Dataset

The project's dataset: scripted banking customer-support calls, their audio recordings, and one longer staged call. Inputs and outputs of the models are not here; each one is in the folder of the stage that uses it.

The audio and the reference transcripts are on [Google Drive](https://drive.google.com/drive/folders/1i510qKYusTKAcB1tm9kpz7BO_C1jjVQD).

| Data | Where | Description |
| --- | --- | --- |
| `audio/clean/` | Drive | 64 clean recordings |
| `audio/noisy/` | Drive | The same 64 calls with background noise added |
| `audio/real_call.wav` | Drive | One longer staged call that covers several topics |
| `audio/generate_call_audio.ipynb` | Drive | Notebook that generated the recordings |
| `transcripts/` | Drive | The 64 scripts the recordings were made from, one JSON file per call |
| `real_call/` | This folder | Transcript of `real_call.wav`, as JSON and as text |

## Do I need to download anything?

- **To run the RAG and coaching pipeline:** no. Its input is already in `rag_and_coaching/input/`.
- **To run the RAG evaluation scripts:** download `transcripts/` and place it here, as `Data/transcripts/`.
- **To transcribe the calls again:** download `audio/` as well. See `audio_to_text/README.md`.
