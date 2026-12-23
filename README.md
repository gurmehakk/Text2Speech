# Indic Speech Bench: TTS → STT round-trip evaluation for Hindi, English and Hinglish

A small, config-driven harness for checking how well open **Indic text-to-speech** and **speech-to-text** models work together. It generates speech from text, transcribes it back, and scores the transcript with **word error rate (WER)**.

```
text ──▶ TTS (AI4Bharat Indic Parler-TTS) ──▶ .wav ──▶ STT (Faster-Whisper / Hinglish Whisper) ──▶ text'
                                                                     │
                                               WER(text, text') ◀────┘
```

## Why
Voice products for Indian users (support bots, explainers, IVR) have to handle Hindi, English and **code-mixed Hinglish**. Leaderboards rarely cover Hinglish, so this repo makes it easy to plug models in and compare them on your own sentences.

## Features
- **Model factory + YAML config**: swap TTS/STT models without code changes (`config/models.yaml`)
- **Per-language routing**: Hinglish goes to a Hinglish-tuned Whisper, Hindi and English to Faster-Whisper large-v2 (int8)
- **Text normalisation** before scoring, so punctuation and case don't count as errors
- **Batch benchmarking** that saves latency per sample (`scripts/batch_test_indic.py`)
- **Checkpointed evaluation**: long runs resume from `wer_report_checkpoint.csv`

## Models
| Role | Model |
|---|---|
| TTS | `ai4bharat/indic-parler-tts` |
| STT (Hindi / English) | `Systran/faster-whisper-large-v2` (int8) |
| STT (Hinglish) | `oriserve/whisper-hindi2hinglish-apex` (int8) |

## Quick start
```bash
pip install -r requirements.txt
bash install_indic_models.sh            # optional: pre-download models
python scripts/generate.py               # TTS for the test sentences
python scripts/evaluate.py               # round-trip WER report -> outputs/final_wer_report.csv
python scripts/batch_test_indic.py       # TTS latency benchmark
```
Sentences live in `tests/indic_test_samples.txt` (`language: sentence`). On Apple Silicon set `device: mps`; use `cuda` or `cpu` elsewhere.

## Status and next steps
The first round-trip run gives very high WER (~1.0). The transcriber is mostly producing empty or hallucinated text, which points to a pipeline issue rather than model quality. Next steps:
- [ ] Resample TTS output (44.1 kHz) to **16 kHz** before Whisper
- [ ] Force the language code and turn on VAD in Faster-Whisper to cut hallucinations
- [ ] Add CER, which suits Devanagari better, and transliteration-aware scoring for Hinglish
- [ ] Compare more STT models (IndicConformer, Sarvam) and publish a results table

## Structure
```
config/models.yaml      model + language routing
models/                 ModelFactory and wrappers (Parler-TTS, Whisper variants)
scripts/                generate / transcribe / evaluate / batch benchmark
tests/                  test sentences
outputs/                reports (CSV)
```
