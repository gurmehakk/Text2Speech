import argparse
import yaml
import os
from models.base_model import ModelFactory

def main():
    parser = argparse.ArgumentParser(description="Indic STT Transcription Script")
    parser.add_argument("--audio", type=str, required=True, help="Path to input audio file")
    parser.add_argument("--lang", type=str, default="hindi", help="Language code (hi, ta, te, etc.)")
    parser.add_argument("--model", type=str, default="indic_whisper")
    args = parser.parse_args()

    with open("config/models.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    # Load Model
    model_cfg = cfg["models"]["stt"][args.model]
    stt_engine = ModelFactory.create("stt", args.model, model_cfg)
    stt_engine.load()

    # Transcribe
    print(f"🎙️ Transcribing {args.audio}...")
    text = stt_engine.transcribe(args.audio, language=args.lang)
    
    print("-" * 30)
    print(f"Result: {text}")
    print("-" * 30)

if __name__ == "__main__":
    main()