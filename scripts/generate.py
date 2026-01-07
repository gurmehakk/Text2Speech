import argparse
import yaml
from models import ModelFactory
import soundfile as sf

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--lang", type=str, default="hindi")
    parser.add_argument("--out", type=str, default="outputs/tts/output.wav")
    args = parser.parse_args()

    with open("config/models.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    model_name = cfg["languages"][args.lang]["tts"]
    model = ModelFactory.create("tts", model_name, cfg["models"]["tts"][model_name])
    model.load()

    audio = model.generate(args.text, language=args.lang.capitalize())
    sf.write(args.out, audio, cfg["models"]["tts"][model_name]["sample_rate"])
    print(f"✨ Audio saved to {args.out}")

if __name__ == "__main__":
    main()