import yaml
import os
import pandas as pd
import numpy as np
import soundfile as sf
import string
import re
from jiwer import wer
from tqdm import tqdm
from models import ModelFactory

def clean_text(text):
    """Deep normalization to remove false errors."""
    if not text: return ""
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return re.sub(r'\s+', ' ', text).strip()

def run_experiment():
    with open("config/models.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    
    tts = ModelFactory.create("tts", "indic_parler", cfg["models"]["tts"]["indic_parler"])
    tts.load()
    
    stt_engines = {
        "indic_whisper": ModelFactory.create("stt", "indic_whisper", cfg["models"]["stt"]["indic_whisper"]),
        "hinglish_whisper": ModelFactory.create("stt", "hinglish_whisper", cfg["models"]["stt"]["hinglish_whisper"])
    }
    for engine in stt_engines.values(): engine.load()

    with open("tests/indic_test_samples.txt", "r") as f:
        samples = [line.split(":", 1) for line in f if ":" in line and not line.startswith("#")]

    results = []
    os.makedirs("outputs/tts", exist_ok=True)

    for i, (lang_raw, ref_text) in enumerate(tqdm(samples, desc="Evaluating Pipeline")):
        lang = lang_raw.strip().lower()
        audio_path = f"outputs/tts/{lang}_{i}.wav"
        
        audio = tts.generate(ref_text, language=lang)
        
        # Stop Token logic for trimming
        if audio is not None and np.max(np.abs(audio)) > 0.001:
            sf.write(audio_path, audio, 44100)
            engine_key = cfg["languages"][lang]["stt"]
            lang_code = cfg["languages"][lang]["code"]
            hyp_text = stt_engines[engine_key].transcribe(audio_path, language=lang_code)
        else:
            hyp_text = ""

        results.append({
            "Lang": lang, 
            "Ref": ref_text, 
            "Hyp": hyp_text, 
            "WER": round(wer(clean_text(ref_text), clean_text(hyp_text)), 4)
        })

        if (i + 1) % 25 == 0:
            pd.DataFrame(results).to_csv("outputs/final_wer_report.csv", index=False)

    print(f"\nFinal Results: outputs/final_wer_report.csv")

if __name__ == "__main__":
    run_experiment()