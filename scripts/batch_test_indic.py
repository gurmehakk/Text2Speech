import yaml
import os
import time
import pandas as pd
import soundfile as sf
from models.base_model import ModelFactory

def run_benchmarks():
    with open("config/models.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    
    # 1. Store as LIST to prevent dictionary overwriting
    samples_list = []
    with open("tests/indic_test_samples.txt", "r") as f:
        for line in f:
            if ":" in line and not line.startswith("#"):
                lang, text = line.split(":", 1)
                samples_list.append((lang.strip().lower(), text.strip()))

    # Initialize Engine
    tts_name = "indic_parler"
    tts_engine = ModelFactory.create("tts", tts_name, cfg["models"]["tts"][tts_name])
    tts_engine.load()

    os.makedirs("outputs/tts", exist_ok=True)
    test_results = []

    for i, (lang, text) in enumerate(samples_list):
        print(f"🧪 Generating {lang} ({i+1}/{len(samples_list)})...")
        
        # High-quality voice descriptions for the model
        voice_desc = "A clear-voiced female speaker with a calm, professional tone in a quiet room."
        if lang == "english":
            voice_desc = "A professional male speaker delivers his speech with a clear and neutral Indian accent."

        start_time = time.time()
        audio = tts_engine.generate(text, language=lang.capitalize(), description=voice_desc)
        latency = time.time() - start_time
        
        # Unique filename using index i
        filename = f"outputs/tts/{lang}_sample_{i+1}.wav"
        sf.write(filename, audio, 44100) # Explicitly 44.1kHz
        
        test_results.append({
            "ID": i+1, "Language": lang, "Text": text, "Latency": round(latency, 2), "File": filename
        })

    pd.DataFrame(test_results).to_csv("outputs/experiment_summary.csv", index=False)
    print(f"\n✅ Finished! {len(test_results)} high-quality files saved in outputs/tts/")

if __name__ == "__main__":
    run_benchmarks()