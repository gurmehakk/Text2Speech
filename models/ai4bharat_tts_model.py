import torch
import numpy as np
from .base_model import TTSBase, ModelFactory

@ModelFactory.register("tts", "ai4bharat_tts")
class AI4BharatTTSModel(TTSBase):
    """AI4Bharat Indic-TTS: FastPitch + HiFi-GAN architecture"""
    
    def load(self):
        # pip install git+https://github.com/AI4Bharat/Indic-TTS
        try:
            from tts_infer.tts import TextToMel, MelToWav
            print(f"Loading AI4Bharat model from {self.config.get('glow_path')}")
            
            self.text_to_mel = TextToMel(
                glow_model_dir=self.config.get("glow_path"), 
                device=self.device
            )
            self.mel_to_wav = MelToWav(
                hifi_model_dir=self.config.get("hifi_path"), 
                device=self.device
            )
        except ImportError:
            print("Error: AI4Bharat packages not found. Run: pip install git+https://github.com/AI4Bharat/Indic-TTS")
            self.text_to_mel = None

    def generate(self, text, language="hindi", **kwargs):
        if not self.text_to_mel:
            return np.zeros(22050) # Return silence if not loaded
            
        mel = self.text_to_mel.generate_mel(text)
        audio, sr = self.mel_to_wav.generate_wav(mel)
        return audio