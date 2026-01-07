import torch
import torchaudio

class ModelFactory:
    _registry = {"tts": {}, "stt": {}}

    @classmethod
    def register(cls, category, name):
        def decorator(model_class):
            cls._registry[category][name] = model_class
            return model_class
        return decorator

    @classmethod
    def create(cls, category, name, config):
        if name not in cls._registry[category]:
            raise ValueError(f"{name} not found in {category} registry.")
        return cls._registry[category][name](config)

class TTSBase:
    def __init__(self, config):
        self.config = config
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.sample_rate = config.get("sample_rate", 44100)
        
        # Audio Transformation: MEL Spectrogram Logic
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_mels=80,
            n_fft=1024,
            hop_length=256
        ).to(self.device)

    def to_mel_db(self, waveform):
        """Converts raw audio to Mel-spectrogram in decibels."""
        mel_spec = self.mel_transform(waveform)
        return torchaudio.transforms.AmplitudeToDB()(mel_spec)

class STTBase:
    def __init__(self, config):
        self.config = config
        self.device = "cpu"