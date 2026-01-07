from .base_model import STTBase, ModelFactory
from faster_whisper import WhisperModel

@ModelFactory.register("stt", "indic_whisper")
class IndicWhisperModel(STTBase):
    def load(self):
        # This will now work with the Systran model
        self.model = WhisperModel(
            self.config["model_id"], 
            device=self.device, 
            compute_type=self.config.get("compute_type", "int8")
        )

    def transcribe(self, audio_path, language=None, **kwargs):
        # segments is a generator; you MUST convert it to a list to trigger the work
        segments, _ = self.model.transcribe(audio_path, language=language, beam_size=5)
        
        # This line forces the model to actually process the audio
        segments = list(segments) 
        
        return " ".join([s.text for s in segments]).strip()