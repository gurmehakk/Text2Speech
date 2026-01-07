import whisper # Ensure you have 'pip install openai-whisper'
from .base_model import STTBase, ModelFactory

@ModelFactory.register("stt", "hinglish_whisper")
class HinglishWhisperModel(STTBase):
    def load(self):
        # Standard whisper library loads the original HF weights correctly
        self.model = whisper.load_model("small")

    def transcribe(self, audio_path, language="hi", **kwargs):
        # Perform transcription
        result = self.model.transcribe(audio_path, language=language)
        return result["text"].strip()