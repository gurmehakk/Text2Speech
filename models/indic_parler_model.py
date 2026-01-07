import torch
from .base_model import TTSBase, ModelFactory
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

@ModelFactory.register("tts", "indic_parler")
class IndicParlerModel(TTSBase):
    def load(self):
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(self.config["model_id"]).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.config["model_id"])

    def generate(self, text, language="hindi", **kwargs):
        # Normalization: Add EOS
        text_with_eos = text.strip() + " " + self.tokenizer.eos_token
        
        profiles = {
            "hindi": "A professional female speaker with a clear Hindi tone.",
            "english": "A clear-voiced female speaker with a neutral Indian accent.",
            "hinglish": "A conversational female speaker using a mix of Hindi and English."
        }
        description = profiles.get(language.lower(), profiles["hindi"])

        inputs = self.tokenizer(description, return_tensors="pt").to(self.device)
        prompts = self.tokenizer(text_with_eos, return_tensors="pt").to(self.device)

        # Inference Dropout for variation
        self.model.train() 
        with torch.no_grad():
            gen = self.model.generate(
                input_ids=inputs.input_ids,
                prompt_input_ids=prompts.input_ids,
                do_sample=True,
                temperature=0.5
            )
        return gen.cpu().numpy().squeeze()