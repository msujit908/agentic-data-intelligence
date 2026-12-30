"""Lazy-loaded local Hugging Face Transformers model wrapper with CPU fallback."""

from typing import Any


class LocalHuggingFaceModel:
    """Loads a local or cached Hugging Face causal LM only when explicitly invoked."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._pipeline: Any = None

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        resolved_device = self.device
        if resolved_device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        dtype = torch.float16 if resolved_device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            device_map="auto" if resolved_device == "cuda" else None,
        )
        self._pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
        )

    def generate(self, prompt: str) -> str:
        """Generate text from the local Hugging Face model."""
        self._load()
        do_sample = self.temperature > 0.0
        outputs = self._pipeline(
            prompt,
            max_new_tokens=self.max_tokens,
            do_sample=do_sample,
            temperature=self.temperature if do_sample else None,
            return_full_text=False,
        )
        return str(outputs[0]["generated_text"]).strip()
