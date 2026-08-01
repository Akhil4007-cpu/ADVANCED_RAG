"""LLM Factory — remote GROQ model support with local fallback."""

import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

from functools import lru_cache
from config.settings import GROQ_API_KEY, GROQ_MODEL, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, USE_GROQ


class GroqLLM:
    def __init__(self, model_name: str = GROQ_MODEL, api_key: str = GROQ_API_KEY):
        try:
            import groq
        except ImportError as exc:
            raise RuntimeError(
                "The groq package is required for GROQ LLM support. Install it with `pip install groq`."
            ) from exc

        self.client = groq.Groq(api_key=api_key)
        self.model_name = model_name

    def generate(self, question: str, context: str) -> str:
        system_prompt = (
            "You are a helpful assistant. Answer the question using the provided context. "
            "If the context does not contain enough information, say you don't know."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question: {question}\n"
                    "Answer:"
                ),
            },
        ]
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_completion_tokens=LLM_MAX_TOKENS,
            temperature=LLM_TEMPERATURE,
        )
        return response.choices[0].message.content.strip()


class LocalLLM:
    def __init__(self, model_name: str = LLM_MODEL):
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except Exception as exc:
            raise RuntimeError(
                "Failed to import torch/transformers. Install `torch` and `transformers` "
                "to use the local model fallback."
            ) from exc

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.max_input_length = self.tokenizer.model_max_length

    def generate(self, question: str, context: str) -> str:
        prompt = (
            "Use the following context to answer the question. "
            "If the answer is not contained in the context, say you don't know.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_length,
        ).to(self.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=LLM_MAX_TOKENS,
            temperature=LLM_TEMPERATURE,
            do_sample=False,
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def get_llm():
    if USE_GROQ:
        return GroqLLM()
    return LocalLLM()
