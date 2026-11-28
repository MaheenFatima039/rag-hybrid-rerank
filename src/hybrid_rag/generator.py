"""Answer generation with numbered citations.

Each retrieved passage is numbered [1], [2], ... in the prompt, and the model is
asked to cite the numbers it used. Back-ends:
  hf     - local Hugging Face seq2seq model (default google/flan-t5-base, free, CPU)
  openai - any OpenAI-compatible API (OpenAI, Groq, local Ollama)
  none   - no LLM: returns the top passage (for retrieval testing)
"""
from __future__ import annotations

import os

from .chunker import Chunk

PROMPT = """You are a support assistant for the AeroLens X200 drone.
Answer the question using ONLY the numbered context passages.
Cite the passages you used like [1] or [2]. If the answer is not in the context, reply "I don't know based on the manual."

Context:
{context}

Question: {question}
Answer:"""


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(f"[{i}] ({c.metadata['source']} - {c.metadata.get('section') or c.metadata['title']})\n{c.text}"
                          for i, c in enumerate(chunks, start=1))
    return PROMPT.format(context=context, question=question)


class Generator:
    def __init__(self, backend: str = "hf", model: str | None = None):
        self.backend = backend
        if backend == "hf":
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.model_name = model or "google/flan-t5-base"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        elif backend == "openai":
            from openai import OpenAI

            self.model_name = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
            self.client = OpenAI(base_url=os.getenv("LLM_BASE_URL"),
                                 api_key=os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", "ollama")))
        elif backend == "none":
            self.model_name = "extractive"
        else:
            raise ValueError("backend must be hf, openai or none")

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        if not chunks:
            return "I don't know based on the manual."
        if self.backend == "none":
            return f"{chunks[0].text} [1]"
        prompt = build_prompt(question, chunks)
        if self.backend == "hf":
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
            out = self.model.generate(**inputs, max_new_tokens=160, num_beams=4)
            return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        resp = self.client.chat.completions.create(model=self.model_name, temperature=0,
                                                   messages=[{"role": "user", "content": prompt}])
        return resp.choices[0].message.content.strip()
