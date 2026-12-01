"""Answer generation with numbered citations.

Each retrieved passage is numbered [1], [2], ... in the prompt, and the model is
asked to cite the numbers it used. Back-ends:
  hf     - local Hugging Face seq2seq model (default google/flan-t5-base, free, CPU)
  groq   - Groq cloud API (needs a free GROQ_API_KEY), default llama-3.3-70b-versatile
  openai - any OpenAI-compatible API (OpenAI, local Ollama)
  none   - no LLM: returns the top passage (for retrieval testing)
"""
from __future__ import annotations

import os

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"

from .chunker import Chunk

PROMPT = """You are a support assistant for the AeroLens X200 drone.
Answer the question using ONLY the numbered context passages.
Cite the passages you used like [1] or [2]. If the answer is not in the context, reply "I don't know based on the manual."

Context:
{context}

Question: {question}
Answer:"""


# Small seq2seq models such as flan-t5 cannot follow a citation instruction (they answer
# with just "[1]"), so for them we ask for a plain answer and add the citation afterwards.
SIMPLE_PROMPT = """Answer the question about the AeroLens X200 drone using only the context.
If the answer is not in the context, say "I don't know based on the manual."

Context:
{context}

Question: {question}
Answer:"""


def _clean(text: str) -> str:
    return text.replace("**", "")


def build_prompt(question: str, chunks: list[Chunk], cite: bool = True) -> str:
    if cite:
        context = "\n\n".join(f"[{i}] ({c.metadata['source']} - {c.metadata.get('section') or c.metadata['title']})\n{_clean(c.text)}"
                              for i, c in enumerate(chunks, start=1))
        return PROMPT.format(context=context, question=question)
    context = "\n\n".join(_clean(c.text) for c in chunks)
    return SIMPLE_PROMPT.format(context=context, question=question)


def add_citation(answer: str, chunks: list[Chunk]) -> str:
    """Append [n] for the passage that shares the most words with the answer."""
    from .bm25 import tokenize

    words = set(tokenize(answer))
    if not words or "don't know" in answer.lower():
        return answer
    overlaps = [len(words & set(tokenize(c.text))) for c in chunks]
    best = max(range(len(chunks)), key=lambda i: overlaps[i])
    return f"{answer} [{best + 1}]" if overlaps[best] else answer


class Generator:
    def __init__(self, backend: str = "hf", model: str | None = None, api_key: str | None = None, base_url: str | None = None):
        self.backend = backend
        if backend == "hf":
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.model_name = model or "google/flan-t5-base"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        elif backend in ("openai", "groq"):
            from openai import OpenAI

            if backend == "groq":
                self.model_name = model or os.getenv("GROQ_MODEL", GROQ_DEFAULT_MODEL)
                base_url = base_url or GROQ_BASE_URL
                api_key = api_key or os.getenv("GROQ_API_KEY")
                if not api_key:
                    raise ValueError("Groq needs an API key: set GROQ_API_KEY or paste it in the app sidebar")
            else:
                self.model_name = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
                base_url = base_url or os.getenv("LLM_BASE_URL")
                api_key = api_key or os.getenv("LLM_API_KEY", os.getenv("OPENAI_API_KEY", "ollama"))
            self.client = OpenAI(base_url=base_url, api_key=api_key)
        elif backend == "none":
            self.model_name = "extractive"
        else:
            raise ValueError("backend must be one of: hf, groq, openai, none")

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        if not chunks:
            return "I don't know based on the manual."
        if self.backend == "none":
            return f"{chunks[0].text} [1]"
        if self.backend == "hf":
            prompt = build_prompt(question, chunks, cite=False)
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
            out = self.model.generate(**inputs, max_new_tokens=160, num_beams=1)
            answer = _clean(self.tokenizer.decode(out[0], skip_special_tokens=True).strip())
            return add_citation(answer, chunks)
        prompt = build_prompt(question, chunks)
        resp = self.client.chat.completions.create(model=self.model_name, temperature=0,
                                                   messages=[{"role": "user", "content": prompt}])
        return resp.choices[0].message.content.strip()
