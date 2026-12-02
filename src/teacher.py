"""Teacher interface: one `complete()` / `translate()` contract, swappable backends.

- StubTeacher: no model; returns None (local runs without a GPU or API key).
- VLLMTeacher: Hy-MT3-7B (or any HF model) via vLLM on Kaggle.
- OpenAICompatTeacher: any OpenAI-compatible HTTP API (OpenAI, or a hosted vLLM server).

Callers must handle None (e.g. leave a bible summary empty for the user to fill in).
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Sequence


class Teacher(ABC):
    name = "teacher"

    @abstractmethod
    def complete_batch(self, prompts: Sequence[str], max_tokens: int = 512, temperature: float = 0.3) -> list[str | None]:
        """Single-turn chat completions, one user message per prompt."""

    def complete(self, prompt: str, **kw) -> str | None:
        return self.complete_batch([prompt], **kw)[0]


class StubTeacher(Teacher):
    name = "stub"

    def complete_batch(self, prompts, max_tokens=512, temperature=0.3):
        return [None] * len(prompts)


class VLLMTeacher(Teacher):
    def __init__(self, model: str, tensor_parallel_size: int = 2, dtype: str = "float16",
                 max_model_len: int = 4096, gpu_memory_utilization: float = 0.92, **sampling):
        from vllm import LLM  # imported lazily: only available on Kaggle

        self.name = model
        self.llm = LLM(model=model, tensor_parallel_size=tensor_parallel_size, dtype=dtype,
                       max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       enable_prefix_caching=True)
        self.sampling = sampling

    def complete_batch(self, prompts, max_tokens=512, temperature=None):
        from vllm import SamplingParams

        kw = dict(self.sampling)
        if temperature is not None:
            kw["temperature"] = temperature
        sp = SamplingParams(max_tokens=max_tokens, **kw)
        res = self.llm.chat([[{"role": "user", "content": p}] for p in prompts], sp)
        return [r.outputs[0].text for r in res]


class OpenAICompatTeacher(Teacher):
    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY"):
        from openai import OpenAI

        self.name = model
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get(api_key_env))

    def complete_batch(self, prompts, max_tokens=512, temperature=0.3):
        out: list[str | None] = []
        for p in prompts:
            try:
                r = self.client.chat.completions.create(
                    model=self.name, messages=[{"role": "user", "content": p}],
                    max_completion_tokens=max_tokens, temperature=temperature)
                out.append(r.choices[0].message.content)
            except Exception:  # keep going; caller treats None as "no answer"
                out.append(None)
        return out


def make_teacher(kind: str = "stub", **kw) -> Teacher:
    return {"stub": StubTeacher, "vllm": VLLMTeacher, "openai": OpenAICompatTeacher}[kind](**kw)
