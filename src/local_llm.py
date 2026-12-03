"""Minimal llama.cpp server client: start llama-server on a GGUF, send chat requests in parallel, stop.

    with LocalLLM("data/gguf/hymt3-1.8b-ft-Q5_K_M-imat.gguf") as llm:
        texts = llm.chat_many([[{"role": "user", "content": "..."}], ...], max_tokens=32)
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Self

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "data/tools/llama.cpp/build/bin/llama-server"
DEFAULT_GGUF = ROOT / "data/gguf/hymt3-1.8b-ft-Q5_K_M-imat.gguf"


class LocalLLM:
    def __init__(self, gguf: str | Path = DEFAULT_GGUF, port: int = 8100, parallel: int = 4, ctx_per_slot: int = 4096):
        self.gguf, self.port, self.parallel, self.ctx = Path(gguf), port, parallel, ctx_per_slot * parallel
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> Self:
        if not SERVER.exists():
            raise FileNotFoundError(f"{SERVER} missing: build llama.cpp (see README)")
        self.proc = subprocess.Popen(
            [str(SERVER), "-m", str(self.gguf), "--port", str(self.port), "-c", str(self.ctx), "-np", str(self.parallel),
             "-ngl", "99", "--jinja", "--no-webui"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(240):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as fh:
                    if fh.status == 200:
                        return self
            except OSError:
                time.sleep(0.5)
        self.__exit__()
        raise RuntimeError("llama-server did not start")

    def __exit__(self, *exc) -> None:
        if self.proc:
            self.proc.terminate()
            self.proc.wait()
            self.proc = None

    def chat(self, messages: list[dict], max_tokens: int = 1024, temperature: float = 0.0) -> str:
        payload = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens, "repeat_penalty": 1.05}
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as fh:
            return json.loads(fh.read())["choices"][0]["message"]["content"]

    def chat_many(self, batch: list[list[dict]], **kw) -> list[str]:
        with ThreadPoolExecutor(self.parallel) as ex:
            return list(ex.map(lambda m: self.chat(m, **kw), batch))
