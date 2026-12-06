"""Record and replay LLM calls, so a paid live run can be re-run offline.

``LLM_BACKEND=record``: every call goes to the real API and the exchange is
appended to a JSONL fixture file (``GRAFT_LLM_FIXTURES``). ``LLM_BACKEND=replay``:
calls are answered from that file and nothing leaves the machine; a call that
was not recorded raises ``ReplayMiss`` (strict), so a replayed run can never
silently mix recorded and invented answers.

Each line: {"key", "model", "role", "temperature", "max_tokens", "prompt_sha256",
"prompt_chars", "response"}. The key is sha256 over model, prompt, temperature
and max_tokens. Prompts are not stored, only their hash; responses are stored.
No API key or header is ever written.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Optional

ENV_PATH = "GRAFT_LLM_FIXTURES"


class ReplayMiss(RuntimeError):
    """A replayed run asked for a call that was not recorded."""


def call_key(model: str, prompt: str, temperature: float, max_tokens: int) -> str:
    blob = json.dumps([model, prompt, round(float(temperature), 4), int(max_tokens)],
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _fixture_path() -> Path:
    p = os.getenv(ENV_PATH, "").strip()
    if not p:
        raise ValueError(f"{ENV_PATH} must point at the fixture JSONL file")
    return Path(p)


class RecordingLLM:
    """Wraps a real adapter and appends every exchange to the fixture file."""

    def __init__(self, inner, path: Path, role: str = "gt") -> None:
        self._inner = inner
        self.model = inner.model
        self.role = role
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, inner, role: str = "gt") -> "RecordingLLM":
        return cls(inner, _fixture_path(), role)

    def __repr__(self) -> str:
        return f"RecordingLLM(model={self.model!r}, path={str(self.path)!r})"

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> str:
        out = self._inner.generate(prompt, temperature=temperature, max_tokens=max_tokens)
        rec = {
            "key": call_key(self.model, prompt, temperature, max_tokens),
            "model": self.model, "role": self.role,
            "temperature": temperature, "max_tokens": max_tokens,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "prompt_chars": len(prompt), "response": out,
        }
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return out

    def __getattr__(self, name):
        if name.startswith("__") or name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)


class ReplayLLM:
    """Answers from a fixture file only; raises on any unrecorded call."""

    def __init__(self, path: Path, model: Optional[str] = None) -> None:
        self.path = Path(path)
        self._by_key: dict[str, str] = {}
        models = set()
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                self._by_key[rec["key"]] = rec["response"]
                models.add(rec["model"])
        if model is None:
            if len(models) != 1:
                raise ValueError(f"fixture {self.path} holds models {sorted(models)}; pass model=")
            model = next(iter(models))
        self.model = model
        self.hits = 0
        self.misses = 0

    @classmethod
    def from_env(cls, role: str = "gt") -> "ReplayLLM":
        model = os.getenv("RAG_LLM_CHAT_MODEL", "").strip() or None
        return cls(_fixture_path(), model)

    def __repr__(self) -> str:
        return f"ReplayLLM(model={self.model!r}, calls={len(self._by_key)})"

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 2048) -> str:
        key = call_key(self.model, prompt, temperature, max_tokens)
        if key not in self._by_key:
            self.misses += 1
            raise ReplayMiss(
                f"call not in fixture {self.path.name} (prompt sha256 "
                f"{hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:12]}, "
                f"max_tokens={max_tokens}); the pipeline changed since recording"
            )
        self.hits += 1
        return self._by_key[key]
