"""Talk to the running engine. Both engines speak OpenAI; this hides their small differences:
reasoning arrives as one `reasoning` stream whatever field (or <think> tag) the engine uses."""

import json
import re
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from .engines import Engine, EngineError

# Lower runs first on vLLM (--scheduling-policy priority).
PRIORITY_CHAT, PRIORITY_BACKGROUND = 0, 1

SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")
# Fallbacks when the model ships no generation_config.json (values recommended for Qwen3-style models).
PRESET_THINKING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
PRESET_CHAT = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}


class ThinkSplitter:
    """Split streamed text on <think>...</think> tags, for engines that leave them in the content."""

    def __init__(self):
        self.buf, self.thinking = "", False

    def feed(self, text: str) -> list[tuple[str, str]]:
        self.buf += text
        out = []
        while True:
            tag = "</think>" if self.thinking else "<think>"
            i = self.buf.find(tag)
            if i < 0:
                break
            if i:
                out.append(self._kind(self.buf[:i]))
            self.buf, self.thinking = self.buf[i + len(tag):], not self.thinking
        # Hold back a trailing fragment that may be the start of a tag.
        keep = next((n for n in range(min(len(tag), len(self.buf)), 0, -1) if tag.startswith(self.buf[-n:])), 0)
        if len(self.buf) > keep:
            out.append(self._kind(self.buf[: len(self.buf) - keep]))
            self.buf = self.buf[len(self.buf) - keep:]
        return out

    def flush(self) -> list[tuple[str, str]]:
        out, self.buf = ([self._kind(self.buf)] if self.buf else []), ""
        return out

    def _kind(self, text: str) -> tuple[str, str]:
        return ("reasoning" if self.thinking else "content", text)


def sampling_for(model_path: str, thinking: bool, overrides: dict | None = None) -> dict:
    """Model's own recommended sampling, else a preset; chat settings win."""
    try:
        cfg = json.loads((Path(model_path) / "generation_config.json").read_text())
        base = {k: cfg[k] for k in SAMPLING_KEYS if k in cfg}
    except (OSError, ValueError):
        base = {}
    if "temperature" not in base:
        base = {**(PRESET_THINKING if thinking else PRESET_CHAT), **base}
    return {**base, **{k: v for k, v in (overrides or {}).items() if v is not None}}


class LLM:
    def __init__(self, engine: Engine):
        self.engine = engine

    def _body(self, messages: list[dict], *, thinking: bool | None, adapter: str | None, priority: int,
              **params) -> dict:
        model = self.engine.model
        if self.engine.state != "ready" or not model:
            raise EngineError("No model loaded.")
        body = {"model": model.id, "messages": messages, **params,
                **self.engine.request_fields(adapter, priority)}
        if thinking is not None and model.thinking_toggle:
            body["chat_template_kwargs"] = {"enable_thinking": thinking}
        return body

    async def stream(self, messages: list[dict], *, thinking: bool | None = None, adapter: str | None = None,
                     priority: int = PRIORITY_CHAT, **params) -> AsyncIterator[tuple[str, str]]:
        """Yield ("reasoning" | "content", text) chunks."""
        body = self._body(messages, thinking=thinking, adapter=adapter, priority=priority, stream=True, **params)
        splitter = ThinkSplitter()
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10), headers=self.engine.headers) as client:
            async with client.stream("POST", f"{self.engine.base_url}/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    raise EngineError(_error_text(await r.aread()))
                async for line in r.aiter_lines():
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    choices = json.loads(line[5:]).get("choices") or [{}]
                    delta = choices[0].get("delta", {})
                    if reasoning := delta.get("reasoning_content") or delta.get("reasoning"):
                        yield "reasoning", reasoning
                    if content := delta.get("content"):
                        for chunk in splitter.feed(content):
                            yield chunk
        for chunk in splitter.flush():
            yield chunk

    async def complete(self, messages: list[dict], *, priority: int = PRIORITY_BACKGROUND, **params) -> str:
        """One non-streamed answer, reasoning switched off where possible and stripped anyway."""
        body = self._body(messages, thinking=False, adapter=None, priority=priority, **params)
        async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10), headers=self.engine.headers) as client:
            r = await client.post(f"{self.engine.base_url}/v1/chat/completions", json=body)
        if r.status_code != 200:
            raise EngineError(_error_text(r.content))
        content = r.json()["choices"][0]["message"].get("content") or ""
        return re.sub(r"<think>.*?</think>|^.*?</think>", "", content, flags=re.DOTALL).strip()



def _error_text(raw: bytes) -> str:
    try:
        data = json.loads(raw)
        err = data.get("error", data)
        return err.get("message", str(err)) if isinstance(err, dict) else str(err)
    except ValueError:
        return raw.decode(errors="replace")[:500]
