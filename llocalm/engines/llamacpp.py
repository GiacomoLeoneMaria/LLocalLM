"""GGUF models via llama.cpp's `llama-server` (Metal on Apple Silicon, CUDA or CPU elsewhere)."""

import re
import sys

import httpx

from ..catalog import Adapter, Model
from .base import Engine, find_executable

MIN_CONTEXT = 4096
INSTALL_HINT = ("install llama.cpp with `brew install llama.cpp`" if sys.platform == "darwin" else
                "build llama.cpp (see \"llama.cpp on Linux\" in the README)") + " and restart LLocaLM"


class LlamaCppEngine(Engine):
    name = "llamacpp"
    key_env = "LLAMA_API_KEY"

    def options(self, model: Model) -> dict:
        ctx = self.settings.llamacpp.ctx_size
        if model.context:  # never ask for more than the model was trained on
            ctx = min(ctx, model.context) if ctx else model.context
        return {"ctx_size": ctx}

    def command(self, model: Model, adapters: list[Adapter], opts: dict) -> list[str]:
        o = self.settings.llamacpp
        cmd = [
            find_executable("llama-server", INSTALL_HINT),
            "--model", model.path,
            "--alias", model.id,
            "--host", "127.0.0.1",
            "--port", str(self.settings.engine_port),
            "--n-gpu-layers", str(o.n_gpu_layers),
            "--jinja",  # the model's own chat template, with enable_thinking support
            "--reasoning-format", "deepseek",  # reasoning in its own field, not in the content
        ]
        if opts["ctx_size"]:
            cmd += ["--ctx-size", str(opts["ctx_size"])]
        if o.parallel:
            cmd += ["--parallel", str(o.parallel)]
        if model.mmproj and o.vision:
            cmd += ["--mmproj", model.mmproj]
        return cmd + o.extra_args

    def fix(self, logs: str, opts: dict) -> str | None:
        if not re.search(r"failed to allocate|out of memory|insufficient memory|failed to create context",
                         logs, re.IGNORECASE):
            return None
        current = opts["ctx_size"] or 32768 * 2
        if current <= MIN_CONTEXT:
            return None
        opts["ctx_size"] = max(MIN_CONTEXT, current // 2)
        return f"Not enough memory: context reduced to {opts['ctx_size']} tokens."

    async def _context(self) -> int | None:
        try:
            async with httpx.AsyncClient(timeout=5, headers=self.headers) as client:
                props = (await client.get(f"{self.base_url}/props")).json()
            return props.get("default_generation_settings", {}).get("n_ctx") or props.get("n_ctx")
        except (httpx.HTTPError, ValueError, AttributeError):
            return None
