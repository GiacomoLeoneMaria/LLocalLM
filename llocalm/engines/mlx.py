"""MLX on Apple Silicon via `mlx_lm server` (batching, prompt cache and reasoning built in)."""

import sys

from ..catalog import Adapter, Model
from .base import Engine


class MlxEngine(Engine):
    name = "mlx"

    def command(self, model: Model, adapters: list[Adapter], opts: dict) -> list[str]:
        o = self.settings.mlx
        cmd = [
            sys.executable, "-m", "llocalm.engines.mlx_server",  # mlx_lm server + API key
            "--model", model.path,
            "--host", "127.0.0.1",
            "--port", str(self.settings.engine_port),
            "--max-tokens", "32768",  # the server default (512) would cut answers short
            "--decode-concurrency", str(o.decode_concurrency),
            "--prompt-cache-size", str(o.prompt_cache_size),
            "--allowed-origins", self.base_url,  # the default is any web site
        ]
        if self.settings.trust_remote_code:
            cmd.append("--trust-remote-code")
        if o.kv_bits:
            cmd += ["--kv-bits", str(o.kv_bits)]
        # MLX applies one adapter, chosen when the model is loaded.
        if active := self.active_adapters(adapters, opts):
            cmd += ["--adapter-path", active[0].path]
        return cmd + o.extra_args

    def active_adapters(self, adapters: list[Adapter], opts: dict) -> list[Adapter]:
        return [a for a in adapters if a.format == "mlx"][:1]

    def request_fields(self, adapter: str | None, priority: int) -> dict:
        return {"model": "default_model"}  # any other name makes mlx_lm try to load it
