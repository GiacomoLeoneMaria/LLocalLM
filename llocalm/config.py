"""Settings: defaults, overridden by ~/.llocalm/config.toml, overridden by LLOCALM_* env vars."""

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HOME = Path(os.environ.get("LLOCALM_HOME", Path.home() / ".llocalm"))


@dataclass
class VllmOptions:
    gpu_memory_utilization: float = 0.92
    max_model_len: int | None = None  # None: model default, auto-reduced if it does not fit
    kv_cache_dtype: str = "fp8"  # halves KV memory; dropped automatically on GPUs that can't do it
    enforce_eager: bool = False  # True: faster startup, slower generation
    max_loras: int = 4
    max_lora_rank: int = 64
    reasoning_parser: str | None = None  # None: picked from the model
    extra_args: list[str] = field(default_factory=list)


@dataclass
class MlxOptions:
    kv_bits: int | None = None  # 4 or 8 to quantize the KV cache (long contexts, but no batching)
    decode_concurrency: int = 4
    prompt_cache_size: int = 4
    extra_args: list[str] = field(default_factory=list)


@dataclass
class LlamaCppOptions:
    ctx_size: int | None = 32768  # capped by the model's own context; None: the model's full context
    n_gpu_layers: int = 999  # all layers on the GPU (Metal/CUDA); 0 for CPU only
    parallel: int | None = None  # None: llama-server picks the number of slots
    vision: bool = True  # load the mmproj next to the model, when there is one
    extra_args: list[str] = field(default_factory=list)


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 4000
    engine_port: int = 4001
    engine: str = "auto"  # auto | mlx | vllm | llamacpp (GGUF models always use llamacpp)
    model_dirs: list[str] = field(default_factory=lambda: ["~/models", "~/.lmstudio/models"])
    default_model: str | None = None  # loaded at startup if set
    trust_remote_code: bool = False  # True: models may run the Python code in their repo
    allowed_hosts: list[str] = field(default_factory=list)  # extra host names the UI/API may be reached with
    vllm: VllmOptions = field(default_factory=VllmOptions)
    mlx: MlxOptions = field(default_factory=MlxOptions)
    llamacpp: LlamaCppOptions = field(default_factory=LlamaCppOptions)

    @property
    def home(self) -> Path:
        return HOME


def load_settings() -> Settings:
    raw: dict = {}
    path = HOME / "config.toml"
    if path.exists():
        raw = tomllib.loads(path.read_text())
    s = Settings(
        **{k: v for k, v in raw.items() if k not in ("vllm", "mlx", "llamacpp")},
        vllm=VllmOptions(**raw.get("vllm", {})),
        mlx=MlxOptions(**raw.get("mlx", {})),
        llamacpp=LlamaCppOptions(**raw.get("llamacpp", {})),
    )
    for name in ("host", "engine", "default_model"):
        if v := os.environ.get(f"LLOCALM_{name.upper()}"):
            setattr(s, name, v)
    for name in ("port", "engine_port"):
        if v := os.environ.get(f"LLOCALM_{name.upper()}"):
            setattr(s, name, int(v))
    HOME.mkdir(parents=True, exist_ok=True)
    HOME.chmod(0o700)  # chats and logs are private to this user
    return s
