from ..config import Settings
from ..hardware import Hardware
from .base import Engine, EngineError, find_executable
from .llamacpp import LlamaCppEngine
from .mlx import MlxEngine
from .vllm import VllmEngine


def create_engines(settings: Settings, hardware: Hardware) -> list[Engine]:
    """The engine for this hardware (MLX or vLLM), then llama.cpp for GGUF models."""
    engines: list[Engine] = []
    if primary := {"mlx": MlxEngine, "vllm": VllmEngine}.get(hardware.engine or ""):
        engines.append(primary(settings, hardware))
    # with "auto" only when llama-server is installed; asked for explicitly, a missing one errors on load
    if settings.engine == "llamacpp" or (settings.engine == "auto" and _installed("llama-server")):
        engines.append(LlamaCppEngine(settings, hardware))
    return engines


def _installed(name: str) -> bool:
    try:
        find_executable(name)
    except EngineError:
        return False
    return True


__all__ = ["Engine", "EngineError", "create_engines"]
