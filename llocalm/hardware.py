"""Detect what this machine can run: Apple Silicon -> MLX, NVIDIA GPUs -> vLLM."""

import platform
import shutil
import subprocess
from dataclasses import dataclass, field

GB = 1024**3


@dataclass
class Gpu:
    name: str
    memory_gb: float
    compute_capability: float


@dataclass
class Hardware:
    engine: str | None  # "mlx", "vllm" or None when nothing usable was found
    description: str
    memory_gb: float  # memory usable for model weights + KV cache
    gpus: list[Gpu] = field(default_factory=list)


def _nvidia_gpus() -> list[Gpu]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        name, mem_mib, cc = (p.strip() for p in line.split(","))
        gpus.append(Gpu(name, round(float(mem_mib) / 1024, 1), float(cc)))
    return gpus


def detect(preferred: str = "auto") -> Hardware:
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
        # macOS lets the GPU wire about 75% of unified memory by default.
        return Hardware("mlx" if preferred in ("auto", "mlx") else None,
                        f"{chip} · {total / GB:.0f} GB", round(total / GB * 0.75, 1))

    gpus = _nvidia_gpus()
    if gpus:  # llama.cpp uses the GPUs too when vLLM is switched off
        names = ", ".join(sorted({g.name for g in gpus}))
        return Hardware("vllm" if preferred in ("auto", "vllm") else None, f"{len(gpus)}× {names}",
                        round(sum(g.memory_gb for g in gpus), 1), gpus)

    return Hardware(None, f"{platform.system()} {platform.machine()} (no supported GPU)", 0)
