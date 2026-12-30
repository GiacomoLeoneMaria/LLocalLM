"""vLLM on NVIDIA GPUs, with hardware-aware tuning and a self-healing start."""

import json
import re

from ..catalog import Adapter, Model
from .base import Engine, find_executable

# model_type -> vLLM --reasoning-parser. Other templates with <think> tags use "qwen3",
# which also copes with templates that open the <think> tag in the prompt.
REASONING_PARSERS = {
    "deepseek_v3": "deepseek_r1",
    "gpt_oss": "openai_gptoss",
    "glm4_moe": "glm45",
    "granite": "granite",
    "hunyuan_v1_moe": "hunyuan_a13b",
}


class VllmEngine(Engine):
    name = "vllm"
    key_env = "VLLM_API_KEY"

    def options(self, model: Model) -> dict:
        o = self.settings.vllm
        min_cc = min((g.compute_capability for g in self.hardware.gpus), default=9.0)
        opts = {
            "gpu_memory_utilization": o.gpu_memory_utilization,
            "max_model_len": o.max_model_len,
            "kv_cache_dtype": o.kv_cache_dtype,
            "enforce_eager": o.enforce_eager,
            "dtype": None,
            "lora": True,
        }
        if min_cc < 8.0:  # Volta/Turing: no bfloat16, no fp8 KV, no LoRA kernels
            opts.update(dtype="float16", kv_cache_dtype="auto", lora=min_cc >= 7.5)
        return opts

    def command(self, model: Model, adapters: list[Adapter], opts: dict) -> list[str]:
        o = self.settings.vllm
        gpus = len(self.hardware.gpus) or 1
        tp = 1 << (gpus.bit_length() - 1)  # largest power of two <= number of GPUs
        cmd = [
            find_executable("vllm"), "serve", model.path,
            "--served-model-name", model.id,
            "--host", "127.0.0.1",
            "--port", str(self.settings.engine_port),
            "--tensor-parallel-size", str(tp),
            "--gpu-memory-utilization", f"{opts['gpu_memory_utilization']:.2f}",
            "--kv-cache-dtype", opts["kv_cache_dtype"],
            "--scheduling-policy", "priority",  # chat first, background tasks after
            "--allowed-origins", json.dumps([self.base_url]),  # the default is any web site
        ]
        if self.settings.trust_remote_code:
            cmd.append("--trust-remote-code")
        if opts["max_model_len"]:
            cmd += ["--max-model-len", str(opts["max_model_len"])]
        if opts["dtype"]:
            cmd += ["--dtype", opts["dtype"]]
        if opts["enforce_eager"]:
            cmd.append("--enforce-eager")
        if model.thinking:
            cmd += ["--reasoning-parser", o.reasoning_parser or REASONING_PARSERS.get(model.model_type, "qwen3")]
        if peft := self.active_adapters(adapters, opts):
            cmd += ["--enable-lora", "--max-loras", str(o.max_loras), "--max-lora-rank", str(o.max_lora_rank)]
            cmd += ["--lora-modules", *(f"{a.id}={a.path}" for a in peft)]
        return cmd + o.extra_args

    def fix(self, logs: str, opts: dict) -> str | None:
        # Only error lines: vLLM also echoes its own arguments (e.g. kv_cache_dtype) at startup.
        logs = "\n".join(l for l in logs.splitlines() if re.search(r"Error|Exception|error:", l))
        # The context does not fit in the KV cache: use the length vLLM says would fit.
        m = re.search(r"estimated maximum model length is (\d+)", logs) or re.search(
            r"maximum number of tokens that can be stored in KV cache \((\d+)\)", logs)
        if m:
            opts["max_model_len"] = int(m.group(1)) // 1024 * 1024
            return f"Context reduced to {opts['max_model_len']} tokens to fit in GPU memory."

        if opts["lora"] and ("does not support LoRA" in logs or "max_num_batched_tokens" in logs):
            opts["lora"] = False
            return "This model does not support LoRA with vLLM: adapters disabled."

        if opts["kv_cache_dtype"] != "auto" and re.search(r"fp8|kv_cache_dtype", logs, re.IGNORECASE):
            opts["kv_cache_dtype"] = "auto"
            return "fp8 KV cache not supported on this GPU: using the model's format."

        if "Bfloat16 is only supported" in logs:
            opts["dtype"] = "float16"
            return "bfloat16 not supported: using float16."

        if re.search(r"No available memory for the cache blocks|out of memory|OutOfMemoryError", logs, re.IGNORECASE):
            if not opts["enforce_eager"]:
                opts["enforce_eager"] = True  # CUDA graphs need extra memory
                return "Not enough GPU memory: disabling CUDA graphs."
            current = opts["max_model_len"] or 32768 * 2
            if current > 4096:
                opts["max_model_len"] = current // 2
                return f"Not enough GPU memory: context reduced to {opts['max_model_len']} tokens."
        return None

    def active_adapters(self, adapters: list[Adapter], opts: dict) -> list[Adapter]:
        return [a for a in adapters if a.format == "peft"] if opts["lora"] else []

    def request_fields(self, adapter: str | None, priority: int) -> dict:
        fields = {"priority": priority}
        if adapter:
            fields["model"] = adapter  # vLLM routes to the LoRA by its served name
        return fields
