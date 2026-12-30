"""Find models and LoRA adapters already on disk (HuggingFace cache, LM Studio, custom folders)."""

import json
import logging
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from . import gguf

log = logging.getLogger("llocalm.catalog")

GB = 1024**3
WEIGHTS = ("*.safetensors", "*.bin")
# Quantizations only one engine can load.
VLLM_ONLY = {"awq", "gptq", "fp8", "compressed-tensors", "bitsandbytes", "gptq_marlin", "awq_marlin"}


@dataclass
class Model:
    id: str
    path: str
    size_gb: float
    quant: str  # "bf16", "mlx-4bit", "awq", ...
    engines: list[str]  # which engines can load it
    context: int | None
    thinking: bool  # the chat template knows about reasoning
    thinking_toggle: bool  # reasoning can be switched off (enable_thinking)
    vision: bool
    model_type: str
    chat: bool  # has a chat template (base models are listed but not loadable)
    mmproj: str | None = None  # GGUF only: the vision projector next to the weights

    def public(self, budget_gb: float, engines: list[str]) -> dict:
        d = asdict(self)
        d["fits"] = self.size_gb * 1.1 < budget_gb  # weights plus a little room for the KV cache
        d["loadable"] = self.chat and any(e in engines for e in self.engines)
        return d


@dataclass
class Adapter:
    id: str
    path: str
    base_model: str | None
    format: str  # "peft" (vLLM) or "mlx"

    def fits(self, model: Model) -> bool:
        """Loose check: the adapter's base model name matches the loaded model's name."""
        if not self.base_model:
            return True
        return _norm(self.base_model) in _norm(model.id) or _norm(model.id) in _norm(self.base_model)


def _norm(name: str) -> str:
    name = name.rstrip("/").split("/")[-1].lower()
    return re.sub(r"[-_.](mlx|awq|gptq|fp8|bf16|fp16|\d+bit|instruct|it)\b", "", name)


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _chat_template(path: Path) -> str:
    for name in ("chat_template.jinja", "chat_template.json"):
        if (path / name).exists():
            return (path / name).read_text(errors="ignore")
    tpl = _read_json(path / "tokenizer_config.json").get("chat_template", "")
    if isinstance(tpl, list):  # [{"name": ..., "template": ...}]
        tpl = " ".join(t.get("template", "") for t in tpl)
    return tpl or ""


def _quant(config: dict) -> str:
    if q := config.get("quantization"):  # MLX
        return f"mlx-{q.get('bits', '?')}bit"
    if q := config.get("quantization_config"):
        return q.get("quant_method", "quantized")
    return config.get("torch_dtype") or config.get("dtype") or "fp16"


def _inspect(path: Path, model_id: str) -> list[Model | Adapter]:
    item = _inspect_folder(path, model_id)
    return [item] if item else _inspect_gguf(path, model_id)


def _inspect_folder(path: Path, model_id: str) -> Model | Adapter | None:
    cfg_adapter = path / "adapter_config.json"
    if cfg_adapter.exists():
        cfg = _read_json(cfg_adapter)
        fmt = "mlx" if (path / "adapters.safetensors").exists() else "peft"
        return Adapter(model_id, str(path), cfg.get("base_model_name_or_path") or cfg.get("model"), fmt)

    config = _read_json(path / "config.json")
    weights = [f for pattern in WEIGHTS for f in path.glob(pattern)]
    if not config or not weights:
        return None

    quant = _quant(config)
    if quant.startswith("mlx"):
        engines = ["mlx"]
    elif quant in VLLM_ONLY:
        engines = ["vllm"]
    else:
        engines = ["mlx", "vllm"]

    text_cfg = config.get("text_config") or config
    template = _chat_template(path)
    return Model(
        id=model_id,
        path=str(path),
        size_gb=round(sum(f.stat().st_size for f in weights) / GB, 1),
        quant=quant,
        engines=engines,
        context=text_cfg.get("max_position_embeddings"),
        thinking=any(m in template for m in ("<think>", "enable_thinking", "reasoning_effort")),
        thinking_toggle="enable_thinking" in template,
        vision="vision_config" in config,
        model_type=config.get("model_type", ""),
        chat=bool(template),
    )


SPLIT = re.compile(r"-(\d{5})-of-(\d{5})$")  # model-00001-of-00003.gguf
GGUF_QUANT = re.compile(r"(?i)[-_.]((?:I?Q\d[_A-Z0-9]*)|BF16|F16|F32)$")
GGUF_FILE_TYPES = {0: "F32", 1: "F16", 7: "Q8_0", 15: "Q4_K_M", 17: "Q5_K_M", 18: "Q6_K", 32: "BF16"}


def split_stem(stem: str) -> tuple[str, str | None, str | None]:
    """"name-00001-of-00003" -> ("name", "00001", "00003"); (stem, None, None) for a single file."""
    m = SPLIT.search(stem)
    return (stem[: m.start()], m.group(1), m.group(2)) if m else (stem, None, None)


def gguf_quant(stem: str) -> str | None:
    m = GGUF_QUANT.search(stem)
    return m.group(1).upper() if m else None


def pick_mmproj(names: list[str]) -> str | None:
    """Prefer the 16 bit projector."""
    return next((n for n in names if "f16" in n.lower()), names[0] if names else None)


def _inspect_gguf(path: Path, model_id: str) -> list[Model]:
    """Every GGUF in the folder is its own model (one per quantization); mmproj files add vision."""
    files = sorted(f for f in path.glob("*.gguf") if not f.name.startswith("."))
    projectors = [f for f in files if f.name.lower().startswith("mmproj")]
    picked = pick_mmproj([f.name for f in projectors])
    mmproj = path / picked if picked else None
    models: list[Model] = []
    for f in files:
        if f in projectors:
            continue
        stem, part, total = split_stem(f.stem)
        parts = [f]
        if part:
            if part != "00001":
                continue
            parts = [p for p in files if split_stem(p.stem)[::2] == (stem, total)]
        meta = gguf.metadata(f)
        if not meta:
            continue
        arch = meta.get("general.architecture", "")
        template = meta.get("tokenizer.chat_template") or ""
        quant = gguf_quant(stem) or GGUF_FILE_TYPES.get(meta.get("general.file_type"), "gguf")
        ids = {x.id for x in models}
        mid = f"{model_id}:{quant}" if quant != "gguf" and f"{model_id}:{quant}" not in ids else f"{model_id}/{stem}"
        models.append(Model(
            id=mid,
            path=str(f),
            size_gb=round(sum(p.stat().st_size for p in parts) / GB, 1),
            quant=quant,
            engines=["llamacpp"],
            context=meta.get(f"{arch}.context_length"),
            thinking=any(t in template for t in ("<think>", "enable_thinking", "reasoning_effort")),
            thinking_toggle="enable_thinking" in template,
            vision=mmproj is not None,
            model_type=arch,
            chat=bool(template),
            mmproj=str(mmproj) if mmproj else None,
        ))
    return models


def hf_cache() -> Path:
    if p := os.environ.get("HF_HUB_CACHE"):
        return Path(p)
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def _candidates(model_dirs: list[str]):
    """Yield (id, folder) for every folder that may hold a model or adapter."""
    for repo in sorted(hf_cache().glob("models--*")):
        snapshots = sorted((repo / "snapshots").glob("*"), key=lambda p: p.stat().st_mtime)
        repo_id = repo.name.removeprefix("models--").replace("--", "/")
        # Newest first, and `scan` keeps the first of each id. Older snapshots still matter: quantizations are
        # downloaded one at a time, so each may belong to a different revision of the repo.
        for snapshot in reversed(snapshots):
            yield repo_id, snapshot
            for folder in sorted({f.parent for f in snapshot.glob("*/**/*.gguf")}):
                yield f"{repo_id}/{folder.relative_to(snapshot)}", folder

    for base in model_dirs:
        root = Path(base).expanduser()
        if not root.is_dir():
            continue
        seen: set[Path] = set()
        for f in sorted(root.glob("**/*config.json")) + sorted(root.glob("**/*.gguf")):
            wanted = f.suffix == ".gguf" or f.name in ("config.json", "adapter_config.json")
            if wanted and len(f.relative_to(root).parts) <= 4 and f.parent not in seen:
                seen.add(f.parent)
                yield str(f.parent.relative_to(root)), f.parent


def scan(model_dirs: list[str]) -> tuple[dict[str, Model], dict[str, Adapter]]:
    models: dict[str, Model] = {}
    adapters: dict[str, Adapter] = {}
    for model_id, path in _candidates(model_dirs):
        try:
            items = _inspect(path, model_id)
        except Exception as e:  # one broken folder must not hide all the other models
            log.warning("skipping %s: %s", path, e)
            continue
        for item in items:
            target = models if isinstance(item, Model) else adapters
            if item.id not in target:
                target[item.id] = item
    return models, adapters
