"""What a Hugging Face repo offers, before downloading it: one variant per GGUF quantization, with its size."""

import glob
import shutil
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from .catalog import GB, gguf_quant, hf_cache, pick_mmproj, split_stem

FULL = "full"  # id of the variant with everything except the GGUF files


@dataclass
class Variant:
    id: str
    label: str
    gguf: bool
    size: int = 0  # bytes
    files: list[str] = field(default_factory=list)

    def public(self, budget_gb: float) -> dict:
        size_gb = self.size / GB
        return {"id": self.id, "label": self.label, "gguf": self.gguf, "size_gb": round(size_gb, 2),
                "fits": size_gb * 1.1 < budget_gb}


def variants(files: list[tuple[str, int]]) -> list[Variant]:
    """Group the files of a repo: split GGUF parts together, each with the mmproj the catalog would use."""
    sizes = dict(files)
    ggufs = [f for f in sorted(sizes) if f.endswith(".gguf") and "imatrix" not in f.lower()]
    projectors = [f for f in ggufs if PurePosixPath(f).name.lower().startswith("mmproj")]
    groups: dict[str, Variant] = {}
    for f in ggufs:
        if f in projectors:
            continue
        path = PurePosixPath(f)
        stem = split_stem(path.stem)[0]
        key = str(path.with_name(stem))
        groups.setdefault(key, Variant(key, gguf_quant(stem) or stem, True)).files.append(f)

    found = list(groups.values())
    labels = [v.label for v in found]
    for v in found:
        if labels.count(v.label) > 1:  # e.g. several models in one repo
            v.label = v.id
        folder = PurePosixPath(v.files[0]).parent
        if mmproj := pick_mmproj([p for p in projectors if PurePosixPath(p).parent == folder]):
            v.files.append(mmproj)

    others = [f for f in sizes if not f.endswith(".gguf")]
    if not found or any(f.endswith(".safetensors") for f in others):
        found.append(Variant(FULL, "Full repo" if not found else "Original weights", False, files=others))
    for v in found:
        v.size = sum(sizes[f] for f in v.files)
    return sorted(found, key=lambda v: v.size)


def lookup(repo: str) -> list[Variant]:
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, files_metadata=True, timeout=20)
    return variants([(s.rfilename, s.size or 0) for s in info.siblings or []])


def download(repo: str, variant: Variant | None) -> None:
    """`variant` None: the whole repo."""
    from huggingface_hub import snapshot_download

    # Names are matched as glob patterns: escape them so only these exact files are fetched.
    snapshot_download(repo, allow_patterns=[glob.escape(f) for f in variant.files] if variant else None)


def free_gb() -> float:
    path: Path = hf_cache()
    while not path.exists():
        path = path.parent
    return round(shutil.disk_usage(path).free / GB, 1)
