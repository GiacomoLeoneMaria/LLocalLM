"""Read the metadata header of a GGUF file (architecture, context, chat template) without extra dependencies."""

import struct
from functools import lru_cache
from pathlib import Path

# GGUF value types -> struct format for the fixed-size ones.
_FIXED = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9
MAX_STRING = 16 * 1024**2  # far above any real key or chat template
WANTED = ("general.architecture", "general.name", "general.file_type", "tokenizer.chat_template")


class _Reader:
    def __init__(self, f):
        self.f = f

    def unpack(self, fmt: str):
        size = struct.calcsize("<" + fmt)
        data = self.f.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF")
        return struct.unpack("<" + fmt, data)[0]

    def string(self) -> str:
        size = self.unpack("Q")
        if size > MAX_STRING:
            raise ValueError("GGUF string too long")
        return self.f.read(size).decode(errors="replace")

    def skip_string(self) -> None:
        self.f.seek(self.unpack("Q"), 1)

    def value(self, vtype: int, keep: bool):
        if vtype in _FIXED:
            return self.unpack(_FIXED[vtype])
        if vtype == _STRING:
            if keep:
                return self.string()
            self.skip_string()
            return None
        if vtype == _ARRAY:  # arrays (token lists, merges) are never needed: skip them fast
            etype, count = self.unpack("I"), self.unpack("Q")
            if etype in _FIXED:
                self.f.seek(struct.calcsize("<" + _FIXED[etype]) * count, 1)
            else:
                for _ in range(count):
                    self.value(etype, keep=False)
            return None
        raise ValueError(f"unknown GGUF type: {vtype}")


@lru_cache(maxsize=256)
def _read(path: str, _size: int, _mtime: float) -> dict:
    with open(path, "rb") as f:
        r = _Reader(f)
        if f.read(4) != b"GGUF" or r.unpack("I") < 2:
            return {}
        r.unpack("Q")  # tensor count
        meta: dict = {}
        for _ in range(r.unpack("Q")):
            key = r.string()
            keep = key in WANTED or key.endswith(".context_length")
            value = r.value(r.unpack("I"), keep)
            if keep:
                meta[key] = value
        return meta


def metadata(path: Path) -> dict:
    """The few header keys LLocaLM uses; {} if the file is not a readable GGUF."""
    try:
        st = path.stat()
        return _read(str(path), st.st_size, st.st_mtime)
    except (OSError, ValueError, OverflowError, struct.error):
        return {}
