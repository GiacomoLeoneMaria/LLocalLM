"""Text to speech with Libra-TTS, in process: MLX on Apple Silicon, CUDA on NVIDIA, ONNX on CPU.

The model (~1 GB) is downloaded and loaded on first use, then kept in memory."""

import asyncio
import io
import re

REPO = "Ekam/Libra-TTS"
VOICES = ["nina", "sofia", "aliya", "maya", "omar", "jon", "bob", "sam"]
STYLES = ["warm", "cheerful", "excited", "sad", "frightened", "calm", "serious", "wry", "tender", "whispering",
          "dramatic", "documentary"]
LANGUAGES = ["en", "it", "es", "fr", "de", "pt", "ru", "zh", "ja", "ko", "ar", "hi", "pa", "bn", "ur", "id"]
PACES = ["slow", "fast"]
MAX_CHARS = 20_000


def speakable(markdown: str) -> str:
    """Chat answers are Markdown: drop code blocks, tables and markup that would be read aloud as symbols."""
    text = re.sub(r"```.*?```", " ", markdown, flags=re.DOTALL)
    text = re.sub(r"^\s*\|.*\|\s*$", " ", text, flags=re.MULTILINE)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^\s{0,3}(#{1,6}|>|[-*+]|\d+\.)\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_`~#]+", "", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


class Speech:
    def __init__(self):
        self.state = "idle"  # idle | loading | ready | error
        self.error: str | None = None
        self._tts = None
        self._lock = asyncio.Lock()  # one synthesis at a time: the model is not thread safe

    def status(self) -> dict:
        backend = self._tts.backend_name if self._tts else None
        return {"state": self.state, "error": self.error, "backend": backend, "voices": VOICES,
                "styles": STYLES, "languages": LANGUAGES, "paces": PACES}

    async def _load(self):
        if self._tts:
            return self._tts
        self.state, self.error = "loading", None
        try:
            from libra_tts import LibraTTS
            self._tts = await asyncio.to_thread(LibraTTS, REPO)
        except Exception as e:
            self.state, self.error = "error", str(e) or type(e).__name__
            raise
        self.state = "ready"
        return self._tts

    async def synthesize(self, text: str, voice: str | None = None, lang: str = "auto", style: str | None = None,
                         pace: str | None = None) -> bytes:
        """WAV bytes (24 kHz, 16 bit mono)."""
        import soundfile as sf

        async with self._lock:
            tts = await self._load()
            audio = await asyncio.to_thread(tts.synthesize, text[:MAX_CHARS], voice=voice, lang=lang,
                                            style=style, pace=pace if style else None)
        buf = io.BytesIO()
        sf.write(buf, audio, tts.sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()
