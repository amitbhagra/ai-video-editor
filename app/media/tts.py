"""Voiceover generation (OpenAI TTS, edge-tts or local Piper) with caching and chunking for long scripts."""
import asyncio
import hashlib
import re
import wave
from functools import lru_cache
from pathlib import Path

from app.config import EDGE_TTS_VOICE, MODELS_DIR, PIPER_VOICE, TTS_MODEL, TTS_VOICE, tts_provider
from app.core.ffmpeg_utils import media_duration, run_ffmpeg

MAX_CHARS = 3500

VOICES = {
    "openai": ["alloy", "echo", "fable", "onyx", "nova", "shimmer"],
    "edge": [
        "en-US-AriaNeural", "en-US-GuyNeural", "en-US-JennyNeural", "en-US-AndrewNeural",
        "en-US-EmmaNeural", "en-GB-SoniaNeural", "en-GB-RyanNeural", "en-AU-NatashaNeural",
    ],
    "piper": ["en_US-lessac-medium", "en_US-amy-medium", "en_US-ryan-high", "en_GB-alan-medium"],
}
DEFAULT_VOICE = {"openai": TTS_VOICE, "edge": EDGE_TTS_VOICE, "piper": PIPER_VOICE}
VOICE_PATTERN = {
    "openai": re.compile(r"^[a-z]+$"),
    "edge": re.compile(r"^[a-z]{2,3}-[A-Za-z]{2,4}(-[A-Za-z]+)?-\w+Neural$"),
    "piper": re.compile(r"^[a-z]{2,3}_[A-Z]{2}-[\w]+-(x_low|low|medium|high)$"),
}


def available_voices(provider: str | None = None) -> list[str]:
    provider = provider or tts_provider()
    voices = list(VOICES[provider])
    default = DEFAULT_VOICE[provider]
    return [default, *[v for v in voices if v != default]]


def resolve_voice(voice: str | None, provider: str) -> str:
    """Keep the voice if it's valid for this backend (plans may carry another backend's voice name)."""
    if voice and VOICE_PATTERN[provider].match(voice):
        return voice
    return DEFAULT_VOICE[provider]


def chunk_script(script: str, limit: int = MAX_CHARS) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", script.strip())
    chunks, cur = [], ""
    for s in sentences:
        while len(s) > limit:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(s[:limit])
            s = s[limit:]
        if len(cur) + len(s) + 1 > limit and cur:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def _openai_chunk(text: str, voice: str, dest: Path) -> Path:
    from app.ai.client import get_openai_client

    client = get_openai_client()
    if client is None:
        raise RuntimeError("TTS_PROVIDER=openai needs OPENAI_API_KEY (or set TTS_PROVIDER=edge or piper).")
    dest = dest.with_suffix(".mp3")
    with client.audio.speech.with_streaming_response.create(
        model=TTS_MODEL, voice=voice, input=text, response_format="mp3"
    ) as resp:
        resp.stream_to_file(dest)
    return dest


def _edge_chunk(text: str, voice: str, dest: Path) -> Path:
    import edge_tts

    dest = dest.with_suffix(".mp3")
    asyncio.run(edge_tts.Communicate(text, voice).save(str(dest)))
    return dest


@lru_cache(maxsize=4)
def _piper_voice(name: str):
    from piper import PiperVoice
    from piper.download_voices import download_voice

    voice_dir = MODELS_DIR / "piper"
    model = voice_dir / f"{name}.onnx"
    if not model.exists():
        voice_dir.mkdir(parents=True, exist_ok=True)
        download_voice(name, voice_dir)
    return PiperVoice.load(model)


def _piper_chunk(text: str, voice: str, dest: Path) -> Path:
    dest = dest.with_suffix(".wav")
    with wave.open(str(dest), "wb") as wav:
        _piper_voice(voice).synthesize_wav(text, wav)
    return dest


SYNTHESIZERS = {"openai": _openai_chunk, "edge": _edge_chunk, "piper": _piper_chunk}


def synthesize(script: str, out_dir: Path, voice: str | None = None, provider: str | None = None) -> tuple[Path, float]:
    """Returns (mp3 path, duration seconds). Cached by (provider, model, voice, script)."""
    provider = provider or tts_provider()
    voice = resolve_voice(voice, provider)
    model = TTS_MODEL if provider == "openai" else ""
    key = hashlib.sha1(f"{provider}|{model}|{voice}|{script}".encode()).hexdigest()[:12]
    final = out_dir / f"vo_{key}.mp3"
    if final.exists():
        return final, media_duration(final)
    out_dir.mkdir(parents=True, exist_ok=True)
    synth = SYNTHESIZERS[provider]
    parts = [synth(chunk, voice, out_dir / f"vo_{key}_{i}") for i, chunk in enumerate(chunk_script(script))]
    if len(parts) == 1 and parts[0].suffix == ".mp3":
        parts[0].rename(final)
    else:
        args = []
        for p in parts:
            args += ["-i", str(p)]
        run_ffmpeg([*args, "-filter_complex", f"concat=n={len(parts)}:v=0:a=1[a]", "-map", "[a]", str(final)])
        for p in parts:
            p.unlink(missing_ok=True)
    return final, media_duration(final)
