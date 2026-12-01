"""Speech-to-text: OpenAI Whisper API or local faster-whisper (no key), selected by ASR_PROVIDER."""
from functools import lru_cache
from pathlib import Path

from app.config import LOCAL_WHISPER_MODEL, MODELS_DIR, WHISPER_MODEL, asr_provider
from app.core.models import TranscriptSegment

MAX_BYTES = 24 * 1024 * 1024


def transcribe(audio_path: Path, provider: str | None = None) -> list[TranscriptSegment]:
    provider = provider or asr_provider()
    if provider == "local":
        return _transcribe_local(audio_path)
    return _transcribe_openai(audio_path)


def _segments(raw) -> list[TranscriptSegment]:
    out = []
    for s in raw:
        get = (lambda k: s[k]) if isinstance(s, dict) else (lambda k: getattr(s, k))
        text = str(get("text")).strip()
        if text:
            out.append(TranscriptSegment(start=float(get("start")), end=float(get("end")), text=text))
    return out


def _transcribe_openai(audio_path: Path) -> list[TranscriptSegment]:
    from app.ai.client import get_openai_client

    client = get_openai_client()
    if client is None:
        raise RuntimeError("ASR_PROVIDER=openai needs OPENAI_API_KEY (or set ASR_PROVIDER=local).")
    if audio_path.stat().st_size > MAX_BYTES:
        raise ValueError("Audio too large for a single Whisper request (>24MB)")
    with open(audio_path, "rb") as f:
        resp = client.audio.transcriptions.create(
            model=WHISPER_MODEL, file=f, response_format="verbose_json", timestamp_granularities=["segment"]
        )
    return _segments(getattr(resp, "segments", None) or [])


@lru_cache(maxsize=1)
def _local_model():
    from faster_whisper import WhisperModel

    return WhisperModel(
        LOCAL_WHISPER_MODEL, device="auto", compute_type="int8", download_root=str(MODELS_DIR / "whisper")
    )


def _decode_pcm16k(audio_path: Path):
    """Decode with our ffmpeg (avoids faster-whisper's PyAV decoder, which breaks across PyAV versions)."""
    import subprocess

    import numpy as np

    from app.config import ffmpeg_path

    cmd = [ffmpeg_path(), "-v", "error", "-i", str(audio_path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def _transcribe_local(audio_path: Path) -> list[TranscriptSegment]:
    segments, _info = _local_model().transcribe(_decode_pcm16k(audio_path), vad_filter=True)
    return _segments(segments)
