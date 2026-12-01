import os
import shutil
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("VIDEO_EDITOR_DATA", ROOT / "data")).resolve()
MUSIC_LIBRARY_DIR = ROOT / "assets" / "music"

LLM_MODEL = os.getenv("OPENAI_LLM_MODEL", "gpt-4o")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
TTS_MODEL = os.getenv("OPENAI_TTS_MODEL", "tts-1")
TTS_VOICE = os.getenv("OPENAI_TTS_VOICE", "alloy")
WHISPER_MODEL = os.getenv("OPENAI_WHISPER_MODEL", "whisper-1")

LOCAL_WHISPER_MODEL = os.getenv("LOCAL_WHISPER_MODEL", "small")
EDGE_TTS_VOICE = os.getenv("EDGE_TTS_VOICE", "en-US-AriaNeural")
PIPER_VOICE = os.getenv("PIPER_VOICE", "en_US-lessac-medium")
MODELS_DIR = Path(os.getenv("VIDEO_EDITOR_MODELS", ROOT / "models")).resolve()
GEOCODER = os.getenv("GEOCODER", "nominatim").strip().lower()  # nominatim | off

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def openai_api_key() -> str | None:
    return os.getenv("OPENAI_API_KEY") or None


def anthropic_api_key() -> str | None:
    return os.getenv("ANTHROPIC_API_KEY") or None


def _choice(var: str, allowed: tuple[str, ...], default: str) -> str:
    value = (os.getenv(var) or "auto").strip().lower()
    if value == "auto":
        return default
    if value not in allowed:
        raise ValueError(f"{var} must be one of auto, {', '.join(allowed)} (got {value!r})")
    return value


def llm_provider() -> str | None:
    """'anthropic' | 'openai' | None. AI_PROVIDER=auto prefers Claude when ANTHROPIC_API_KEY is set."""
    default = "anthropic" if anthropic_api_key() else "openai" if openai_api_key() else "none"
    choice = _choice("AI_PROVIDER", ("anthropic", "openai", "none"), default)
    if choice == "anthropic" and not anthropic_api_key():
        return None
    if choice == "openai" and not openai_api_key():
        return None
    return None if choice == "none" else choice


def asr_provider() -> str:
    """'openai' (Whisper API) or 'local' (faster-whisper). Auto: local when the LLM isn't OpenAI."""
    default = "openai" if llm_provider() == "openai" else "local"
    return _choice("ASR_PROVIDER", ("openai", "local"), default)


def tts_provider() -> str:
    """'openai' | 'edge' (edge-tts, no key) | 'piper' (fully offline). Auto: edge when the LLM isn't OpenAI."""
    default = "openai" if llm_provider() == "openai" else "edge"
    return _choice("TTS_PROVIDER", ("openai", "edge", "piper"), default)


@lru_cache(maxsize=1)
def ffmpeg_path() -> str:
    env = os.getenv("FFMPEG_PATH")
    if env:
        return env
    system = shutil.which("ffmpeg")
    if system:
        return system
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def font_path() -> str | None:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return None
