"""Background music: bundled/user library plus a pluggable generator (procedural synth by default)."""
import hashlib
import wave
from pathlib import Path
from typing import Protocol

import numpy as np

from app.config import MUSIC_LIBRARY_DIR
from app.core.ffmpeg_utils import run_ffmpeg
from app.core.models import Music

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
SR = 44100

# mood -> (bpm, chord progression as lists of MIDI notes, drums, wave brightness)
_C, _G, _AM, _F, _DM, _EM = [48, 55, 64], [43, 50, 59], [45, 52, 60], [41, 48, 57], [50, 57, 65], [52, 59, 67]
MOODS = {
    "calm": (66, [_AM, _F, _C, _G], False, 0.2),
    "upbeat": (118, [_C, _G, _AM, _F], True, 0.6),
    "energetic": (128, [_AM, _F, _C, _G], True, 0.8),
    "cinematic": (78, [_AM, _F, _DM, _EM], False, 0.35),
    "sad": (60, [_AM, _DM, _F, _EM], False, 0.15),
}
KEYWORDS = {
    "upbeat": ["upbeat", "happy", "fun", "pop", "cheerful", "bright", "playful"],
    "energetic": ["energetic", "fast", "action", "sport", "workout", "hype", "intense", "dance"],
    "cinematic": ["cinematic", "epic", "dramatic", "trailer", "inspiring", "documentary"],
    "sad": ["sad", "emotional", "melancholy", "nostalgic", "sentimental"],
    "calm": ["calm", "relax", "ambient", "peaceful", "chill", "soft", "gentle", "travel", "nature"],
}


def pick_mood(prompt: str) -> str:
    p = prompt.lower()
    for mood, words in KEYWORDS.items():
        if any(w in p for w in words):
            return mood
    return "calm"


def _midi(n: float) -> float:
    return 440.0 * 2 ** ((n - 69) / 12)


def synthesize_track(mood: str, dest: Path, bars: int = 16) -> Path:
    bpm, chords, drums, bright = MOODS.get(mood, MOODS["calm"])
    beat = 60.0 / bpm
    bar_len = 4 * beat
    n = int(bars * bar_len * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    rng = np.random.default_rng(7)
    for b in range(bars):
        chord = chords[b % len(chords)]
        s, e = int(b * bar_len * SR), int((b + 1) * bar_len * SR)
        tt = t[s:e] - t[s]
        env = np.minimum(1, tt / 0.4) * np.minimum(1, (bar_len - tt) / 0.3)
        pad = np.zeros_like(tt)
        for note in chord:
            f = _midi(note + 12)
            pad += np.sin(2 * np.pi * f * tt) + bright * 0.5 * np.sin(2 * np.pi * 2 * f * tt)
            pad += 0.6 * np.sin(2 * np.pi * f * 1.003 * tt)
        out[s:e] += 0.12 * pad * env / len(chord)
        out[s:e] += 0.25 * np.sin(2 * np.pi * _midi(chord[0] - 12) * tt) * env
        # arpeggio
        for k in range(8):
            ks, ke = int(k * beat / 2 * SR), int((k + 1) * beat / 2 * SR)
            if ke > len(tt):
                break
            note = chord[k % 3] + 24
            seg = tt[ks:ke] - tt[ks]
            out[s + ks : s + ke] += 0.08 * bright * np.sin(2 * np.pi * _midi(note) * seg) * np.exp(-seg * 6)
        if drums:
            for k in range(4):
                ks = int(k * beat * SR)
                seg = np.arange(int(0.2 * SR)) / SR
                kick = np.sin(2 * np.pi * (110 * np.exp(-seg * 18) + 40) * seg) * np.exp(-seg * 14)
                end = min(len(kick), len(tt) - ks)
                out[s + ks : s + ks + end] += 0.35 * kick[:end]
                hs = ks + int(beat / 2 * SR)
                hat = rng.standard_normal(int(0.05 * SR)) * np.exp(-np.arange(int(0.05 * SR)) / SR * 80)
                end = min(len(hat), len(tt) - hs)
                if end > 0:
                    out[s + hs : s + hs + end] += 0.06 * hat[:end]
    out /= max(1e-9, np.abs(out).max()) / 0.8
    pcm = (out * 32767).astype(np.int16)
    dest.parent.mkdir(parents=True, exist_ok=True)
    wav_path = dest.with_suffix(".wav")
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    if dest.suffix == ".wav":
        return wav_path
    run_ffmpeg(["-i", str(wav_path), "-c:a", "aac", "-b:a", "128k", str(dest)])
    wav_path.unlink(missing_ok=True)
    return dest


class MusicProvider(Protocol):
    def generate(self, prompt: str, out_dir: Path) -> Path: ...


class ProceduralProvider:
    """Local synth; swap in a MusicGen/Stable Audio provider by implementing MusicProvider."""

    def generate(self, prompt: str, out_dir: Path) -> Path:
        mood = pick_mood(prompt)
        key = hashlib.sha1(mood.encode()).hexdigest()[:6]
        dest = out_dir / f"gen_{mood}_{key}.m4a"
        return dest if dest.exists() else synthesize_track(mood, dest)


def list_library(extra_dirs: list[Path] | None = None) -> list[Path]:
    files: list[Path] = []
    for d in [MUSIC_LIBRARY_DIR, *(extra_dirs or [])]:
        if d.exists():
            files += [p for p in sorted(d.iterdir()) if p.suffix.lower() in AUDIO_EXTS]
    return files


def resolve_music(
    music: Music, out_dir: Path, extra_dirs: list[Path] | None = None, provider: MusicProvider | None = None
) -> Path | None:
    if music.source == "none":
        return None
    library = list_library(extra_dirs)
    if music.source == "library":
        for p in library:
            if p.name == music.track or p.stem == music.track:
                return p
        mood = pick_mood(f"{music.track} {music.prompt}")
        for p in library:
            if mood in p.stem.lower():
                return p
    return (provider or ProceduralProvider()).generate(music.prompt or music.track, out_dir)
