"""Scene detection, keyframes and audio extraction using ffmpeg only."""
import re
import subprocess
from pathlib import Path

from app.config import ffmpeg_path
from app.core.ffmpeg_utils import run_ffmpeg
from app.core.models import SceneInfo
from app.core.photos import is_image, save_preview

MIN_SCENE = 1.0
MAX_SCENE = 12.0  # long uninterrupted shots are split so the planner has finer trim points


def detect_cuts(path: str, threshold: float = 0.35) -> list[float]:
    proc = subprocess.run(
        [ffmpeg_path(), "-hide_banner", "-i", path, "-vf", f"select='gt(scene,{threshold})',showinfo", "-an", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    return [float(m) for m in re.findall(r"pts_time:(\d+(?:\.\d+)?)", proc.stderr)]


def build_scenes(cuts: list[float], duration: float) -> list[SceneInfo]:
    points = [0.0]
    for c in sorted(cuts):
        if c - points[-1] >= MIN_SCENE and duration - c >= MIN_SCENE:
            points.append(c)
    points.append(duration)
    bounds: list[tuple[float, float]] = []
    for s, e in zip(points, points[1:]):
        n = max(1, round((e - s) / MAX_SCENE + 0.49)) if e - s > MAX_SCENE else 1
        step = (e - s) / n
        bounds += [(s + k * step, s + (k + 1) * step) for k in range(n)]
    return [SceneInfo(index=i, start=round(s, 3), end=round(e, 3)) for i, (s, e) in enumerate(bounds)]


def extract_keyframe(video: str, t: float, dest: Path, width: int = 512) -> Path:
    run_ffmpeg(["-ss", f"{t:.3f}", "-i", video, "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "4", str(dest)])
    return dest


def extract_thumbnail(path: str, dest: Path, t: float = 0.5) -> Path:
    if not dest.exists():
        if is_image(path):
            save_preview(path, dest, 320)
        else:
            extract_keyframe(path, t, dest, 320)
    return dest


def extract_audio_for_asr(video: str, dest: Path) -> Path:
    run_ffmpeg(["-i", video, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", str(dest)])
    return dest
