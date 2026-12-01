"""Thin ffmpeg helpers (the bundled imageio-ffmpeg binary has no ffprobe, so we parse `ffmpeg -i`)."""
import re
import subprocess
from pathlib import Path

from app.config import ffmpeg_path
from app.core.models import Asset


class FFmpegError(RuntimeError):
    pass


def run_ffmpeg(args: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
    cmd = [ffmpeg_path(), "-hide_banner", "-y", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise FFmpegError(f"ffmpeg failed ({proc.returncode}): {' '.join(cmd[:12])} ...\n{proc.stderr[-2000:]}")
    return proc


def _parse_duration(text: str) -> float:
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if not m:
        return 0.0
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def media_duration(path: str | Path) -> float:
    proc = subprocess.run([ffmpeg_path(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    return _parse_duration(proc.stderr)


def _parse_capture_metadata(text: str) -> dict:
    """Phone videos carry creation_time and an ISO 6709 location like +35.0116+135.7681/."""
    meta: dict = {}
    m = re.search(r"creation_time\s*:\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", text)
    if m:
        meta["taken_at"] = m.group(1)
    loc = re.search(r"location(?:\.ISO6709)?\s*:\s*([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)", text)
    if loc:
        meta["lat"], meta["lon"] = float(loc.group(1)), float(loc.group(2))
    return meta


def probe(path: str | Path, asset_id: str, role: str = "footage") -> Asset:
    path = Path(path)
    proc = subprocess.run([ffmpeg_path(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    text = proc.stderr
    if "Invalid data" in text or "Duration" not in text:
        raise FFmpegError(f"Cannot read media file {path.name}: {text[-300:]}")
    width = height = 0
    fps = 0.0
    vm = re.search(r"Stream #\S+.*?Video:.*?(\d{2,5})x(\d{2,5})", text)
    if vm:
        width, height = int(vm.group(1)), int(vm.group(2))
    fm = re.search(r"(\d+(?:\.\d+)?)\s*fps", text)
    if fm:
        fps = float(fm.group(1))
    return Asset(
        id=asset_id,
        filename=path.name,
        path=str(path),
        role=role,
        duration=_parse_duration(text),
        width=width,
        height=height,
        fps=fps,
        has_audio=bool(re.search(r"Stream #\S+.*?Audio:", text)),
        **_parse_capture_metadata(text),
    )
