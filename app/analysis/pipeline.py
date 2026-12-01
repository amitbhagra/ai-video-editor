"""Per-asset analysis orchestration with on-disk caching. AI steps degrade gracefully without an API key."""
import logging
from typing import Callable

from app.analysis import media_tools
from app.analysis.geo import reverse_geocode
from app.analysis.transcribe import transcribe
from app.analysis.vision import describe_scenes
from app.core.models import AnalysisResult, Asset, SceneInfo
from app.core.project import Project

log = logging.getLogger(__name__)


def capture_context(asset: Asset) -> str:
    parts = []
    if asset.taken_at:
        parts.append(f"taken {asset.taken_at.replace('T', ' ')[:16]}")
    if asset.place:
        parts.append(f"at {asset.place}")
    elif asset.lat is not None and asset.lon is not None:
        parts.append(f"GPS {asset.lat:.4f},{asset.lon:.4f}")
    return ", ".join(parts)


def analyze_asset(
    project: Project,
    asset: Asset,
    client=None,
    force: bool = False,
    on_step: Callable[[str], None] | None = None,
    geocode: bool = True,
) -> AnalysisResult:
    cached = project.load_analysis(asset.id)
    if cached and not force and (cached.used_ai or client is None):
        return cached
    step = on_step or (lambda _m: None)

    if geocode and asset.lat is not None and asset.lon is not None and not asset.place:
        step(f"{asset.filename}: looking up place name")
        asset.place = reverse_geocode(asset.lat, asset.lon)
        if asset.place:
            project.save_asset(asset)

    if asset.kind == "image":
        dest = project.cache / f"{asset.id}_scene0.jpg"
        media_tools.save_preview(asset.path, dest, 768)
        scenes = [SceneInfo(index=0, start=0.0, end=asset.duration, keyframe=str(dest))]
    else:
        step(f"{asset.filename}: detecting scenes")
        cuts = media_tools.detect_cuts(asset.path)
        scenes = media_tools.build_scenes(cuts, asset.duration)
        step(f"{asset.filename}: extracting keyframes")
        for s in scenes:
            dest = project.cache / f"{asset.id}_scene{s.index}.jpg"
            media_tools.extract_keyframe(asset.path, (s.start + s.end) / 2, dest)
            s.keyframe = str(dest)

    result = AnalysisResult(asset_id=asset.id, scenes=scenes)
    if client is not None:
        if asset.has_audio and asset.kind == "video":
            step(f"{asset.filename}: transcribing audio")
            try:
                audio = media_tools.extract_audio_for_asr(asset.path, project.cache / f"{asset.id}_asr.mp3")
                try:
                    result.transcript = transcribe(audio)
                finally:
                    audio.unlink(missing_ok=True)
            except Exception as e:
                log.warning("Transcription failed for %s: %s", asset.filename, e)
        step(f"{asset.filename}: understanding {'photo' if asset.kind == 'image' else 'scenes'} with vision model")
        try:
            text = " ".join(t.text for t in result.transcript)
            result.summary, result.scenes = describe_scenes(client, asset.filename, scenes, text, capture_context(asset))
            result.used_ai = True
        except Exception as e:
            log.warning("Vision analysis failed for %s: %s", asset.filename, e)
    project.save_analysis(result)
    return result


def analyze_all(
    project: Project, client=None, force: bool = False, on_step=None, geocode: bool = True
) -> dict[str, AnalysisResult]:
    return {a.id: analyze_asset(project, a, client, force, on_step, geocode) for a in project.list_assets()}
