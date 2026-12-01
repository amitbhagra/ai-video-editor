"""High-level operations used by the UI: media preparation and rendering."""
import hashlib
from pathlib import Path
from typing import Callable

from app.core.models import EditPlan
from app.core.project import Project
from app.media import music as music_mod
from app.media import tts
from app.render.renderer import RenderInputs, render


def prepare_inputs(project: Project, plan: EditPlan) -> RenderInputs:
    inputs = RenderInputs(assets=project.assets_by_id(), work_dir=project.root / "work")
    script = plan.voiceover.script.strip()
    if script:
        inputs.voiceover_audio, inputs.voiceover_duration = tts.synthesize(script, project.audio, plan.voiceover.voice)
    inputs.music_audio = music_mod.resolve_music(plan.music, project.audio)
    return inputs


def render_plan(
    project: Project, plan: EditPlan, quality: str = "preview", on_progress: Callable[[float], None] | None = None
) -> Path:
    inputs = prepare_inputs(project, plan)
    digest = hashlib.sha1((plan.model_dump_json() + quality).encode()).hexdigest()[:10]
    out = project.renders / f"{quality}_{digest}.mp4"
    if out.exists():
        if on_progress:
            on_progress(1.0)
        return out
    render(plan, inputs, out, quality, on_progress)
    project.prune_renders(keep=out)
    return out
