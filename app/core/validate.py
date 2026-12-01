"""Validate and repair an EditPlan against the real assets."""
from app.core.models import Asset, EditPlan

MIN_CLIP = 0.3
MIN_PHOTO = 1.0


def validate_plan(plan: EditPlan, assets: dict[str, Asset]) -> list[str]:
    errors: list[str] = []
    if not plan.clips:
        errors.append("Plan has no clips.")
    for i, clip in enumerate(plan.clips):
        asset = assets.get(clip.asset_id)
        if asset is None:
            errors.append(f"clips[{i}]: unknown asset_id '{clip.asset_id}'. Valid ids: {sorted(assets)}")
            continue
        if clip.start >= clip.end:
            errors.append(f"clips[{i}]: start ({clip.start}) must be < end ({clip.end}).")
        if asset.duration and clip.end > asset.duration + 0.05:
            errors.append(f"clips[{i}]: end {clip.end} exceeds asset '{asset.id}' duration {asset.duration:.2f}s.")
        if clip.end - clip.start < MIN_CLIP:
            errors.append(f"clips[{i}]: clip shorter than {MIN_CLIP}s.")
        if asset.kind == "image" and clip.out_duration < MIN_PHOTO:
            errors.append(f"clips[{i}]: photo '{asset.id}' must stay on screen at least {MIN_PHOTO}s.")
    total = plan.timeline_duration()
    for i, ov in enumerate(plan.overlays):
        if ov.start >= ov.end:
            errors.append(f"overlays[{i}]: start must be < end.")
        elif total and ov.start >= total:
            errors.append(f"overlays[{i}]: starts after the timeline ends ({total:.2f}s).")
    if plan.music.source == "library" and not plan.music.track:
        errors.append("music.source is 'library' but music.track is empty.")
    return errors


def repair_plan(plan: EditPlan, assets: dict[str, Asset]) -> EditPlan:
    """Deterministic last-resort fixes: drop unknown clips, clamp ranges, fix overlays."""
    plan = plan.model_copy(deep=True)
    fixed = []
    for clip in plan.clips:
        asset = assets.get(clip.asset_id)
        if asset is None:
            continue
        if asset.kind == "image":
            length = min(max(clip.end - clip.start, MIN_PHOTO), asset.duration)
            clip.start, clip.end, clip.speed = 0.0, length, 1.0
        dur = asset.duration or clip.end
        clip.start = max(0.0, min(clip.start, max(dur - MIN_CLIP, 0.0)))
        clip.end = min(max(clip.end, clip.start + MIN_CLIP), dur) if dur else clip.end
        if clip.end - clip.start < MIN_CLIP:
            clip.start = max(0.0, clip.end - MIN_CLIP)
        if clip.end <= clip.start:
            continue
        fixed.append(clip)
    plan.clips = fixed
    if plan.clips:
        plan.clips[0].transition_in.type = "none"
    total = plan.timeline_duration()
    overlays = []
    for ov in plan.overlays:
        if total and ov.start < total:
            ov.end = min(max(ov.end, ov.start + 0.5), total)
            overlays.append(ov)
    plan.overlays = overlays
    if plan.music.source == "library" and not plan.music.track:
        plan.music.source = "generate"
    return plan
