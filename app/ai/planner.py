"""LLM planning and natural-language editing. Both produce a validated EditPlan."""
import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from app.ai.client import chat_json
from app.ai.templates import DEFAULT_CTA, template_guide
from app.analysis.geo import trip_day
from app.core.models import AnalysisResult, Asset, Clip, EditPlan, Music, TextOverlay, Transition, Voiceover
from app.core.validate import repair_plan, validate_plan

MAX_REPAIR_ROUNDS = 2
WORDS_PER_SECOND = 2.5
PHOTO_SECONDS = 3.0

SYSTEM_PROMPT = """You are an expert video editor AI. You output ONLY a JSON edit plan for a deterministic renderer.

Rules:
- Clip start/end are SOURCE seconds within the referenced asset (0 <= start < end <= asset duration). Only use asset ids provided.
- Photos (kind=photo): start=0 and end = seconds on screen (about 1.5-4s; longer only for fact cards). Photos get a
  gentle camera move: set motion (zoom_in, zoom_out, pan_left, pan_right, pan_up, pan_down, none) or leave "auto".
- fit controls aspect-ratio mismatch: "blur" (blurred fill, best for reels), "crop" (fill the frame), "pad", or "auto".
- Assets are listed in capture order with date, trip day and place when known; follow the real trip chronology unless the
  brief asks otherwise.
- Prefer high-quality, relevant scenes; cut dead air, shaky or low-quality segments. Use 'broll' assets as cutaways/fillers, not as the backbone.
- clips[0].transition_in.type must be "none". Use transitions sparingly and consistently (fade/dissolve for mood changes, "none" for same-scene cuts).
- Effects available: grayscale, sepia, brightness, contrast, saturation, blur, vignette, zoom_in, mirror. Use them only when they serve the brief.
- overlays use TIMELINE seconds (the final video timeline), not source seconds. Overlay style:
  "title" = short punchy hook/heading (<= 6 words), "location" = place tag (e.g. "Fushimi Inari, Kyoto"),
  "fact" = one informative sentence (<= 20 words), "caption" = subtitle. Do not overlap overlays at the same position.
- Informative reels: start with a hook title in the first 2 seconds, add a location overlay when the place changes, and
  use fact cards only for well-established facts about clearly identified places. Never invent prices, opening hours,
  dates or statistics; if unsure, describe what is visible instead.
- voiceover.script: natural narration, about 2.5 words per second of the final timeline at most; leave empty if not wanted.
- music: source "library" with an exact track filename from the available list, or "generate" with a short mood prompt, or "none".
- Keep the total duration close to the requested target when one is given.
- Respond with a single JSON object matching the schema. No prose."""


@dataclass
class Brief:
    goal: str = ""
    target_duration: float | None = None
    tone: str = ""
    aspect_ratio: str = "9:16"
    template: str = "free"
    voiceover: bool = True
    music: bool = True
    extra: dict = field(default_factory=dict)


def chronological(assets) -> list[Asset]:
    """Capture-time order; assets without a timestamp keep upload order after dated ones."""
    items = list(assets)
    dated = sorted((a for a in items if a.taken_at), key=lambda a: a.taken_at)
    return dated + [a for a in items if not a.taken_at]


def describe_context(assets: dict[str, Asset], analyses: dict[str, AnalysisResult], music_tracks: list[str]) -> str:
    lines = []
    ordered = chronological(assets.values())
    first = next((a.taken_at for a in ordered if a.taken_at), None)
    for a in ordered:
        if a.kind == "image":
            head = f"ASSET {a.id} kind=photo file={a.filename} role={a.role} max_on_screen={a.duration:.0f}s {a.width}x{a.height}"
        else:
            head = (
                f"ASSET {a.id} kind=video file={a.filename} role={a.role} duration={a.duration:.2f}s "
                f"{a.width}x{a.height} audio={a.has_audio}"
            )
        day = trip_day(a.taken_at, first)
        meta = [f"taken={a.taken_at[:16]}" if a.taken_at else "", f"day={day}" if day else "", f'place="{a.place}"' if a.place else ""]
        lines.append(" ".join([head, *[m for m in meta if m]]))
        an = analyses.get(a.id)
        if not an:
            continue
        if an.summary:
            lines.append(f"  summary: {an.summary}")
        for s in an.scenes:
            q = f" quality={s.quality:.0f}" if s.quality is not None else ""
            lines.append(f"  scene {s.index} [{s.start:.1f}-{s.end:.1f}]{q} {s.caption} tags={','.join(s.tags)}")
        if an.transcript:
            speech = " | ".join(f"[{t.start:.1f}-{t.end:.1f}] {t.text}" for t in an.transcript[:25])
            lines.append(f"  transcript: {speech}")
    lines.append(f"MUSIC LIBRARY: {music_tracks or '(empty)'}")
    return "\n".join(lines)


def _plan_schema() -> str:
    return json.dumps(EditPlan.model_json_schema(), separators=(",", ":"))


def _generate_valid(client, messages: list[dict], extract, assets: dict[str, Asset]) -> tuple[EditPlan, dict]:
    """Call the LLM, validate, and feed errors back for up to MAX_REPAIR_ROUNDS. Falls back to deterministic repair."""
    last_plan: EditPlan | None = None
    data: dict = {}
    for round_no in range(MAX_REPAIR_ROUNDS + 1):
        data = chat_json(client, messages)
        try:
            plan = EditPlan.model_validate(extract(data))
        except (ValidationError, KeyError, TypeError) as e:
            errors = [f"Schema error: {str(e)[:800]}"]
            plan = None
        else:
            errors = validate_plan(plan, assets)
            last_plan = plan
        if not errors:
            return plan, data
        if round_no == MAX_REPAIR_ROUNDS:
            break
        messages = messages + [
            {"role": "assistant", "content": json.dumps(data)},
            {"role": "user", "content": "The plan is invalid. Fix these problems and return the full corrected JSON:\n- " + "\n- ".join(errors)},
        ]
    if last_plan is None:
        raise ValueError("The AI could not produce a valid plan. Try rephrasing.")
    return repair_plan(last_plan, assets), data


def heuristic_plan(assets: dict[str, Asset], analyses: dict[str, AnalysisResult], brief: Brief) -> EditPlan:
    """No-LLM fallback: best scenes of footage in upload order, dissolves, fades, generated music."""
    footage = chronological([a for a in assets.values() if a.role == "footage"] or list(assets.values()))
    budget = brief.target_duration or sum(min(a.duration, PHOTO_SECONDS if a.kind == "image" else 8.0) for a in footage)
    per_asset = budget / max(1, len(footage))
    clips: list[Clip] = []
    for a in footage:
        an = analyses.get(a.id)
        scenes = sorted(an.scenes, key=lambda s: -(s.quality if s.quality is not None else 5)) if an and an.scenes else []
        remaining = per_asset
        chosen: list[tuple[float, float]] = []
        for s in scenes:
            if remaining < 0.5:
                break
            d = min(s.end - s.start, remaining)
            chosen.append((s.start, s.start + d))
            remaining -= d
        if a.kind == "image":
            chosen = [(0.0, max(1.0, min(a.duration, per_asset)))]
        if not chosen:
            chosen = [(0.0, min(a.duration, per_asset))]
        for s, e in sorted(chosen):
            if e - s >= 0.5:
                clips.append(Clip(asset_id=a.id, start=s, end=e))
    for i, c in enumerate(clips):
        c.transition_in = Transition(type="none" if i == 0 else "dissolve", duration=0.5)
    plan = EditPlan(
        title=brief.goal[:60] or "Auto edit",
        aspect_ratio=brief.aspect_ratio if brief.aspect_ratio in ("16:9", "9:16", "1:1") else "9:16",
        clips=clips,
        fade_in=0.5,
        fade_out=1.0,
        voiceover=Voiceover(),
        music=Music(source="generate", prompt=brief.tone or "calm uplifting") if brief.music else Music(),
    )
    plan.overlays = _location_overlays(plan, assets)
    if brief.template != "free" and plan.clips:
        end = plan.timeline_duration()
        plan.overlays.append(TextOverlay(text=DEFAULT_CTA, start=max(0.0, end - 2.5), end=end, position="center", style="title"))
    return plan


def _location_overlays(plan: EditPlan, assets: dict[str, Asset]) -> list[TextOverlay]:
    """Place tag whenever the location changes between consecutive clips."""
    overlays, last = [], None
    starts = plan.clip_starts()
    for clip, start in zip(plan.clips, starts):
        place = assets[clip.asset_id].place
        if place and place != last:
            short = ", ".join(place.split(", ")[:2])
            overlays.append(
                TextOverlay(text=short, start=start, end=start + min(2.5, clip.out_duration), position="top", style="location")
            )
        last = place or last
    return overlays


def create_plan(client, assets, analyses, brief: Brief, music_tracks: list[str]) -> EditPlan:
    if client is None:
        plan = heuristic_plan(assets, analyses, brief)
        return repair_plan(plan, assets)
    user = (
        f"Creative brief: {brief.goal or 'Make the best short video from this footage.'}\n"
        f"Target duration: {brief.target_duration or 'your choice (concise)'} seconds\n"
        f"Tone/style: {brief.tone or 'your choice'}\n"
        f"Aspect ratio: {brief.aspect_ratio}\n"
        f"Reel template: {template_guide(brief.template)}\n"
        f"Voiceover narration: {'yes, write a script' if brief.voiceover else 'no (leave script empty)'}\n"
        f"Background music: {'yes' if brief.music else 'no (source none)'}\n\n"
        f"{describe_context(assets, analyses, music_tracks)}\n\nJSON schema:\n{_plan_schema()}"
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    plan, _ = _generate_valid(client, messages, lambda d: d.get("plan", d), assets)
    return plan


def apply_instruction(
    client, plan: EditPlan, instruction: str, assets, analyses, music_tracks: list[str]
) -> tuple[EditPlan, str]:
    """Natural-language edit: returns (new plan, human-readable summary of what changed)."""
    if client is None:
        raise RuntimeError("Natural-language editing needs ANTHROPIC_API_KEY or OPENAI_API_KEY.")
    user = (
        f"Current plan:\n{plan.model_dump_json()}\n\n"
        f"User instruction: {instruction}\n\n"
        "Apply the instruction with the smallest sensible change; keep everything else as-is. "
        'Return JSON: {"summary": "one or two sentences on what you changed", "plan": <full updated plan>}\n\n'
        f"{describe_context(assets, analyses, music_tracks)}\n\nPlan JSON schema:\n{_plan_schema()}"
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    new_plan, data = _generate_valid(client, messages, lambda d: d["plan"], assets)
    return new_plan, str(data.get("summary", "Plan updated."))
