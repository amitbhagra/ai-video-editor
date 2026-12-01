"""Deterministic EditPlan -> ffmpeg renderer."""
import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.config import ffmpeg_path, font_path
from app.core.ffmpeg_utils import FFmpegError
from app.core.models import RESOLUTIONS, Asset, Clip, EditPlan, effective_transition

AUDIO_FMT = "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"


@dataclass
class RenderInputs:
    assets: dict[str, Asset]
    voiceover_audio: Path | None = None
    music_audio: Path | None = None
    voiceover_duration: float = 0.0
    work_dir: Path = field(default_factory=lambda: Path("."))


QUALITY = {
    "preview": {"scale": 1 / 3, "preset": "ultrafast", "crf": "30"},
    "final": {"scale": 1.0, "preset": "medium", "crf": "20"},
}


def _even(n: float) -> int:
    return max(2, int(n) // 2 * 2)


def output_size(plan: EditPlan, quality: str) -> tuple[int, int]:
    w, h = RESOLUTIONS[plan.aspect_ratio]
    s = QUALITY[quality]["scale"]
    return _even(w * s), _even(h * s)


def _atempo_chain(speed: float) -> str:
    parts = []
    while speed > 2.0:
        parts.append("atempo=2.0")
        speed /= 2.0
    while speed < 0.5:
        parts.append("atempo=0.5")
        speed /= 0.5
    parts.append(f"atempo={speed:.4f}")
    return ",".join(parts)


def _effect_filters(clip: Clip, w: int, h: int, fps: int) -> list[str]:
    out = []
    for e in clip.effects:
        a = e.amount
        if e.name == "grayscale":
            out.append("hue=s=0")
        elif e.name == "sepia":
            out.append("colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131:0")
        elif e.name == "brightness":
            out.append(f"eq=brightness={max(-1, min(1, a)) * 0.3:.3f}")
        elif e.name == "contrast":
            out.append(f"eq=contrast={1 + max(-1, min(1, a)) * 0.5:.3f}")
        elif e.name == "saturation":
            out.append(f"eq=saturation={max(0.0, 1 + max(-1, min(1, a))):.3f}")
        elif e.name == "blur":
            out.append(f"boxblur={max(1, int(abs(a) * 10))}:1")
        elif e.name == "vignette":
            out.append("vignette=angle=PI/4")
        elif e.name == "mirror":
            out.append("hflip")
        elif e.name == "zoom_in":
            frames = max(1, int(clip.out_duration * fps))
            gain = 0.3 * max(0.1, min(1.0, abs(a)))
            out.append(
                f"zoompan=z='min(1+{gain:.3f}*on/{frames},{1 + gain:.3f})':"
                f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={w}x{h}:fps={fps}"
            )
    return out


AUTO_MOTIONS = ["zoom_in", "pan_right", "zoom_out", "pan_left", "pan_up", "zoom_in", "pan_down", "zoom_out"]
MOTION_GAIN = 0.15  # how far photos zoom/pan over their duration


def resolve_motion(clip: Clip, index: int) -> str:
    return AUTO_MOTIONS[index % len(AUTO_MOTIONS)] if clip.motion == "auto" else clip.motion


def resolve_fit(clip: Clip, asset: Asset) -> str:
    return ("blur" if asset.kind == "image" else "pad") if clip.fit == "auto" else clip.fit


def _fit_graph(src: str, dst: str, fit: str, w: int, h: int, tag: str) -> list[str]:
    """Filter statements scaling `src` into a w x h frame labelled `dst`."""
    if fit == "crop":
        return [f"[{src}]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}[{dst}]"]
    if fit == "pad":
        return [f"[{src}]scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black[{dst}]"]
    bw, bh = _even(w / 8), _even(h / 8)
    return [
        f"[{src}]split[bg{tag}][fg{tag}]",
        f"[bg{tag}]scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},boxblur=6:2,"
        f"eq=brightness=-0.08,scale={w}:{h}[bgb{tag}]",
        f"[fg{tag}]scale={w}:{h}:force_original_aspect_ratio=decrease[fgs{tag}]",
        f"[bgb{tag}][fgs{tag}]overlay=(W-w)/2:(H-h)/2[{dst}]",
    ]


def _motion_filter(motion: str, frames: int, w: int, h: int, fps: int) -> str:
    """Ken Burns via zoompan over a single still frame (input pre-scaled 2x to avoid jitter)."""
    last = max(1, frames - 1)
    p = f"(on/{last})"
    g = MOTION_GAIN
    cx, cy = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    z, x, y = f"{1 + g:.3f}", cx, cy
    if motion == "none":
        z = "1"
    elif motion == "zoom_in":
        z = f"1+{g}*{p}"
    elif motion == "zoom_out":
        z = f"{1 + g:.3f}-{g}*{p}"
    elif motion == "pan_right":
        x = f"(iw-iw/zoom)*{p}"
    elif motion == "pan_left":
        x = f"(iw-iw/zoom)*(1-{p})"
    elif motion == "pan_down":
        y = f"(ih-ih/zoom)*{p}"
    elif motion == "pan_up":
        y = f"(ih-ih/zoom)*(1-{p})"
    return f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={w}x{h}:fps={fps}"


def _clip_video_graph(i: int, clip: Clip, asset: Asset, w: int, h: int, fps: int) -> list[str]:
    d = clip.out_duration
    post = ",".join(
        ["setsar=1", *_effect_filters(clip, w, h, fps), "format=yuv420p", f"trim=duration={d:.3f}", "setpts=PTS-STARTPTS"]
    )
    fit = resolve_fit(clip, asset)
    if asset.kind == "image":
        frames = max(2, round(d * fps) + 1)
        stmts = [f"[{i}:v]format=rgb24[pre{i}]", *_fit_graph(f"pre{i}", f"fit{i}", fit, w * 2, h * 2, str(i))]
        stmts.append(f"[fit{i}]{_motion_filter(resolve_motion(clip, i), frames, w, h, fps)},{post}[v{i}]")
        return stmts
    pre = ",".join(
        c for c in ["setpts=PTS-STARTPTS", f"setpts=PTS/{clip.speed:.4f}" if clip.speed != 1 else None, f"fps={fps}"] if c
    )
    return [f"[{i}:v]{pre}[pre{i}]", *_fit_graph(f"pre{i}", f"fit{i}", fit, w, h, str(i)), f"[fit{i}]{post}[v{i}]"]


# style -> (font scale, font colour, box colour or None for outlined text)
OVERLAY_STYLES = {
    "caption": (1.0, "white", "black@0.55"),
    "title": (1.45, "white", None),
    "location": (0.8, "white", "0xE4572E@0.92"),
    "fact": (0.85, "white", "0x1B7F79@0.92"),
}
FACT_HEADER = "DID YOU KNOW?"


def _overlay_y(pos: str, vertical: bool) -> str:
    # Instagram's UI covers roughly the top 13% and bottom 21% of a 9:16 reel.
    top, bottom = (0.13, 0.21) if vertical else (0.08, 0.08)
    return {"top": f"h*{top}", "center": "(h-text_h)/2", "bottom": f"h-text_h-h*{bottom}"}[pos]


def _wrap(text: str, width: int) -> str:
    return "\n".join(textwrap.wrap(text, width=width) or [text])


def _split_sentences(script: str) -> list[str]:
    import re

    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", script.strip()) if p.strip()]
    return parts


def _overlay_specs(plan: EditPlan, inputs: RenderInputs) -> list[tuple[str, float, float, str, str]]:
    specs = [(o.text, o.start, o.end, o.position, o.style) for o in plan.overlays]
    vo = plan.voiceover
    if vo.captions and vo.script.strip() and inputs.voiceover_duration > 0:
        sentences = _split_sentences(vo.script)
        total_chars = sum(len(s) for s in sentences) or 1
        t = vo.start
        for s in sentences:
            d = inputs.voiceover_duration * len(s) / total_chars
            specs.append((s, t, t + d, "bottom", "caption"))
            t += d
    return specs


def build_command(plan: EditPlan, inputs: RenderInputs, out_path: Path, quality: str = "final") -> list[str]:
    if not plan.clips:
        raise ValueError("Plan has no clips")
    q = QUALITY[quality]
    W, H = output_size(plan, quality)
    fps = plan.fps
    cmd: list[str] = [ffmpeg_path(), "-hide_banner", "-y", "-nostats"]
    filters: list[str] = []

    for i, clip in enumerate(plan.clips):
        asset = inputs.assets[clip.asset_id]
        if asset.kind == "image":
            cmd += ["-i", asset.path]
        else:
            cmd += ["-ss", f"{clip.start:.3f}", "-t", f"{clip.end - clip.start:.3f}", "-i", asset.path]
        d = clip.out_duration
        filters += _clip_video_graph(i, clip, asset, W, H, fps)
        if asset.has_audio and not clip.mute and asset.kind == "video":
            achain = ["asetpts=PTS-STARTPTS"]
            if clip.speed != 1:
                achain.append(_atempo_chain(clip.speed))
            achain += [AUDIO_FMT, f"apad=whole_dur={d:.3f}", f"atrim=duration={d:.3f}", "asetpts=PTS-STARTPTS"]
            filters.append(f"[{i}:a]{','.join(achain)}[a{i}]")
        else:
            filters.append(f"anullsrc=r=44100:cl=stereo,atrim=duration={d:.3f},asetpts=PTS-STARTPTS[a{i}]")

    n_clips = len(plan.clips)
    vacc, aacc = "v0", "a0"
    acc_dur = plan.clips[0].out_duration
    for i in range(1, n_clips):
        t = effective_transition(plan, i)
        d = plan.clips[i].out_duration
        if t > 0:
            filters.append(
                f"[{vacc}][v{i}]xfade=transition={plan.clips[i].transition_in.type}:"
                f"duration={t:.3f}:offset={acc_dur - t:.3f}[vx{i}]"
            )
            filters.append(f"[{aacc}][a{i}]acrossfade=d={t:.3f}[ax{i}]")
            acc_dur += d - t
        else:
            filters.append(f"[{vacc}][v{i}]concat=n=2:v=1:a=0[vx{i}]")
            filters.append(f"[{aacc}][a{i}]concat=n=2:v=0:a=1[ax{i}]")
            acc_dur += d
        vacc, aacc = f"vx{i}", f"ax{i}"
    total = acc_dur

    # --- video post: overlays + fades
    post: list[str] = []
    font = font_path()
    base_size = max(12, min(W, H) // 18)
    for k, (text, s, e, pos, style) in enumerate(_overlay_specs(plan, inputs)):
        if font is None:
            break
        scale, color, box = OVERLAY_STYLES[style]
        size = max(12, int(base_size * scale))
        chars = max(10, int(W * 0.86 / (size * 0.62)))
        body = _wrap(text.upper() if style == "title" else text, chars)
        if style == "fact":
            body = f"{FACT_HEADER}\n{body}"
        txt = inputs.work_dir / f"overlay_{k}.txt"
        txt.write_text(body)
        look = (
            f"box=1:boxcolor={box}:boxborderw={max(6, size // 2)}"
            if box
            else f"borderw={max(2, size // 14)}:bordercolor=black@0.85:shadowx=2:shadowy=2"
        )
        post.append(
            f"drawtext=fontfile='{font}':textfile='{txt}':fontcolor={color}:fontsize={size}:line_spacing={size // 5}:"
            f"{look}:x=(w-text_w)/2:y={_overlay_y(pos, H > W)}:enable='between(t,{s:.3f},{e:.3f})'"
        )
    if plan.fade_in > 0:
        post.append(f"fade=t=in:st=0:d={plan.fade_in:.3f}")
    if plan.fade_out > 0:
        post.append(f"fade=t=out:st={max(0.0, total - plan.fade_out):.3f}:d={plan.fade_out:.3f}")
    filters.append(f"[{vacc}]{','.join(post) if post else 'null'}[vout]")

    # --- audio mix
    next_in = n_clips
    has_vo = bool(inputs.voiceover_audio and plan.voiceover.script.strip())
    has_music = bool(inputs.music_audio and plan.music.source != "none")
    mix_inputs = []
    orig = aacc
    duck_targets = []
    if has_vo:
        cmd += ["-i", str(inputs.voiceover_audio)]
        vo_idx = next_in
        next_in += 1
        delay = int(plan.voiceover.start * 1000)
        filters.append(
            f"[{vo_idx}:a]{AUDIO_FMT},adelay={delay}|{delay},volume={plan.voiceover.volume:.2f},"
            f"apad=whole_dur={total:.3f},atrim=duration={total:.3f}[vo]"
        )
    if has_music:
        cmd += ["-stream_loop", "-1", "-i", str(inputs.music_audio)]
        m_idx = next_in
        next_in += 1
        fo = min(2.0, total / 4)
        filters.append(
            f"[{m_idx}:a]{AUDIO_FMT},atrim=duration={total:.3f},asetpts=PTS-STARTPTS,"
            f"volume={plan.music.volume:.2f},afade=t=in:st=0:d=1,afade=t=out:st={max(0.0, total - fo):.3f}:d={fo:.3f}[mus]"
        )
    if has_vo:
        ducked = (1 if has_music and plan.music.duck_under_voiceover else 0) + 1  # original is always ducked
        splits = ["vomix"] + [f"vosc{j}" for j in range(ducked)]
        filters.append(f"[vo]asplit={len(splits)}{''.join(f'[{s}]' for s in splits)}")
        filters.append(
            f"[{orig}][vosc0]sidechaincompress=threshold=0.04:ratio=4:attack=20:release=300[origd]"
        )
        mix_inputs += ["origd", "vomix"]
        if has_music:
            if plan.music.duck_under_voiceover:
                filters.append(
                    "[mus][vosc1]sidechaincompress=threshold=0.03:ratio=10:attack=20:release=500[musd]"
                )
                mix_inputs.append("musd")
            else:
                mix_inputs.append("mus")
    else:
        mix_inputs.append(orig)
        if has_music:
            mix_inputs.append("mus")
    if len(mix_inputs) > 1:
        filters.append(
            f"{''.join(f'[{m}]' for m in mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:"
            "dropout_transition=0:normalize=0[amixed]"
        )
        last = "amixed"
    else:
        last = mix_inputs[0]
    afinal = ["loudnorm=I=-16:TP=-1.5:LRA=11"]
    if plan.fade_out > 0:
        afinal.append(f"afade=t=out:st={max(0.0, total - plan.fade_out):.3f}:d={plan.fade_out:.3f}")
    if plan.fade_in > 0:
        afinal.append(f"afade=t=in:st=0:d={plan.fade_in:.3f}")
    filters.append(f"[{last}]{','.join(afinal)}[aout]")

    cmd += [
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "[aout]",
        "-t", f"{total:.3f}",
        "-c:v", "libx264", "-preset", q["preset"], "-crf", q["crf"], "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-ar", "44100",
        "-movflags", "+faststart",
        "-progress", "pipe:1",
        str(out_path),
    ]
    return cmd


def render(
    plan: EditPlan,
    inputs: RenderInputs,
    out_path: Path,
    quality: str = "final",
    on_progress: Callable[[float], None] | None = None,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    inputs.work_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_command(plan, inputs, out_path, quality)
    total = plan.timeline_duration()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    import threading

    stderr_chunks: list[str] = []
    t = threading.Thread(target=lambda: stderr_chunks.append(proc.stderr.read()), daemon=True)
    t.start()
    for line in proc.stdout:
        if line.startswith("out_time_us=") and on_progress and total > 0:
            try:
                on_progress(min(0.99, int(line.split("=")[1]) / 1e6 / total))
            except ValueError:
                pass
    code = proc.wait()
    t.join(timeout=5)
    if code != 0:
        raise FFmpegError(f"Render failed ({code}):\n{''.join(stderr_chunks)[-3000:]}")
    if on_progress:
        on_progress(1.0)
    return out_path
