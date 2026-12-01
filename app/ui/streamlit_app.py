import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from app.ai.client import get_client, provider_label  # noqa: E402
from app.ai.planner import Brief, apply_instruction, create_plan  # noqa: E402
from app.ai.templates import TEMPLATES  # noqa: E402
from app.analysis.media_tools import extract_thumbnail  # noqa: E402
from app.analysis.pipeline import analyze_all  # noqa: E402
from app.config import DATA_DIR, asr_provider, tts_provider  # noqa: E402
from app.core.ffmpeg_utils import FFmpegError  # noqa: E402
from app.core.models import EditPlan  # noqa: E402
from app.core.photos import IMAGE_EXTS  # noqa: E402
from app.core.project import Project, dir_size, human_size, remove_empty_projects  # noqa: E402
from app.core.service import render_plan  # noqa: E402
from app.core.validate import validate_plan  # noqa: E402
from app.media.music import list_library  # noqa: E402
from app.media.tts import available_voices  # noqa: E402

VIDEO_TYPES = ["mp4", "mov", "mkv", "webm", "avi", "m4v"]
PHOTO_TYPES = sorted(e.lstrip(".") for e in IMAGE_EXTS)

st.set_page_config(page_title="AI Video Editor", page_icon="🎬", layout="wide")


# ---------- state helpers
def existing_projects() -> list[str]:
    root = DATA_DIR / "projects"
    if not root.exists():
        return []
    dirs = [p for p in root.iterdir() if p.is_dir()]
    return [p.name for p in sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)]


def load_project(pid: str | None) -> None:
    project = Project(pid)
    st.session_state.project = project
    st.session_state.processed_uploads = set()
    st.session_state.final_path = None
    st.session_state.preview_path = None
    st.session_state.chat = []
    versions = project.list_plan_versions()
    st.session_state.version = versions[-1] if versions else None
    st.session_state.plan = project.load_plan(versions[-1])[0] if versions else None


def set_plan(plan: EditPlan, note: str) -> None:
    project: Project = st.session_state.project
    st.session_state.version = project.save_plan(plan, note)
    st.session_state.plan = plan
    st.session_state.final_path = None
    st.session_state.preview_path = None


def music_names() -> list[str]:
    return [p.name for p in list_library()]


def render_preview() -> None:
    project: Project = st.session_state.project
    bar = st.progress(0.0, text="Rendering preview…")
    try:
        st.session_state.preview_path = render_plan(
            project, st.session_state.plan, "preview", lambda f: bar.progress(f, text="Rendering preview…")
        )
    except (FFmpegError, RuntimeError, ValueError) as e:
        st.error(f"Render failed: {e}")
    finally:
        bar.empty()


if "project" not in st.session_state:
    remove_empty_projects()
    load_project(None)
project: Project = st.session_state.project
client = get_client()

# ---------- sidebar
with st.sidebar:
    st.title("🎬 AI Video Editor")
    if client is None:
        st.warning(
            "No ANTHROPIC_API_KEY or OPENAI_API_KEY set. Analysis is limited to scenes, plans are heuristic, "
            "and voiceover / natural-language edits are disabled."
        )
    else:
        st.success(f"{provider_label(client)} connected")
    st.caption(f"Transcription: {asr_provider()} · Voiceover: {tts_provider()}")
    projects = existing_projects()
    choice = st.selectbox("Project", [project.id] + [p for p in projects if p != project.id])
    if choice != project.id:
        load_project(choice)
        st.rerun()
    if st.button("➕ New project"):
        load_project(None)
        st.rerun()
    st.caption(f"Workspace: {project.root}")

    with st.expander("🧹 Storage"):
        st.caption(f"All projects: {human_size(dir_size(DATA_DIR / 'projects'))} · this project: {human_size(project.size())}")
        regen = project.regenerable_size()
        if st.button(f"Clear renders & generated audio ({human_size(regen)})", disabled=regen == 0,
                     help="Keeps uploads, analysis and plan history; videos are re-rendered when needed."):
            freed = project.clear_regenerable()
            st.session_state.preview_path = st.session_state.final_path = None
            st.toast(f"Freed {human_size(freed)}")
            st.rerun()
        confirm = st.checkbox("I understand this deletes the project's uploads, plans and renders")
        if st.button("🗑️ Delete this project", disabled=not confirm, type="secondary"):
            project.delete()
            remaining = existing_projects()
            load_project(remaining[0] if remaining else None)
            st.rerun()

# ---------- 1. upload
st.header("1 · Upload photos & videos")
role = st.radio("Upload as", ["footage", "broll"], horizontal=True, format_func=lambda r: "Main footage / photos" if r == "footage" else "B-roll / extra clips")
files = st.file_uploader("Drop travel photos and videos", type=VIDEO_TYPES + PHOTO_TYPES, accept_multiple_files=True, key=f"uploader_{project.id}")
for f in files or []:
    key = (f.name, f.size, role)
    if key in st.session_state.processed_uploads:
        continue
    try:
        data = f.getvalue()
        if project.find_duplicate(data):
            st.info(f"{f.name} is already in this project; skipped duplicate.")
        else:
            with st.spinner(f"Reading {f.name}…"):
                project.add_asset(f.name, data, role)
        st.session_state.processed_uploads.add(key)
    except Exception as e:
        st.error(f"{f.name}: {e}")

assets = project.list_assets()
if assets:
    cols = st.columns(min(4, len(assets)))
    for i, a in enumerate(assets):
        with cols[i % len(cols)]:
            thumb = extract_thumbnail(a.path, project.cache / f"{a.id}_thumb.jpg", min(0.5, a.duration / 2))
            st.image(str(thumb), width="stretch")
            if a.kind == "image":
                details = f"photo · {a.width}×{a.height}"
            else:
                details = f"{a.duration:.1f}s · {a.width}×{a.height}{'' if a.has_audio else ' · no audio'}"
            meta = " · ".join(x for x in (a.taken_at[:10] if a.taken_at else "", a.place or ("📍 GPS" if a.lat is not None else "")) if x)
            st.caption(f"**{a.filename}** · {details} · {a.role}" + (f"  \n{meta}" if meta else ""))
            if st.button("Remove", key=f"rm_{a.id}"):
                project.remove_asset(a.id)
                st.rerun()

# ---------- 2. analyze
st.header("2 · Analyze")
if not assets:
    st.info("Upload at least one photo or video to continue.")
    st.stop()

pending = [a for a in assets if project.load_analysis(a.id) is None]
c1, c2, c3 = st.columns([1, 1, 2])
reanalyze = c2.checkbox("Re-run analysis", value=False)
geocode = c3.checkbox(
    "Look up place names from GPS",
    value=True,
    help="Sends photo/video GPS coordinates to OpenStreetMap Nominatim to get names like 'Fushimi Inari, Kyoto'. "
    "Results are cached locally.",
)
if c1.button("🔍 Analyze", type="primary", disabled=not pending and not reanalyze):
    with st.status("Analyzing…", expanded=True) as status:
        analyze_all(project, client, force=reanalyze, on_step=lambda m: status.write(m), geocode=geocode)
        status.update(label="Analysis complete", state="complete")
    st.rerun()

analyses = {a.id: project.load_analysis(a.id) for a in assets}
analyses = {k: v for k, v in analyses.items() if v}
for a in assets:
    an = analyses.get(a.id)
    if not an:
        continue
    label = "photo" if a.kind == "image" else f"{len(an.scenes)} scenes"
    with st.expander(f"{a.filename} — {label}" + (f" · {a.place}" if a.place else "") + (f" · {an.summary}" if an.summary else "")):
        for s in an.scenes:
            sc1, sc2 = st.columns([1, 4])
            if s.keyframe and Path(s.keyframe).exists():
                sc1.image(s.keyframe)
            q = f" · quality {s.quality:.0f}/10" if s.quality is not None else ""
            head = "**Photo**" if a.kind == "image" else f"**Scene {s.index}** `{s.start:.1f}s–{s.end:.1f}s`"
            sc2.markdown(f"{head}  \n{s.caption or '_(no AI caption)_'}  \n{' '.join(f'`{t}`' for t in s.tags)}")
        if an.transcript:
            st.markdown("**Transcript**")
            st.text("\n".join(f"[{t.start:.1f}-{t.end:.1f}] {t.text}" for t in an.transcript))

# ---------- 3. create edit
st.header("3 · Create the edit")
if len(analyses) < len(assets):
    st.info("Analyze all uploads first.")
    st.stop()
with st.form("brief"):
    template = st.selectbox("Reel template", list(TEMPLATES), format_func=lambda k: TEMPLATES[k]["label"])
    goal = st.text_area(
        "What should the reel be?", placeholder="Informative 30-second reel about our 3 days in Kyoto, friendly narrator"
    )
    b1, b2, b3 = st.columns(3)
    target = b1.number_input("Target duration (s, 0 = auto)", 0, 600, 30)
    tone = b2.text_input("Tone / style", placeholder="energetic, cinematic, calm…")
    aspect = b3.selectbox("Aspect ratio", ["9:16", "16:9", "1:1"], help="9:16 = Instagram Reels / TikTok / Shorts")
    v1, v2, v3 = st.columns(3)
    want_vo = v1.checkbox("AI voiceover", value=client is not None, disabled=client is None)
    voice = v2.selectbox("Voice", available_voices())
    want_music = v3.checkbox("Background music", value=True)
    submitted = st.form_submit_button("✨ Generate edit", type="primary")
if submitted:
    brief = Brief(
        goal=goal, target_duration=float(target) or None, tone=tone, aspect_ratio=aspect,
        voiceover=want_vo, music=want_music, template=template,
    )
    try:
        with st.spinner("AI is planning the edit…"):
            plan = create_plan(client, project.assets_by_id(), analyses, brief, music_names())
            plan.voiceover.voice = voice
        set_plan(plan, f"Initial plan: {goal or 'auto'}")
        render_preview()
    except Exception as e:
        st.error(f"Could not create the edit: {e}")

# ---------- 4. output
plan: EditPlan | None = st.session_state.plan
if plan:
    st.header("4 · Result")
    left, right = st.columns([3, 2])
    with left:
        if st.session_state.preview_path is None:
            render_preview()
        if st.session_state.preview_path:
            st.video(str(st.session_state.preview_path))
            st.caption(f"Preview (low-res) · plan v{st.session_state.version} · {plan.timeline_duration():.1f}s")
        d1, d2 = st.columns(2)
        if d1.button("🎞️ Render final HD"):
            bar = st.progress(0.0, text="Rendering final…")
            try:
                st.session_state.final_path = render_plan(project, plan, "final", lambda f: bar.progress(f, text="Rendering final…"))
            except (FFmpegError, RuntimeError, ValueError) as e:
                st.error(f"Render failed: {e}")
            bar.empty()
        if st.session_state.final_path:
            with open(st.session_state.final_path, "rb") as fh:
                d2.download_button("⬇️ Download video", fh.read(), file_name=f"{plan.title or 'video'}.mp4".replace("/", "_"), mime="video/mp4")
    with right:
        st.subheader("Timeline")
        assets_map = project.assets_by_id()
        for i, c in enumerate(plan.clips):
            fx = ", ".join(e.name for e in c.effects)
            tr = "" if c.transition_in.type == "none" else f" ⟵ {c.transition_in.type} {c.transition_in.duration:.1f}s"
            ca = assets_map[c.asset_id]
            span = f"📷 {c.out_duration:.1f}s · {c.motion}" if ca.kind == "image" else f"{c.start:.1f}–{c.end:.1f}s"
            st.markdown(f"`{i + 1}` **{ca.filename}** {span}" + (f" ×{c.speed}" if c.speed != 1 else "") + (f" · {fx}" if fx else "") + tr)
        if plan.voiceover.script:
            st.markdown(f"🎙️ **Voiceover** ({plan.voiceover.voice})")
            st.caption(plan.voiceover.script)
        if plan.music.source != "none":
            st.markdown(f"🎵 **Music**: {plan.music.track or plan.music.prompt or 'generated'} ({plan.music.source}, vol {plan.music.volume:.2f})")
        for o in plan.overlays:
            icon = {"title": "🔠", "location": "📍", "fact": "💡"}.get(o.style, "💬")
            st.markdown(f"{icon} `{o.start:.1f}–{o.end:.1f}s` {o.text}")

    # ---------- 5. natural-language edits
    st.header("5 · Edit with natural language")
    for role_, msg in st.session_state.chat:
        st.chat_message(role_).write(msg)
    instruction = st.chat_input("e.g. “make the intro shorter, add a sepia look to clip 2, and use calmer music”")
    if instruction:
        st.session_state.chat.append(("user", instruction))
        try:
            with st.spinner("Applying your edit…"):
                new_plan, summary = apply_instruction(client, plan, instruction, project.assets_by_id(), analyses, music_names())
            set_plan(new_plan, instruction)
            st.session_state.chat.append(("assistant", f"{summary} (saved as v{st.session_state.version})"))
        except Exception as e:
            st.session_state.chat.append(("assistant", f"⚠️ Couldn't apply that: {e}"))
        st.rerun()

    versions = project.list_plan_versions()
    with st.expander(f"History & manual JSON ({len(versions)} versions)"):
        sel = st.selectbox("Restore version", versions, index=len(versions) - 1, format_func=lambda v: f"v{v}: {project.load_plan(v)[1][:60]}")
        if st.button("Restore selected version") and sel != st.session_state.version:
            restored, note = project.load_plan(sel)
            set_plan(restored, f"Restored v{sel}")
            st.rerun()
        raw = st.text_area("Plan JSON", plan.model_dump_json(indent=2), height=300)
        if st.button("Apply JSON edits"):
            try:
                manual = EditPlan.model_validate_json(raw)
                problems = validate_plan(manual, project.assets_by_id())
                if problems:
                    raise ValueError("; ".join(problems))
                set_plan(manual, "Manual JSON edit")
                st.rerun()
            except Exception as e:
                st.error(f"Invalid plan: {e}")
