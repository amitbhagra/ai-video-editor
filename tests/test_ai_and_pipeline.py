import json
from types import SimpleNamespace

import pytest

from app.ai.planner import Brief, apply_instruction, create_plan
from app.analysis.pipeline import analyze_asset
from app.core.models import Clip, EditPlan, Transition
from app.core.project import Project
from app.core.validate import repair_plan, validate_plan
from app.media.music import pick_mood, resolve_music
from app.core.models import Music
from app.media.tts import chunk_script


class FakeClient:
    """Returns queued JSON payloads as chat completions."""

    def __init__(self, *payloads):
        self.payloads = list(payloads)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs["messages"])
        content = json.dumps(self.payloads.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


@pytest.fixture
def project(tmp_path, clips):
    p = Project("t", root=tmp_path)
    for a in clips.values():
        p.save_asset(a)
    return p


def test_validate_flags_bad_ranges_and_unknown_assets(clips):
    plan = EditPlan(clips=[Clip(asset_id="a", start=0, end=99), Clip(asset_id="zzz", start=0, end=1)])
    errors = validate_plan(plan, clips)
    assert any("exceeds" in e for e in errors) and any("unknown asset_id" in e for e in errors)
    fixed = repair_plan(plan, clips)
    assert validate_plan(fixed, clips) == []


def test_planner_repair_loop_feeds_errors_back(clips, project):
    bad = {"plan": {"clips": [{"asset_id": "a", "start": 0, "end": 50}]}}
    good = {"plan": {"clips": [{"asset_id": "a", "start": 0, "end": 3}], "music": {"source": "generate", "prompt": "calm"}}}
    client = FakeClient(bad, good)
    plan = create_plan(client, clips, {}, Brief(goal="demo"), ["calm.m4a"])
    assert plan.clips[0].end == 3 and len(client.calls) == 2
    assert "exceeds" in client.calls[1][-1]["content"]


def test_planner_falls_back_to_deterministic_repair(clips):
    bad = {"plan": {"clips": [{"asset_id": "a", "start": 0, "end": 50}]}}
    plan = create_plan(FakeClient(bad, bad, bad), clips, {}, Brief(), [])
    assert validate_plan(plan, clips) == []


def test_nl_edit_returns_summary_and_new_plan(clips):
    base = EditPlan(clips=[Clip(asset_id="a", start=0, end=3), Clip(asset_id="b", start=0, end=3)])
    edited = base.model_copy(deep=True)
    edited.clips = edited.clips[:1]
    client = FakeClient({"summary": "Removed the second clip.", "plan": edited.model_dump()})
    new_plan, summary = apply_instruction(client, base, "remove the second clip", clips, {}, [])
    assert len(new_plan.clips) == 1 and "Removed" in summary


def test_nl_edit_requires_client(clips):
    with pytest.raises(RuntimeError):
        apply_instruction(None, EditPlan(), "x", clips, {}, [])


def test_heuristic_plan_without_api_key(clips):
    plan = create_plan(None, clips, {}, Brief(target_duration=9, tone="upbeat"), [])
    assert plan.clips and plan.clips[0].transition_in.type == "none"
    assert validate_plan(plan, clips) == []
    assert plan.music.source == "generate"


def test_analysis_without_ai_detects_scenes_and_caches(project, clips):
    result = analyze_asset(project, clips["a"], client=None)
    assert result.scenes and not result.used_ai
    assert project.load_analysis("a").scenes[0].keyframe
    assert analyze_asset(project, clips["a"], None) == result


def test_project_plan_versions(project):
    v1 = project.save_plan(EditPlan(title="one"), "first")
    v2 = project.save_plan(EditPlan(title="two"), "second")
    assert project.list_plan_versions() == [v1, v2] == [1, 2]
    assert project.load_plan(1)[0].title == "one"


def test_music_resolution(tmp_path):
    assert pick_mood("an upbeat fun vlog") == "upbeat"
    assert resolve_music(Music(source="none"), tmp_path) is None
    lib = resolve_music(Music(source="library", track="calm.m4a"), tmp_path)
    assert lib and lib.name == "calm.m4a"
    gen = resolve_music(Music(source="generate", prompt="epic cinematic"), tmp_path)
    assert gen and gen.exists()


def test_chunk_script_respects_limit():
    text = " ".join(["This is a sentence."] * 400)
    chunks = chunk_script(text, 500)
    assert all(len(c) <= 500 for c in chunks) and len(chunks) > 1


class FakeAnthropic:
    """Mimics anthropic.Anthropic().messages.create, replying with queued text."""

    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        block = SimpleNamespace(type="text", text=self.texts.pop(0))
        return SimpleNamespace(content=[block], stop_reason="end_turn")


FakeAnthropic.__module__ = "anthropic.fake"


def test_claude_chat_translates_system_images_and_fenced_json():
    from app.ai.client import chat_json

    client = FakeAnthropic('```json\n{"ok": true}\n```')
    messages = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD", "detail": "low"}},
        ]},
    ]
    assert chat_json(client, messages) == {"ok": True}
    call = client.calls[0]
    assert call["system"].startswith("SYS") and all(m["role"] != "system" for m in call["messages"])
    image = call["messages"][0]["content"][1]
    assert image == {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}}


def test_planner_repair_loop_works_with_claude(clips):
    bad = {"plan": {"clips": [{"asset_id": "a", "start": 0, "end": 50}]}}
    good = {"plan": {"clips": [{"asset_id": "a", "start": 0, "end": 3}]}}
    client = FakeAnthropic(json.dumps(bad), json.dumps(good))
    plan = create_plan(client, clips, {}, Brief(goal="demo"), [])
    assert plan.clips[0].end == 3
    roles = [m["role"] for m in client.calls[1]["messages"]]
    assert roles == ["user", "assistant", "user"]


@pytest.mark.parametrize(
    "env, expected",
    [
        ({"ANTHROPIC_API_KEY": "k", "OPENAI_API_KEY": "k"}, ("anthropic", "local", "edge")),
        ({"OPENAI_API_KEY": "k"}, ("openai", "openai", "openai")),
        ({"ANTHROPIC_API_KEY": "k", "OPENAI_API_KEY": "k", "AI_PROVIDER": "openai", "TTS_PROVIDER": "piper"},
         ("openai", "openai", "piper")),
        ({}, (None, "local", "edge")),
    ],
)
def test_provider_selection(monkeypatch, env, expected):
    from app import config

    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "AI_PROVIDER", "ASR_PROVIDER", "TTS_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert (config.llm_provider(), config.asr_provider(), config.tts_provider()) == expected


def test_tts_maps_foreign_voice_and_stitches_wav_chunks(tmp_path, monkeypatch):
    from app.core.ffmpeg_utils import run_ffmpeg
    from app.media import tts

    assert tts.resolve_voice("alloy", "edge") == tts.DEFAULT_VOICE["edge"]
    assert tts.resolve_voice("en-GB-RyanNeural", "edge") == "en-GB-RyanNeural"
    assert tts.resolve_voice("en-US-AriaNeural", "piper") == tts.DEFAULT_VOICE["piper"]

    voices = []

    def fake_piper(text, voice, dest):
        voices.append(voice)
        dest = dest.with_suffix(".wav")
        run_ffmpeg(["-f", "lavfi", "-i", "sine=frequency=300:duration=1", str(dest)])
        return dest

    monkeypatch.setitem(tts.SYNTHESIZERS, "piper", fake_piper)
    path, duration = tts.synthesize("First sentence here. " * 200, tmp_path, "alloy", provider="piper")
    assert path.suffix == ".mp3" and len(voices) > 1 and set(voices) == {tts.DEFAULT_VOICE["piper"]}
    assert duration == pytest.approx(len(voices), abs=0.3)
    assert list(tmp_path.glob("*.wav")) == []


def test_photo_upload_reads_exif_gps_and_fixes_orientation(tmp_path):
    from tests.conftest import make_photo

    src = make_photo(
        tmp_path / "IMG_1.jpg", size=(400, 200), taken="2025:03:02 07:10:00", gps=(35.0116, -135.7681), orientation=6
    )
    p = Project("photos", root=tmp_path / "proj")
    asset = p.add_asset("IMG_1.JPG", src.read_bytes())
    assert asset.kind == "image" and (asset.width, asset.height) == (200, 400)
    assert asset.taken_at == "2025-03-02T07:10:00"
    assert asset.lat == pytest.approx(35.0116, abs=1e-3) and asset.lon == pytest.approx(-135.7681, abs=1e-3)
    assert p.list_assets()[0].path.endswith(".jpg")


def test_video_capture_metadata_parsing():
    from app.core.ffmpeg_utils import _parse_capture_metadata

    text = "    creation_time   : 2025-03-03T09:15:02.000000Z\n    location        : +35.0116+135.7681/\n"
    assert _parse_capture_metadata(text) == {"taken_at": "2025-03-03T09:15:02", "lat": 35.0116, "lon": 135.7681}


def test_heuristic_reel_is_chronological_with_place_tags_and_cta(tmp_path):
    from app.core.models import Asset

    def photo(i, taken, place):
        return Asset(id=i, filename=f"{i}.jpg", path="x", kind="image", duration=8.0, width=4, height=3,
                     taken_at=taken, place=place)

    assets = {
        "p1": photo("p1", "2025-03-03T10:00:00", "Kinkaku-ji, Kyoto, Japan"),
        "p2": photo("p2", "2025-03-02T07:00:00", "Fushimi Inari Taisha, Kyoto, Japan"),
        "p3": photo("p3", "2025-03-02T08:00:00", "Fushimi Inari Taisha, Kyoto, Japan"),
    }
    plan = create_plan(None, assets, {}, Brief(template="top_places"), [])
    assert [c.asset_id for c in plan.clips] == ["p2", "p3", "p1"]
    assert all(c.start == 0 and c.end == 3.0 for c in plan.clips)
    locs = [(o.text, round(o.start, 2)) for o in plan.overlays if o.style == "location"]
    assert locs == [("Fushimi Inari Taisha, Kyoto", 0.0), ("Kinkaku-ji, Kyoto", 5.0)]
    assert plan.overlays[-1].style == "title" and plan.aspect_ratio == "9:16"

    from app.ai.planner import describe_context

    ctx = describe_context(assets, {}, [])
    assert ctx.index("p2") < ctx.index("p1") and 'day=2 place="Kinkaku-ji' in ctx


def test_repair_normalizes_photo_clip_timing():
    from app.core.models import Asset

    assets = {"p": Asset(id="p", filename="p.jpg", path="x", kind="image", duration=8.0)}
    plan = EditPlan(clips=[Clip(asset_id="p", start=2, end=20, speed=2), Clip(asset_id="p", start=0, end=0.4)])
    assert validate_plan(plan, assets)
    fixed = repair_plan(plan, assets)
    assert [(c.start, c.end, c.speed) for c in fixed.clips] == [(0, 8, 1), (0, 1, 1)]
    assert validate_plan(fixed, assets) == []


def test_reverse_geocode_formats_and_caches(tmp_path, monkeypatch):
    from app.analysis import geo

    calls = []

    def fake_fetch(lat, lon):
        calls.append((lat, lon))
        return {"name": "Fushimi Inari Taisha", "category": "amenity",
                "address": {"amenity": "Fushimi Inari Taisha", "city": "Kyoto", "country": "Japan"}}

    monkeypatch.setattr(geo, "CACHE_FILE", tmp_path / "geo.json")
    monkeypatch.setattr(geo, "_fetch", fake_fetch)
    assert geo.reverse_geocode(34.96714, 135.77267) == "Fushimi Inari Taisha, Kyoto, Japan"
    assert geo.reverse_geocode(34.96714, 135.77267) == "Fushimi Inari Taisha, Kyoto, Japan"
    assert len(calls) == 1
    assert geo.reverse_geocode(1, 2, enabled=False) == ""
    assert geo.format_place({"name": "", "address": {"town": "Hallstatt", "country": "Austria"}}) == "Hallstatt, Austria"


def test_project_storage_housekeeping(tmp_path, clips):
    from app.core.project import remove_empty_projects

    root = tmp_path / "projects"
    empty = Project("empty", root=root)
    assert not empty.root.exists()

    p = Project("p", root=root)
    data = open(clips["a"].path, "rb").read()
    first = p.add_asset("a.mp4", data)
    assert p.add_asset("copy.mp4", data).id == first.id and len(p.list_assets()) == 1

    old, new = p.renders / "preview_old.mp4", p.renders / "preview_new.mp4"
    final = p.renders / "final_x.mp4"
    for f in (old, new, final):
        f.write_bytes(b"x")
    p.prune_renders(keep=new)
    assert sorted(f.name for f in p.renders.iterdir()) == ["final_x.mp4", "preview_new.mp4"]

    (p.cache / f"{first.id}_scene0.jpg").write_bytes(b"x")
    p.save_plan(EditPlan(title="keep"))
    assert p.clear_regenerable() > 0
    assert not p.renders.exists() and p.list_assets() and p.list_plan_versions() == [1]

    (root / "stale" / "cache").mkdir(parents=True)
    assert remove_empty_projects(root) == 1 and p.root.exists()
    p.remove_asset(first.id)
    assert not list(p.cache.glob(f"{first.id}*")) and not list(p.uploads.iterdir())
