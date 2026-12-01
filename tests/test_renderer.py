from app.core.ffmpeg_utils import media_duration, run_ffmpeg
from app.core.models import Clip, EditPlan, Effect, Music, TextOverlay, Transition, Voiceover
from app.render.renderer import RenderInputs, render


def test_full_render_with_effects_transitions_overlays(clips, tmp_path):
    plan = EditPlan(
        aspect_ratio="16:9",
        fade_in=0.3,
        fade_out=0.5,
        clips=[
            Clip(asset_id="a", start=0, end=3, effects=[Effect(name="sepia"), Effect(name="zoom_in", amount=0.5)]),
            Clip(asset_id="b", start=0.5, end=3.5, speed=1.5, transition_in=Transition(type="dissolve", duration=0.5)),
            Clip(asset_id="c", start=1, end=4, effects=[Effect(name="blur", amount=0.3)],
                 transition_in=Transition(type="none")),
        ],
        overlays=[TextOverlay(text="Hello world", start=0.5, end=2.5, position="top")],
    )
    inputs = RenderInputs(assets=clips, work_dir=tmp_path / "work")
    out = render(plan, inputs, tmp_path / "out.mp4", quality="preview")
    expected = plan.timeline_duration()
    assert abs(media_duration(out) - expected) < 0.3


def test_render_with_voiceover_and_music(clips, tmp_path):
    music = tmp_path / "music.wav"
    run_ffmpeg(["-f", "lavfi", "-i", "sine=frequency=220:duration=2", str(music)])
    run_ffmpeg(["-f", "lavfi", "-i", "sine=frequency=330:duration=2", str(tmp_path / "vo.wav")])
    plan = EditPlan(
        clips=[Clip(asset_id="a", start=0, end=3), Clip(asset_id="b", start=0, end=3)],
        voiceover=Voiceover(script="First sentence. Second sentence.", captions=True, start=0.5),
        music=Music(source="library", track="music.wav", volume=0.3),
    )
    inputs = RenderInputs(
        assets=clips,
        voiceover_audio=tmp_path / "vo.wav",
        voiceover_duration=2.0,
        music_audio=music,
        work_dir=tmp_path / "work",
    )
    out = render(plan, inputs, tmp_path / "out2.mp4", quality="preview")
    assert abs(media_duration(out) - 6.0) < 0.3


def test_vertical_reel_with_photos_motion_fits_and_styled_overlays(clips, tmp_path):
    from app.core.models import Asset
    from app.core.project import Project
    from tests.conftest import make_photo

    project = Project("reel", root=tmp_path)
    wide = project.add_asset("wide.jpg", make_photo(tmp_path / "w.jpg", (800, 450)).read_bytes())
    tall = project.add_asset("tall.png", make_photo(tmp_path / "t.jpg", (450, 800), (30, 90, 160)).read_bytes())
    assets: dict[str, Asset] = {**clips, wide.id: wide, tall.id: tall}
    plan = EditPlan(
        aspect_ratio="9:16",
        clips=[
            Clip(asset_id=wide.id, start=0, end=2.5),
            Clip(asset_id=tall.id, start=0, end=2, motion="pan_up", fit="crop",
                 transition_in=Transition(type="dissolve", duration=0.5)),
            Clip(asset_id="a", start=0, end=2, fit="blur", transition_in=Transition(type="slideleft", duration=0.4)),
            Clip(asset_id=wide.id, start=0, end=1.5, motion="zoom_out", fit="pad", effects=[Effect(name="sepia")]),
        ],
        overlays=[
            TextOverlay(text="3 days in Kyoto", start=0, end=2, position="center", style="title"),
            TextOverlay(text="Fushimi Inari, Kyoto", start=0, end=2, position="top", style="location"),
            TextOverlay(text="It has around 10,000 torii gates.", start=2, end=4, style="fact"),
        ],
    )
    out = render(plan, RenderInputs(assets=assets, work_dir=tmp_path / "work"), tmp_path / "reel.mp4", "preview")
    assert abs(media_duration(out) - plan.timeline_duration()) < 0.3
    probe_text = run_ffmpeg(["-i", str(out), "-f", "null", "-t", "0.1", "-"]).stderr
    assert "360x640" in probe_text
