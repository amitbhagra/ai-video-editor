"""Domain models. EditPlan is the single contract between AI and renderer."""
from typing import Literal

from pydantic import BaseModel, Field

EffectName = Literal[
    "grayscale", "sepia", "brightness", "contrast", "saturation", "blur", "vignette", "zoom_in", "mirror"
]
TransitionName = Literal["none", "fade", "dissolve", "wipeleft", "wiperight", "slideleft", "slideright", "circleopen"]
OverlayPosition = Literal["top", "center", "bottom"]
OverlayStyle = Literal["caption", "title", "location", "fact"]
FitMode = Literal["auto", "blur", "crop", "pad"]
MotionName = Literal["auto", "none", "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down"]

IMAGE_MAX_SECONDS = 8.0


class Asset(BaseModel):
    id: str
    filename: str
    path: str
    role: Literal["footage", "broll"] = "footage"
    kind: Literal["video", "image"] = "video"
    duration: float = Field(default=0.0, description="Video length; for images the maximum on-screen time")
    width: int = 0
    height: int = 0
    fps: float = 0.0
    has_audio: bool = False
    taken_at: str | None = Field(default=None, description="Capture time, ISO 8601 (from EXIF / video metadata)")
    lat: float | None = None
    lon: float | None = None
    place: str = Field(default="", description="Reverse-geocoded place name")


class SceneInfo(BaseModel):
    index: int
    start: float
    end: float
    keyframe: str | None = None
    caption: str = ""
    tags: list[str] = Field(default_factory=list)
    quality: float | None = Field(default=None, description="0-10 visual quality/interest, if known")


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str


class AnalysisResult(BaseModel):
    asset_id: str
    summary: str = ""
    scenes: list[SceneInfo] = Field(default_factory=list)
    transcript: list[TranscriptSegment] = Field(default_factory=list)
    used_ai: bool = False


class Effect(BaseModel):
    name: EffectName
    amount: float = Field(default=0.5, description="Strength 0..1 (brightness/contrast/saturation: -1..1)")


class Transition(BaseModel):
    type: TransitionName = "none"
    duration: float = Field(default=0.5, ge=0.0, le=3.0)


class Clip(BaseModel):
    asset_id: str
    start: float = Field(ge=0.0, description="Source in-point, seconds")
    end: float = Field(gt=0.0, description="Source out-point, seconds")
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    mute: bool = False
    effects: list[Effect] = Field(default_factory=list)
    transition_in: Transition = Field(default_factory=Transition, description="Transition from the previous clip")
    fit: FitMode = Field(
        default="auto",
        description="How to fit a different aspect ratio: blur (blurred fill), crop (fill), pad (black bars). "
        "auto = blur for photos, pad for videos",
    )
    motion: MotionName = Field(
        default="auto", description="Camera move for photos (Ken Burns). auto = varied subtle moves; ignored for videos"
    )

    @property
    def out_duration(self) -> float:
        return max(0.0, (self.end - self.start) / self.speed)


class TextOverlay(BaseModel):
    text: str
    start: float = Field(ge=0.0, description="Timeline seconds")
    end: float = Field(gt=0.0, description="Timeline seconds")
    position: OverlayPosition = "bottom"
    style: OverlayStyle = Field(
        default="caption",
        description="caption: subtitle box; title: big hook/heading; location: place tag; fact: 'Did you know?' card",
    )


class Voiceover(BaseModel):
    script: str = ""
    voice: str = "alloy"
    start: float = Field(default=0.0, ge=0.0)
    volume: float = Field(default=1.0, ge=0.0, le=2.0)
    captions: bool = False


class Music(BaseModel):
    source: Literal["none", "library", "generate"] = "none"
    track: str = Field(default="", description="Library filename when source=library")
    prompt: str = Field(default="", description="Mood/style description when source=generate or to pick a track")
    volume: float = Field(default=0.25, ge=0.0, le=1.0)
    duck_under_voiceover: bool = True


class EditPlan(BaseModel):
    title: str = "Untitled"
    aspect_ratio: Literal["16:9", "9:16", "1:1"] = "16:9"
    fps: int = Field(default=30, ge=10, le=60)
    clips: list[Clip] = Field(default_factory=list)
    overlays: list[TextOverlay] = Field(default_factory=list)
    voiceover: Voiceover = Field(default_factory=Voiceover)
    music: Music = Field(default_factory=Music)
    fade_in: float = Field(default=0.0, ge=0.0, le=5.0)
    fade_out: float = Field(default=0.0, ge=0.0, le=5.0)

    def clip_starts(self) -> list[float]:
        """Timeline start time of each clip."""
        starts, t = [], 0.0
        for i, clip in enumerate(self.clips):
            t -= effective_transition(self, i)
            starts.append(max(0.0, t))
            t += clip.out_duration
        return starts

    def timeline_duration(self) -> float:
        total = 0.0
        for i, clip in enumerate(self.clips):
            d = clip.out_duration
            if i == 0:
                total += d
            else:
                total += d - effective_transition(self, i)
        return max(total, 0.0)


def effective_transition(plan: "EditPlan", index: int) -> float:
    """Transition overlap in seconds between clip[index-1] and clip[index] (0 if none/too long)."""
    if index == 0:
        return 0.0
    t = plan.clips[index].transition_in
    if t.type == "none" or t.duration <= 0:
        return 0.0
    limit = min(plan.clips[index - 1].out_duration, plan.clips[index].out_duration) * 0.5
    return max(0.0, min(t.duration, limit))


RESOLUTIONS = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080)}
