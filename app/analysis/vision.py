import base64
from pathlib import Path

from app.ai.client import chat_json
from app.core.models import SceneInfo

MAX_FRAMES = 12


def _b64(path: str) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def describe_scenes(
    client, filename: str, scenes: list[SceneInfo], transcript_text: str = "", context: str = ""
) -> tuple[str, list[SceneInfo]]:
    """Caption scenes with the vision LLM (Claude or GPT-4o). Returns (asset summary, scenes with caption/tags/quality)."""
    with_frames = [s for s in scenes if s.keyframe]
    if len(with_frames) > MAX_FRAMES:
        step = len(with_frames) / MAX_FRAMES
        with_frames = [with_frames[int(i * step)] for i in range(MAX_FRAMES)]
    content: list[dict] = [
        {
            "type": "text",
            "text": (
                f"Video file: {filename}. Below are keyframes, one per scene, in order. For each scene give a short caption "
                "(what is visible/happening), 2-5 tags, and a 0-10 score for visual quality and interest "
                "(sharp, well-lit, steady, engaging = high). Also give a 1-2 sentence summary of the whole video.\n"
                "If you can recognize a specific landmark, building, dish, or place, name it in the caption and tags "
                "(use the capture metadata as a hint); never guess a name you are not confident about.\n"
                f"Capture metadata: {context or '(none)'}\n"
                f"Transcript excerpt: {transcript_text[:1500] or '(none)'}\n"
                'Reply as JSON: {"summary": str, "scenes": [{"index": int, "caption": str, "tags": [str], "quality": number}]}'
            ),
        }
    ]
    for s in with_frames:
        content.append({"type": "text", "text": f"Scene index {s.index} ({s.start:.1f}s-{s.end:.1f}s):"})
        content.append({"type": "image_url", "image_url": {"url": _b64(s.keyframe), "detail": "low"}})
    data = chat_json(client, [{"role": "user", "content": content}])
    by_index = {s.index: s for s in scenes}
    for item in data.get("scenes", []):
        s = by_index.get(item.get("index"))
        if s:
            s.caption = str(item.get("caption", ""))
            s.tags = [str(t) for t in item.get("tags", [])][:6]
            q = item.get("quality")
            s.quality = float(q) if isinstance(q, (int, float)) else None
    return str(data.get("summary", "")), scenes
