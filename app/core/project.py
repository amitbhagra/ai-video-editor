"""On-disk project workspace: uploads, analysis cache, plan versions, renders."""
import hashlib
import json
import re
import shutil
import uuid
from pathlib import Path

from app.config import DATA_DIR
from app.core.ffmpeg_utils import probe
from app.core.models import IMAGE_MAX_SECONDS, AnalysisResult, Asset, EditPlan
from app.core.photos import is_image, normalize_photo


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name) or "file"


SUBDIRS = ("uploads", "cache", "renders", "plans", "audio")
REGENERABLE = ("renders", "work", "audio")


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _seq(asset_id: str) -> int:
    m = re.match(r"a(\d+)_", asset_id)
    return int(m.group(1)) if m else 0


class Project:
    def __init__(self, project_id: str | None = None, root: Path | None = None):
        self.id = project_id or uuid.uuid4().hex[:10]
        self.root = (root or DATA_DIR / "projects") / self.id

    def _ensure(self) -> None:
        # Folders are created on first write so opening a new, empty project leaves nothing on disk.
        for sub in SUBDIRS:
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    uploads = property(lambda self: self.root / "uploads")
    cache = property(lambda self: self.root / "cache")
    renders = property(lambda self: self.root / "renders")
    plans = property(lambda self: self.root / "plans")
    audio = property(lambda self: self.root / "audio")

    # ---- assets
    def find_duplicate(self, data: bytes) -> Asset | None:
        digest = hashlib.sha1(data).hexdigest()[:8]
        return next((a for a in self.list_assets() if a.id.endswith(f"_{digest}")), None)

    def add_asset(self, filename: str, data: bytes, role: str = "footage") -> Asset:
        """Store an upload. Re-uploading identical content returns the existing asset instead of a new copy."""
        existing = self.find_duplicate(data)
        if existing:
            return existing
        self._ensure()
        digest = hashlib.sha1(data).hexdigest()[:8]
        seq = max((_seq(a.id) for a in self.list_assets()), default=0) + 1
        asset_id = f"a{seq}_{digest}"
        if is_image(filename):
            dest = self.uploads / f"{asset_id}_{Path(_safe_name(filename)).stem}.jpg"
            try:
                info = normalize_photo(data, dest)
            except Exception as e:
                dest.unlink(missing_ok=True)
                raise ValueError(f"Cannot read image {Path(filename).name}: {e}") from e
            asset = Asset(
                id=asset_id, filename=dest.name, path=str(dest), role=role, kind="image",
                duration=IMAGE_MAX_SECONDS, **info,
            )
        else:
            dest = self.uploads / f"{asset_id}_{_safe_name(filename)}"
            dest.write_bytes(data)
            try:
                asset = probe(dest, asset_id, role)
            except Exception:
                dest.unlink(missing_ok=True)
                raise
        asset.filename = Path(filename).name
        self.save_asset(asset)
        return asset

    def save_asset(self, asset: Asset) -> None:
        self._ensure()
        (self.cache / f"{asset.id}.asset.json").write_text(asset.model_dump_json(indent=2))

    def list_assets(self) -> list[Asset]:
        assets = [Asset.model_validate_json(p.read_text()) for p in self.cache.glob("*.asset.json")]
        return sorted(assets, key=lambda a: (_seq(a.id), a.id))

    def assets_by_id(self) -> dict[str, Asset]:
        return {a.id: a for a in self.list_assets()}

    def remove_asset(self, asset_id: str) -> None:
        for pattern in (f"{asset_id}.*", f"{asset_id}_*"):
            for p in self.cache.glob(pattern):
                p.unlink(missing_ok=True)
        for p in self.uploads.glob(f"{asset_id}_*"):
            p.unlink(missing_ok=True)

    # ---- analysis
    def save_analysis(self, result: AnalysisResult) -> None:
        self._ensure()
        (self.cache / f"{result.asset_id}.analysis.json").write_text(result.model_dump_json(indent=2))

    def load_analysis(self, asset_id: str) -> AnalysisResult | None:
        p = self.cache / f"{asset_id}.analysis.json"
        return AnalysisResult.model_validate_json(p.read_text()) if p.exists() else None

    # ---- plan versions
    def save_plan(self, plan: EditPlan, note: str = "") -> int:
        self._ensure()
        version = len(self.list_plan_versions()) + 1
        payload = {"note": note, "plan": plan.model_dump()}
        (self.plans / f"v{version:03d}.json").write_text(json.dumps(payload, indent=2))
        return version

    def list_plan_versions(self) -> list[int]:
        return sorted(int(p.stem[1:]) for p in self.plans.glob("v*.json"))

    def load_plan(self, version: int) -> tuple[EditPlan, str]:
        data = json.loads((self.plans / f"v{version:03d}.json").read_text())
        return EditPlan.model_validate(data["plan"]), data.get("note", "")

    # ---- storage housekeeping
    def size(self) -> int:
        return dir_size(self.root)

    def regenerable_size(self) -> int:
        return sum(dir_size(self.root / d) for d in REGENERABLE)

    def prune_renders(self, keep: Path) -> None:
        """Delete older renders of the same quality as `keep` (renders are recreated on demand)."""
        prefix = keep.name.split("_", 1)[0]
        for old in self.renders.glob(f"{prefix}_*.mp4"):
            if old != keep:
                old.unlink(missing_ok=True)

    def clear_regenerable(self) -> int:
        """Remove renders, temp files and generated audio; keeps uploads, analysis and plans. Returns bytes freed."""
        freed = self.regenerable_size()
        for d in REGENERABLE:
            shutil.rmtree(self.root / d, ignore_errors=True)
        return freed

    def delete(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def is_empty(self) -> bool:
        return not any(self.uploads.glob("*")) if self.uploads.exists() else True


def remove_empty_projects(root: Path | None = None, keep: str | None = None) -> int:
    """Delete project folders that have no uploads (left behind by opening/abandoning projects)."""
    base = root or DATA_DIR / "projects"
    removed = 0
    for d in base.iterdir() if base.exists() else []:
        if d.is_dir() and d.name != keep and Project(d.name, root=base).is_empty():
            shutil.rmtree(d, ignore_errors=True)
            removed += 1
    return removed
