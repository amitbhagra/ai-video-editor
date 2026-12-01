"""Photo ingestion: decode (incl. HEIC), auto-rotate, normalize to JPEG and read EXIF capture time + GPS."""
import io
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff"}
MAX_SIDE = 4096

EXIF_IFD, GPS_IFD = 0x8769, 0x8825
DATETIME_ORIGINAL, DATETIME = 36867, 306

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # HEIC uploads will fail to decode, everything else works
    pass


def is_image(name: str | Path) -> bool:
    return Path(name).suffix.lower() in IMAGE_EXTS


def _ratio(v) -> float:
    try:
        return float(v)
    except TypeError:
        num, den = v
        return num / den if den else 0.0


def _dms(values, ref) -> float | None:
    try:
        d, m, s = (_ratio(x) for x in values)
    except (TypeError, ValueError):
        return None
    deg = d + m / 60 + s / 3600
    return -deg if str(ref).upper() in ("S", "W") else deg


def read_exif(img: Image.Image) -> tuple[str | None, float | None, float | None]:
    """(taken_at ISO string, lat, lon) — any may be None."""
    exif = img.getexif()
    raw = exif.get_ifd(EXIF_IFD).get(DATETIME_ORIGINAL) or exif.get(DATETIME)
    taken = None
    if raw:
        try:
            taken = datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S").isoformat()
        except ValueError:
            pass
    gps = exif.get_ifd(GPS_IFD)
    lat = _dms(gps.get(2), gps.get(1)) if gps.get(2) else None
    lon = _dms(gps.get(4), gps.get(3)) if gps.get(4) else None
    if lat is not None and lon is not None and lat == 0 and lon == 0:
        lat = lon = None
    return taken, lat, lon


def normalize_photo(data: bytes, dest: Path) -> dict:
    """Write an upright RGB JPEG to `dest`. Returns width, height, taken_at, lat, lon."""
    with Image.open(io.BytesIO(data)) as img:
        taken, lat, lon = read_exif(img)
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bg = Image.new("RGB", img.size, (0, 0, 0))
            bg.paste(img, mask=img.getchannel("A"))
            img = bg
        img = img.convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        img.save(dest, "JPEG", quality=92)
        return {"width": img.width, "height": img.height, "taken_at": taken, "lat": lat, "lon": lon}


def save_preview(src: str | Path, dest: Path, width: int) -> Path:
    with Image.open(src) as img:
        img.thumbnail((width, width * 4))
        img.convert("RGB").save(dest, "JPEG", quality=85)
    return dest
