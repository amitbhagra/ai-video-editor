import pytest

from app.core.ffmpeg_utils import probe, run_ffmpeg


def make_clip(path, source="testsrc", dur=4, audio=True, size="640x360"):
    args = ["-f", "lavfi", "-i", f"{source}=size={size}:rate=25:duration={dur}"]
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}"]
    args += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        args += ["-c:a", "aac", "-shortest"]
    run_ffmpeg([*args, str(path)])
    return path


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("clips")
    a = make_clip(d / "a.mp4", "testsrc", 4)
    b = make_clip(d / "b.mp4", "smptebars", 4, audio=False)
    c = make_clip(d / "c.mp4", "testsrc2", 5, size="360x640")
    return {
        "a": probe(a, "a"),
        "b": probe(b, "b"),
        "c": probe(c, "c"),
    }


def make_photo(path, size=(640, 360), color=(200, 120, 40), taken=None, gps=None, orientation=None):
    """JPEG with optional EXIF DateTimeOriginal ('YYYY:MM:DD HH:MM:SS'), GPS ((lat, lon)) and Orientation."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", size, color)
    ImageDraw.Draw(img).rectangle([0, 0, size[0] // 4, size[1] // 4], fill=(255, 255, 255))
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    if taken:
        exif.get_ifd(0x8769)[36867] = taken
    if gps:
        def dms(v):
            v = abs(v)
            d, m = int(v), int((abs(v) - int(v)) * 60)
            return (float(d), float(m), round((v - d - m / 60) * 3600, 4))

        lat, lon = gps
        exif.get_ifd(0x8825).update({1: "N" if lat >= 0 else "S", 2: dms(lat), 3: "E" if lon >= 0 else "W", 4: dms(lon)})
    img.save(path, "JPEG", exif=exif)
    return path
