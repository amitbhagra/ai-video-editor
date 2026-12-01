"""Generate the bundled royalty-free sample library (original procedural tracks, no licensing concerns)."""
from app.config import MUSIC_LIBRARY_DIR
from app.media.music import MOODS, synthesize_track

if __name__ == "__main__":
    for mood in MOODS:
        dest = MUSIC_LIBRARY_DIR / f"{mood}.m4a"
        synthesize_track(mood, dest)
        print("wrote", dest)
