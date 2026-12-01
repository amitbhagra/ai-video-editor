"""Reverse geocoding (GPS -> "Landmark, City, Country") via OpenStreetMap Nominatim, cached on disk."""
import json
import logging
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime

from app.config import DATA_DIR, GEOCODER

log = logging.getLogger(__name__)

NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"
USER_AGENT = "ai-video-editor/0.1 (local single-user app)"
CACHE_FILE = DATA_DIR / "geocode_cache.json"
MIN_INTERVAL = 1.1  # Nominatim usage policy: max 1 request/second
POI_KEYS = ("tourism", "historic", "amenity", "leisure", "natural", "building", "man_made")
CITY_KEYS = ("city", "town", "village", "municipality", "hamlet", "suburb", "county")

_lock = threading.Lock()
_last_call = 0.0


def _load_cache() -> dict:
    try:
        return json.loads(CACHE_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _fetch(lat: float, lon: float) -> dict:
    global _last_call
    query = urllib.parse.urlencode({"lat": lat, "lon": lon, "format": "jsonv2", "zoom": 17, "accept-language": "en"})
    req = urllib.request.Request(f"{NOMINATIM_URL}?{query}", headers={"User-Agent": USER_AGENT})
    with _lock:
        wait = MIN_INTERVAL - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.load(resp)
        finally:
            _last_call = time.monotonic()


def format_place(data: dict) -> str:
    addr = data.get("address") or {}
    name = (data.get("name") or "").strip()
    poi = name if name and (data.get("category") in POI_KEYS or any(k in addr for k in POI_KEYS)) else ""
    city = next((addr[k] for k in CITY_KEYS if addr.get(k)), "")
    parts = [p for p in (poi, city, addr.get("country", "")) if p]
    deduped = [p for i, p in enumerate(parts) if p not in parts[:i]]
    return ", ".join(deduped) or (data.get("display_name") or "")[:80]


def reverse_geocode(lat: float, lon: float, enabled: bool = True) -> str:
    """Return a short place name, or "" when disabled/unavailable. Never raises."""
    if not enabled or GEOCODER == "off":
        return ""
    key = f"{lat:.4f},{lon:.4f}"
    cache = _load_cache()
    if key in cache:
        return cache[key]
    try:
        place = format_place(_fetch(lat, lon))
    except Exception as e:
        log.warning("Reverse geocoding failed for %s: %s", key, e)
        return ""
    cache[key] = place
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=1))
    return place


def trip_day(taken_at: str | None, first: str | None) -> int | None:
    """1-based day number of the trip relative to the earliest capture date."""
    if not taken_at or not first:
        return None
    try:
        return (datetime.fromisoformat(taken_at).date() - datetime.fromisoformat(first).date()).days + 1
    except ValueError:
        return None
