"""Reel templates: structural instructions injected into the planning prompt."""

TEMPLATES: dict[str, dict[str, str]] = {
    "free": {
        "label": "Free-form highlight reel",
        "guide": "Free-form: pick the strongest moments and order them for flow.",
    },
    "top_places": {
        "label": "Top N places to visit",
        "guide": (
            "Countdown 'Top N places in <destination>' (N = number of distinct places, max 7). "
            "Hook title overlay in the first 2s. One segment per place, ordered as a countdown; each segment opens with "
            "a 'location' overlay '#k <place>' and may carry one short 'fact' card. End with a CTA title."
        ),
    },
    "itinerary": {
        "label": "Day-by-day itinerary",
        "guide": (
            "Chronological 'N days in <destination>' itinerary using capture dates. Hook title first. Each day opens "
            "with a title overlay 'DAY k' then a 'location' overlay per stop; narration explains the route and timing. "
            "End with a CTA title."
        ),
    },
    "hidden_gems": {
        "label": "Hidden gems",
        "guide": (
            "'Hidden gems in <destination>': favour lesser-known spots and details over famous landmarks. Hook title "
            "first, 'location' overlay for each gem, one 'fact' card explaining why it's special. End with a CTA."
        ),
    },
    "tips": {
        "label": "Travel tips / mistakes to avoid",
        "guide": (
            "'N tips for visiting <destination>' (or mistakes to avoid). Hook title first; each tip is a short 'title' "
            "overlay over a supporting visual, explained by narration. Keep tips general and practical; do not invent "
            "prices, opening hours or rules unless the user provided them. End with a CTA."
        ),
    },
    "food": {
        "label": "Food guide",
        "guide": (
            "'What to eat in <destination>': one segment per dish/food spot recognised in the footage, each with a "
            "'location' or 'title' overlay naming it and an optional 'fact' card. Hook title first, CTA last."
        ),
    },
}

DEFAULT_CTA = "Save this for your next trip!"


def template_guide(key: str) -> str:
    return TEMPLATES.get(key, TEMPLATES["free"])["guide"]
