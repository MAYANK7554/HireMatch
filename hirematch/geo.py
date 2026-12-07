"""Location names: map spellings to one city, and nearby cities to one metro area."""
from __future__ import annotations

import re

CITY_ALIASES = {
    "bengaluru": ["bengaluru", "bangalore", "blr"],
    "gurugram": ["gurugram", "gurgaon"],
    "noida": ["noida", "greater noida"],
    "delhi": ["new delhi", "delhi"],
    "mumbai": ["mumbai", "bombay", "navi mumbai", "thane"],
    "pune": ["pune"],
    "hyderabad": ["hyderabad", "secunderabad"],
    "chennai": ["chennai", "madras"],
    "kolkata": ["kolkata", "calcutta"],
    "ahmedabad": ["ahmedabad"],
    "jaipur": ["jaipur"],
    "kochi": ["kochi", "cochin"],
    "chandigarh": ["chandigarh", "mohali"],
    "indore": ["indore"],
    "new york": ["new york", "nyc"],
    "san francisco": ["san francisco", "sf bay area", "bay area"],
    "london": ["london"],
    "singapore": ["singapore"],
}

# Cities a person can usually commute between count as the same place.
METRO = {"gurugram": "delhi ncr", "noida": "delhi ncr", "delhi": "delhi ncr"}

REMOTE_PAT = re.compile(r"\b(remote|work from home|wfh|anywhere)\b", re.I)


def find_cities(text: str) -> list[str]:
    found: dict[str, None] = {}
    low = text.lower()
    for city, aliases in CITY_ALIASES.items():
        for a in sorted(aliases, key=len, reverse=True):
            if re.search(rf"\b{re.escape(a)}\b", low):
                found.setdefault(city, None)
                break
    if "delhi ncr" in low or re.search(r"\bncr\b", low):
        found.setdefault("delhi", None)
    return list(found)


def normalize_city(name: str) -> str:
    cities = find_cities(name)
    return cities[0] if cities else name.strip().lower()


def metro(name: str) -> str:
    c = normalize_city(name)
    return METRO.get(c, c)


def metros(location: str) -> set[str]:
    """Every metro area a location mentions: 'Hyderabad, Mumbai (All Areas)' -> {'hyderabad', 'mumbai'}."""
    cities = find_cities(location)
    if cities:
        return {METRO.get(c, c) for c in cities}
    return {location.strip().lower()} if location.strip() else set()


def mentions_remote(text: str) -> bool:
    return bool(REMOTE_PAT.search(text))
