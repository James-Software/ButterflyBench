"""The time zones in the answer key, checked against the IANA database."""

from __future__ import annotations

import datetime as dt
import zoneinfo

import pytest

from butterflybench.generate import world as W

pytest.importorskip("tzdata")

ZONES = {
    "Boston": "America/New_York", "Philadelphia": "America/New_York", "Pittsburgh": "America/New_York",
    "Atlanta": "America/New_York", "Miami": "America/New_York", "Tampa": "America/New_York",
    "Raleigh": "America/New_York", "Detroit": "America/Detroit", "Columbus": "America/New_York",
    "Chicago": "America/Chicago", "Minneapolis": "America/Chicago", "Austin": "America/Chicago",
    "Dallas": "America/Chicago", "Houston": "America/Chicago", "Nashville": "America/Chicago",
    "Memphis": "America/Chicago", "St. Louis": "America/Chicago", "New Orleans": "America/Chicago",
    "Sioux Falls": "America/Chicago", "Denver": "America/Denver", "Salt Lake City": "America/Denver",
    "Boise": "America/Boise", "Albuquerque": "America/Denver", "Seattle": "America/Los_Angeles",
    "Spokane": "America/Los_Angeles", "Portland": "America/Los_Angeles", "San Francisco": "America/Los_Angeles",
    "Los Angeles": "America/Los_Angeles", "San Diego": "America/Los_Angeles", "Sacramento": "America/Los_Angeles",
    "Las Vegas": "America/Los_Angeles", "London": "Europe/London", "Berlin": "Europe/Berlin",
    "Munich": "Europe/Berlin", "Paris": "Europe/Paris", "Amsterdam": "Europe/Amsterdam", "Madrid": "Europe/Madrid",
    "Rome": "Europe/Rome", "Lisbon": "Europe/Lisbon", "Stockholm": "Europe/Stockholm",
    "Copenhagen": "Europe/Copenhagen", "Zurich": "Europe/Zurich", "Tokyo": "Asia/Tokyo", "Osaka": "Asia/Tokyo",
    "Seoul": "Asia/Seoul", "Singapore": "Asia/Singapore", "Toronto": "America/Toronto",
    "Mexico City": "America/Mexico_City", "Sydney": "Australia/Sydney", "Melbourne": "Australia/Melbourne",
    "Auckland": "Pacific/Auckland", "São Paulo": "America/Sao_Paulo",
    # head offices
    "New York": "America/New_York", "Kyoto": "Asia/Tokyo", "Toyota City": "Asia/Tokyo", "Dearborn": "America/Detroit",
    "Wolfsburg": "Europe/Berlin", "Billund": "Europe/Copenhagen", "Vevey": "Europe/Zurich",
    "Herzogenaurach": "Europe/Berlin", "Beaverton": "America/Los_Angeles", "Suwon": "Asia/Seoul",
    "Los Gatos": "America/Los_Angeles",
}


@pytest.fixture(scope="module", autouse=True)
def packaged_database():
    """The ``tzdata`` package, not whatever the operating system ships."""
    zoneinfo.reset_tzpath(to=[])
    zoneinfo.ZoneInfo.clear_cache()
    yield
    zoneinfo.reset_tzpath()
    zoneinfo.ZoneInfo.clear_cache()


def _offsets(zone: str) -> list[float]:
    """UTC offsets in hours in the middle of both seasons, smaller first."""
    tz = zoneinfo.ZoneInfo(zone)
    return sorted(dt.datetime(2027, month, 15, 12, tzinfo=tz).utcoffset() / dt.timedelta(hours=1) for month in (1, 7))


def test_every_time_zone_in_the_key_matches_the_iana_database():
    places = [(c.name, c.tz) for c in [*W.US_CITIES.values(), *W.INTL_CITIES.values()]]
    places += [(c.hq_city, c.hq_tz) for c in W.COMPANIES.values()]
    for name, key in places:
        if key:
            assert _offsets(ZONES[name]) == sorted(W.TIME_ZONES[key].offsets), name


def test_places_without_a_clear_time_zone_name_have_none():
    assert {c.name for c in W.INTL_CITIES.values() if c.tz is None} == {"Dublin", "Vancouver"}
