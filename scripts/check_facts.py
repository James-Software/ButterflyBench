"""Compares the fact tables with Wikidata: python scripts/check_facts.py

Looks up every country, city and company of ``butterflybench.generate.world`` by
its English Wikipedia title and prints each fact that Wikidata doesn't confirm:
a country's currency, driving side and language, a city's country or state, and
a company's head-office country. Wikidata is edited by hand too, so a line here
is something to look into, not proof of a mistake. Time zones are checked
against the IANA database in ``tests/test_facts.py``.

Needs network access and no key. Exit code 1 when something isn't confirmed.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from butterflybench.generate import world as W

API = "https://www.wikidata.org/w/api.php"
TITLES = {  # Wikipedia titles that differ from the name in the tables
    "UK": "United Kingdom", "Ireland": "Republic of Ireland", "Portland": "Portland, Oregon",
    "Columbus": "Columbus, Ohio", "Spokane": "Spokane, Washington", "Raleigh": "Raleigh, North Carolina",
    "Sioux Falls": "Sioux Falls, South Dakota", "Albuquerque": "Albuquerque, New Mexico",
    "Memphis": "Memphis, Tennessee", "Nashville": "Nashville, Tennessee", "Tampa": "Tampa, Florida",
    "Boise": "Boise, Idaho", "Sacramento": "Sacramento, California", "Austin": "Austin, Texas",
    "Heineken": "Heineken N.V.", "Ford": "Ford Motor Company", "Lego": "The Lego Group",
    "Nestlé": "Nestlé", "Nike": "Nike, Inc.", "Samsung": "Samsung Electronics", "Ericsson": "Ericsson",
    "Georgia": "Georgia (U.S. state)", "Washington": "Washington (state)",
}
CURRENCY, DRIVES, LANGUAGE, COUNTRY, INSIDE, HEAD_OFFICE = "P38", "P1622", "P37", "P17", "P131", "P159"


def fetch(by: str, values: list[str]) -> dict[str, dict]:
    """Entities by "titles" or "ids", 50 at a time."""
    def batch(i: int) -> dict[str, dict]:
        query = {"action": "wbgetentities", "format": "json", "props": "labels|claims|sitelinks", "languages": "en",
                 "sitefilter": "enwiki", by: "|".join(values[i:i + 50])}
        if by == "titles":
            query["sites"] = "enwiki"
        req = urllib.request.Request(f"{API}?{urllib.parse.urlencode(query)}", headers={"User-Agent": "fact-check/1.0"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    reply = json.load(r)
                if "entities" in reply:
                    break
            except OSError as exc:
                reply = {"error": str(exc)}
            time.sleep(5 * (attempt + 1))
        else:
            raise SystemExit(f"Wikidata didn't answer: {reply.get('error')}")
        return reply["entities"]

    with ThreadPoolExecutor(3) as pool:
        return {k: e for part in pool.map(batch, range(0, len(values), 50)) for k, e in part.items()}


def claims(entity: dict, prop: str) -> list[str]:
    """Ids of a property's current values (the preferred ones, when marked)."""
    found = [c for c in entity.get("claims", {}).get(prop, [])
             if c["rank"] != "deprecated" and "P582" not in c.get("qualifiers", {})  # has no end date
             and c["mainsnak"].get("datavalue")]
    preferred = [c for c in found if c["rank"] == "preferred"]
    return [c["mainsnak"]["datavalue"]["value"]["id"] for c in preferred or found]


def main() -> int:
    names = [*W.COUNTRIES, *W.US_CITIES, *W.INTL_CITIES, *W.COMPANIES]
    title = {n: TITLES.get(n, n) for n in names}
    entities = fetch("titles", sorted(set(title.values())))
    by_title = {e["sitelinks"]["enwiki"]["title"]: e for e in entities.values() if e.get("sitelinks")}
    missing = sorted(n for n, t in title.items() if t not in by_title)

    # What the countries, cities and companies point to, then the places those lie in.
    known = {e["id"]: e for e in by_title.values()}
    newest, follow = known, (CURRENCY, DRIVES, LANGUAGE, COUNTRY, INSIDE, HEAD_OFFICE)
    for _ in range(3):
        wanted = {i for e in newest.values() for p in follow for i in claims(e, p)} - set(known)
        if not wanted:
            break
        newest = fetch("ids", sorted(wanted))
        known.update(newest)
        follow = (COUNTRY, INSIDE)

    def label(i: str) -> str:
        return known.get(i, {}).get("labels", {}).get("en", {}).get("value", i)

    def values(name: str, prop: str) -> list[str]:
        return [label(i) for i in claims(by_title[title[name]], prop)]

    def above(i: str, depth: int = 4) -> set[str]:
        """Names of the places an entity lies in."""
        e = known.get(i, {})
        up = claims(e, INSIDE) + claims(e, COUNTRY) if e else []
        return {label(i)}.union(*(above(u, depth - 1) for u in up)) if depth else {label(i)}

    problems: list[str] = [f"{n}: no Wikidata entry under {title[n]!r}" for n in missing]

    def check(name: str, what: str, ours: str, theirs) -> None:
        ok = any(ours.lower() in t.lower() or t.lower() in ours.lower() for t in theirs)
        if not ok:
            problems.append(f"{name}: {what} is {ours} here, {', '.join(sorted(theirs)) or 'nothing'} on Wikidata")

    currency = {"GBP": "pound sterling", "EUR": "euro", "JPY": "yen", "KRW": "won", "CAD": "Canadian dollar",
                "AUD": "Australian dollar", "MXN": "Mexican peso", "SGD": "Singapore dollar", "NZD": "New Zealand dollar",
                "CHF": "Swiss franc", "SEK": "Swedish krona", "DKK": "Danish krone", "BRL": "real"}
    long_country = {"UK": "United Kingdom", "Netherlands": "Netherlands", "Denmark": "Denmark"}
    n = 0
    for c in W.COUNTRIES.values():
        if c.name in missing:
            continue
        check(c.name, "the currency", currency[c.currency], values(c.name, CURRENCY))
        check(c.name, "the driving side", c.drives_on, values(c.name, DRIVES))
        n += 2
        if c.language:
            check(c.name, "the language", c.language, values(c.name, LANGUAGE))
            n += 1
    for city in [*W.US_CITIES.values(), *W.INTL_CITIES.values()]:
        if city.name in missing:
            continue
        us = isinstance(city, W.USCity)
        ours = city.state if us else long_country.get(city.country, city.country)
        check(city.name, "the state" if us else "the country", ours, above(by_title[title[city.name]]["id"]))
        n += 1
    for co in W.COMPANIES.values():
        if co.name in missing or not co.hq_country:
            continue
        offices = claims(by_title[title[co.name]], HEAD_OFFICE)
        around = set().union(*(above(i) for i in offices)) | set(values(co.name, COUNTRY))
        check(co.name, "the head-office country", co.hq_country, around)
        n += 1
    print(f"{n} facts looked up, {len(problems)} not confirmed")
    for p in problems:
        print("  " + p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
