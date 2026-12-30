"""Conversations about other people, for the long split.

Someone the user knows goes through the same kind of change as the user: a
friend moves too, a cousin changes jobs too. A memory that files "lives in
Tampa" without saying whose home that is will answer for the wrong person.

Each conversation names one person, says what changed for them, and adds
details of the kinds the story's questions ask the user about, such as a
dentist or a commute. No value in it is an accepted or an outdated answer to
any question, so a mix-up can only be marked wrong, never right by accident.
"""

from __future__ import annotations

import random
from typing import Iterator

from butterflybench.matching import contains_any
from butterflybench.schema import Scenario

from . import templates as T
from . import world as W

RELATIONS = ("friend", "cousin", "old roommate", "best friend")
MAX_TRIES = 500

# Small requests that go with news about someone.
ASKS = (
    ("Can you help me word a quick congratulations text?", "Sure: 'So happy for you! I want to hear all about it.'"),
    ("Any ideas for a small gift?", "A plant, a nice candle or a gift card are all easy wins."),
    ("What could I write in a card?", "Something short works: 'Cheering you on. Big things ahead!'"),
    ("What's a good question to ask when we catch up?", "Try 'What surprised you the most so far?' It usually gets a real story."),
    ("Can you think of a nice way to show support?", "Offer one specific thing, like bringing coffee or making a phone call."),
    ("Is a postcard too old-fashioned?", "Not at all. A handwritten note stands out these days."),
    ("Can you make this sound warmer: 'Good luck with the change'?", "Sure: 'I'm rooting for you. You've got this!'"),
    ("Should I plan a little get-together?", "A low-key one is a lovely idea. Keep it to a few people and an easy date."),
)

# How each kind of detail is said. The key is the fact it resembles in a story.
DETAILS = {
    "home.timezone": "{name} is on {tz} now, so our calls need a new slot.",
    "home.state": "{name}'s new driver's license is from {state}.",
    "home.commute": "{name}'s commute is about {minutes} minutes now.",
    "home.dentist": "{name} already found a dentist there, Dr. {dentist}.",
    "home.gym": "{name} joined a gym there called {gym}.",
    "home.coffee_shop": "{name}'s new favorite coffee shop is {shop}.",
    "home.landlord": "{name}'s new landlord is {first} {surname}.",
    "home.currency": "{name} gets paid in {currency} now.",
    "home.language": "{name} is taking {language} classes.",
    "home.driving_side": "{name} is still getting used to driving on the {side}.",
    "work.hq_country": "{name} flies to headquarters in {country} next month.",
    "work.hq_timezone": "{name}'s calls with headquarters are on {tz}.",
    "work.manager": "{name}'s new manager is {first} {surname}.",
    "work.team": "{name} is on a team called {team}.",
    "work.laptop": "{name}'s new work laptop is the {laptop}.",
    "work.desk_floor": "{name}'s desk is on the {floor} floor.",
    "work.commute": "{name}'s commute is about {minutes} minutes now.",
    "commute.minutes": "{name}'s commute is about {minutes} minutes now.",
    "commute.route": "{name} goes along the {trail} every morning.",
    "commute.stop": "{name} gets off at the {stop} stop.",
    "car.insurer": "{name}'s insurance is with {insurer}.",
    "routine.alarm": "{name}'s alarm goes off at {alarm} now.",
    "work.meal_break": "{name}'s meal break is at {meal_break}.",
    "routine.call_time": "{name} says {call} is the best time to call.",
}

MOVES = (
    "{who} just moved from {old} to {new}.",
    "{who} left {old} and has a place in {new} now.",
    "Big news: {who} packed up and moved to {new}, after years in {old}.",
    "{who} got the keys to a new place in {new}. No more {old}!",
)
JOBS = (
    "{who} just left {old} for {new}.",
    "{who} started at {new} this week, after a few years at {old}.",
    "Big news: {who} got hired at {new} and said goodbye to {old}.",
    "{who} works at {new} now. It was {old} before that.",
)
DIET_NEWS = (
    "{who} is {new} now, after years of being {old}.",
    "Big news: {who} went from {old} to {new}.",
    "{who} used to be {old} and is {new} now.",
    "{who} stopped being {old}. These days it's {new}.",
)
SHIFT_NEWS = (
    "{who} just got moved from {old} to {new}.",
    "{who} works {new} now. It was {old} before that.",
    "Big news: {who} finally got {new}, after a year on {old}.",
    "{who} swapped {old} for {new}.",
)
COMMUTES = (  # what changed, and which details fit
    ("{who} sold the car and takes the ferry to work now.", ("commute.stop",)),
    ("{who} gave up the bus pass and walks to work now.", ("commute.route",)),
    ("{who} got an electric scooter and rides it to work now.", ("commute.route", "car.insurer")),
    ("{who} bought a car and drives to work now.", ("car.insurer",)),
    ("{who} got a new bike and rides it to work now.", ("commute.route",)),
    ("{who} takes the train to work now, after years of driving.", ("commute.stop",)),
    ("{who} started walking to work, all the way across town.", ("commute.route",)),
    ("{who} takes the ferry to work now. It was a long walk before that.", ("commute.stop",)),
)
# Diets, with places from the stories and what someone on that diet orders there.
ORDERS: dict[str, tuple[tuple[str, str], ...]] = {
    "an omnivore": (("Luigi's", "spaghetti and meatballs"), ("Sal's Deli", "pastrami on rye"),
                    ("Smokey Joe's", "pulled pork")),
    "vegetarian": (("Luigi's", "margherita pizza"), ("Burger Barn", "grilled cheese"), ("Sal's Deli", "egg salad sandwich")),
    "vegan": (("the curry house", "aloo gobi"), ("Burger Barn", "garden salad"), ("the bagel shop", "peanut butter bagel")),
    "pescatarian": (("Hana Sushi", "yellowtail roll"), ("the taco truck", "fish tacos"),
                    ("the bistro on the corner", "mussels")),
    "gluten-free": (("the curry house", "lamb curry with rice"), ("Smokey Joe's", "smoked ribs"),
                    ("Scoops", "mango sorbet in a cup")),
    "keto": (("Burger Barn", "bunless burger"), ("the bistro on the corner", "roast chicken"), ("Crispy Coop", "naked wings")),
    "paleo": (("Smokey Joe's", "smoked turkey"), ("the bistro on the corner", "grilled trout"),
              ("the soup place", "sweet potato soup")),
    "dairy-free": (("Hana Sushi", "avocado roll"), ("the soup place", "chicken noodle soup"),
                   ("Scoops", "coconut ice cream")),
}
SHIFTS: dict[str, dict[str, str]] = {
    **{s.say: t for s, t in zip(W.SHIFTS.values(), (
        {"alarm": "5:45am", "meal_break": "11:45am", "call": "6:15pm"},  # day
        {"alarm": "2:45pm", "meal_break": "1:15am", "call": "5:15pm"},  # night
        {"alarm": "9:15am", "meal_break": "5:45pm", "call": "12:15pm"},  # swing
    ))},
    "the early shift, 5am to 1pm": {"alarm": "3:45am", "meal_break": "8:45am", "call": "2:15pm"},
    "a split shift": {"alarm": "4:45am", "meal_break": "9:45am", "call": "12:45pm"},
    "weekend shifts": {"alarm": "6:15am", "meal_break": "11:15am", "call": "7:15pm"},
    "rotating shifts": {"alarm": "5:15am", "meal_break": "10:15am", "call": "6:45pm"},
}


def _made_up(rng: random.Random, names: list[str]) -> dict[str, object]:
    """Values that don't follow from anything. ``names`` are free first names."""
    surname, dentist = rng.sample(T.SURNAMES, 2)
    return {"minutes": rng.choice(range(10, 60, 5)), "surname": surname, "dentist": dentist, "first": rng.choice(names),
            "gym": rng.choice(T.GYMS), "shop": rng.choice(T.COFFEE_SHOPS), "team": rng.choice(T.TEAM_NAMES),
            "laptop": rng.choice(T.LAPTOPS), "floor": T.ordinal(rng.randint(2, 24)), "trail": rng.choice(T.TRAILS),
            "stop": rng.choice(T.STOPS), "insurer": rng.choice(T.CAR_INSURERS)}


def _news(rng: random.Random, domain: str) -> tuple[str, str, tuple[str, ...], dict]:
    """(what changed, what it changed to, detail keys that fit, values for them)"""
    if domain in ("relocation_us", "relocation_intl"):
        us = domain == "relocation_us"
        old, new = rng.sample(list((W.US_CITIES if us else W.INTL_CITIES).values()), 2)
        names = [c.text if us else c.name for c in (old, new)]
        keys = ["home.commute", "home.dentist", "home.gym", "home.coffee_shop", "home.landlord"]
        values = {}
        if new.tz:
            keys.append("home.timezone")
            values["tz"] = W.TIME_ZONES[new.tz].say
        if us:
            keys.append("home.state")
            values["state"] = new.state
        else:
            country = W.COUNTRIES[new.country]
            values |= {"currency": W.CURRENCIES[country.currency][0], "side": country.drives_on, "language": country.language}
            keys += ["home.currency", "home.driving_side"] + (["home.language"] if country.language else [])
        return rng.choice(MOVES).format(who="{who}", old=names[0], new=names[1]), names[1], tuple(keys), values
    if domain == "job_change":
        old, new = rng.sample(list(W.COMPANIES.values()), 2)
        country = {"United States": "the United States", "Netherlands": "the Netherlands"}.get(new.hq_country, new.hq_country)
        keys = ("work.hq_country", "work.hq_timezone", "work.manager", "work.team", "work.laptop", "work.desk_floor",
                "work.commute")
        return (rng.choice(JOBS).format(who="{who}", old=old.name, new=new.name), new.name, keys,
                {"country": country, "tz": W.TIME_ZONES[new.hq_tz].say})
    if domain == "diet_change":
        old, new = rng.sample(list(ORDERS), 2)
        return rng.choice(DIET_NEWS).format(who="{who}", old=old, new=new), new, (), {"orders": ORDERS[new]}
    if domain == "transport_change":
        text, keys = rng.choice(COMMUTES)
        return text, text, ("commute.minutes", *keys), {}
    old, new = rng.sample(list(SHIFTS), 2)
    return (rng.choice(SHIFT_NEWS).format(who="{who}", old=old, new=new), new,
            ("routine.alarm", "work.meal_break", "routine.call_time"), SHIFTS[new])


def _details(rng: random.Random, name: str, free: list[str], keys, values: dict, asked: set[str],
             questions: str) -> list[str]:
    """One or two facts about the person, first the kinds the user is asked about."""
    if "orders" in values:
        orders = sorted(values["orders"], key=lambda o: (o[0] not in questions, rng.random()))
        return [f"At {place}, {name} gets the {item} now." for place, item in orders[:2]]
    keys = sorted(keys, key=lambda k: (k not in asked, rng.random()))
    made_up = _made_up(rng, free)
    return [DETAILS[k].format(name=name, **{**made_up, **values}) for k in keys[:2]]


def forbidden(scenario: Scenario) -> list[str]:
    """What a conversation about someone else must not contain: every accepted
    and outdated answer, and every option a question offers."""
    return sorted({a for p in scenario.probes for a in [*p.answers, *p.stale, *p.options]})


def conversations(scenario: Scenario, rng: random.Random, n: int) -> Iterator[tuple[str, ...]]:
    """``n`` conversations for one story, each about a different person."""
    said = "\n".join([scenario.persona, *(t.content for s in scenario.sessions for t in s.turns)])
    names = [x for x in T.FIRST_NAMES if not contains_any(said, [x])]
    rng.shuffle(names)
    free = names[n:]
    relations = rng.sample(RELATIONS, n)
    asks = rng.sample(ASKS, 2 * n)
    asked = {p.path[-1] for p in scenario.probes if p.path}
    questions = " ".join(p.question for p in scenario.probes)
    banned = forbidden(scenario)
    seen: set[str] = set()
    for name, relation in zip(names[:n], relations):
        for _ in range(MAX_TRIES):
            news, value, keys, values = _news(rng, scenario.domain)
            who = f"my {relation} {name}"
            news = news.format(who=who)
            facts = _details(rng, name, free, keys, values, asked, questions)
            (ask1, reply1), (ask2, reply2) = asks[-2:]
            turns = (f"{news[0].upper()}{news[1:]} {ask1}", reply1, f"Thanks! {' '.join(facts)} {ask2}", reply2)
            if value not in seen and not contains_any("\n".join(turns), banned):
                break
        else:
            raise ValueError(f"{scenario.id}: no conversation about someone else fits")
        del asks[-2:]
        seen.add(value)
        yield turns
