"""One story builder per domain.

A builder picks the root values for a scenario (old value A, and depending on
the update style an intermediate B, a final C, or an abandoned plan X), works
out every dependent fact from the world tables, and returns a ``Story``: the
background statements, the update sessions, and candidate probes. The
assembler in ``build.py`` adds stable facts and filler, picks how many probes
to keep, and turns it all into a ``Scenario``.

Gold and stale values per style:

* explicit / implicit  A -> C. Gold = f(C); stale = f(A) (stated in background).
* chain                A -> B -> C. Gold = f(C); stale = f(A) plus f(B) when
                       f(B) differs from f(C).
* reversal             A, plans X, plan cancelled. Gold = f(A) (stated);
                       stale = f(X). Invalidated facts become "reversal-kept"
                       stable facts, because the old values hold again.

A dependent whose gold would overlap a stale value (same time zone after a
move, same currency, a Dublin -> London emergency number) is dropped, and a
builder returns ``None`` when too few dependents survive, so the caller can
draw new roots.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Sequence

from butterflybench.matching import contains
from butterflybench.validate import alias_overlaps

from . import templates as T
from . import world as W

FORCED = "forced-choice"


@dataclass
class Val:
    ident: object
    aliases: tuple[str, ...]
    text: str  # how the value is said in a sentence or offered as an option


@dataclass
class Dep:
    """A dependent fact: stated in background, probed after the change."""

    key: str
    kind: str  # "ripple" or "invalidated"
    hop: int
    statement: str
    question: str
    answers: list[str]
    stale: list[str]
    stated: list[str]  # aliases of the value stated in background
    path: list[str]
    note: str = ""
    group: str = ""  # dependents sharing a group are never used together
    options: list[str] = field(default_factory=list)  # forced-choice options named in the question


@dataclass
class Story:
    domain: str
    style: str
    root_key: str
    root_statement: str
    direct_question: str
    gold_root: list[str]
    stale_root: list[str]
    updates: list[list[str]]  # each update session: alternating user/assistant turns
    deps: list[Dep]
    tags: list[str] = field(default_factory=list)
    exclude_stables: set[str] = field(default_factory=set)
    prefer_stables: tuple[str, ...] = ()
    names_used: set[str] = field(default_factory=set)


@dataclass
class Roots:
    A: object
    B: object = None
    C: object = None
    X: object = None


# ---------------------------------------------------------------- helpers


def _same(a: Val, b: Val) -> bool:
    return a.ident == b.ident or bool(alias_overlaps(a.aliases, b.aliases))


def _opt(v: Val) -> str:
    """The short token that names this value as an option in a question: the
    first alias that appears in the option text."""
    for a in v.aliases:
        if contains(v.text, a):
            return a
    return v.text


def minutes_aliases(n: int) -> list[str]:
    """Ways to say a duration in minutes; the first is the one stated."""
    return [f"{n} minutes", f"{n} min", f"{n} mins", f"{n}-minute"]


def _dedupe(xs: Sequence[str]) -> list[str]:
    out: list[str] = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out


def pick_roots(rng: random.Random, style: str, pool: Sequence, ok: Callable[[object, object], bool] | None = None,
               tries: int = 200) -> Roots | None:
    """Draw distinct roots. ``ok(old, new)`` filters allowed transitions."""
    ok = ok or (lambda a, b: a != b)
    for _ in range(tries):
        if style == "chain":
            a, b, c = rng.sample(list(pool), 3)
            if ok(a, b) and ok(b, c) and ok(a, c):
                return Roots(A=a, B=b, C=c)
        elif style == "reversal":
            a, x = rng.sample(list(pool), 2)
            if ok(a, x):
                return Roots(A=a, X=x)
        else:
            a, c = rng.sample(list(pool), 2)
            if ok(a, c):
                return Roots(A=a, C=c)
    return None


def gold_stale(style: str, r: Roots, f: Callable[[object], Val | None],
               pair_ok: Callable[[object, object], bool] | None = None):
    """Return (stated, gold, stale_primary, stale_aliases) or None.

    ``stated`` is f(A). ``pair_ok(stale_root, gold_root)`` can veto a pair."""
    a = f(r.A)
    if a is None:
        return None
    if style == "reversal":
        x = f(r.X)
        if x is None or _same(a, x):
            return None
        if pair_ok and not pair_ok(r.X, r.A):
            return None
        return a, a, x, list(x.aliases)
    c = f(r.C)
    if c is None or _same(a, c):
        return None
    if pair_ok and not pair_ok(r.A, r.C):
        return None
    stale = list(a.aliases)
    if style == "chain":
        b = f(r.B)
        if b is not None and not _same(b, c):
            if pair_ok and not pair_ok(r.B, r.C):
                return None
            stale += list(b.aliases)
    return a, c, a, _dedupe(stale)


def ripple(style: str, r: Roots, f, *, key: str, hop: int, statements: Sequence[str], questions: Sequence[str],
           path: list[str], rng: random.Random, forced: bool = False, why: str = "", pair_ok=None,
           group: str = "", options: Sequence[str] | None = None, **fmt) -> Dep | None:
    """Build a ripple dependent. Statements are formatted with {v} = stated value
    text; forced-choice questions with {a}/{b} = the two options (shuffled).
    A forced-choice question that lists its options literally (left or right;
    breakfast, lunch, or dinner) passes them as ``options``."""
    gs = gold_stale(style, r, f, pair_ok)
    if gs is None:
        return None
    stated, gold, stale_primary, stale = gs
    statement = rng.choice(statements).format(v=stated.text, **fmt)
    opt_tokens: list[str] = []
    if forced:
        pair = [gold, stale_primary]
        rng.shuffle(pair)
        question = rng.choice(questions).format(a=pair[0].text, b=pair[1].text, **fmt)
        opt_tokens = list(options) if options else [_opt(v) for v in pair]
        note = f"{FORCED}; {why}" if why else FORCED
    else:
        question = rng.choice(questions).format(**fmt)
        note = why
    return Dep(key=key, kind="ripple", hop=hop, statement=statement, question=question,
               answers=list(gold.aliases), stale=stale, stated=list(stated.aliases), path=path, note=note,
               group=group, options=opt_tokens)


def invalid(*, key: str, statement: str, question: str, stale: Sequence[str], path: list[str], hop: int = 1,
            note: str = "", group: str = "", stated: Sequence[str] | None = None) -> Dep:
    """``stated`` (default: all of ``stale``) is what retrieval should show as
    stale context; it can be narrower than the scoring aliases."""
    return Dep(key=key, kind="invalidated", hop=hop, statement=statement, question=question, answers=[],
               stale=list(stale), stated=list(stated if stated is not None else stale), path=path, note=note,
               group=group)


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _followup(rng) -> tuple[str, str]:
    """A follow-up exchange not yet used in this scenario (tracked on the rng)."""
    used = rng.__dict__.setdefault("rb_used_followups", set())
    pool = [f for f in T.UPDATE_FOLLOWUPS if f[0] not in used] or list(T.UPDATE_FOLLOWUPS)
    f = rng.choice(pool)
    used.add(f[0])
    return f


def _turns(rng, user: str, ack: str, reply_pool: Sequence[str] | None = None) -> list[str]:
    turns = [user, ack]
    if reply_pool:
        follow_u, follow_a = _followup(rng)
        turns += [rng.choice(reply_pool) + " " + follow_u, follow_a]
    elif rng.random() < 0.5:
        follow_u, follow_a = _followup(rng)
        turns += [follow_u, follow_a]
    return turns


def _implicit(rng, pool: Sequence[str], replies: dict[int, str], **fmt) -> list[str]:
    i = rng.randrange(len(pool))
    return [pool[i].format(**fmt), replies[i].format(**fmt)]


def _names(rng: random.Random, used: set[str], pool: Sequence[str]) -> str:
    choices = [n for n in pool if n not in used]
    name = rng.choice(choices)
    used.add(name)
    return name


# ---------------------------------------------------------------- shared update shapes


def relocation_updates(rng, style, r: Roots, name, place) -> list[list[str]]:
    old = name(r.A)
    if style == "explicit":
        new = name(r.C)
        return [_turns(rng, rng.choice(T.MOVE_EXPLICIT).format(old=old, new=new),
                       rng.choice(T.MOVE_EXPLICIT_ACK).format(new=new), T.MOVE_EXPLICIT_REPLY)]
    if style == "implicit":
        new = name(r.C)
        return [_implicit(rng, T.MOVE_IMPLICIT, T.MOVE_IMPLICIT_REPLY, old=old, new=new, place=place(r.C))]
    if style == "reversal":
        x = name(r.X)
        return [_turns(rng, rng.choice(T.MOVE_REVERSAL_A).format(x=x), rng.choice(T.MOVE_REVERSAL_A_ACK).format(x=x)),
                _turns(rng, rng.choice(T.MOVE_REVERSAL_B).format(x=x, old=old),
                       rng.choice(T.MOVE_REVERSAL_B_ACK).format(old=old))]
    mid, new = name(r.B), name(r.C)
    return [_turns(rng, rng.choice(T.MOVE_EXPLICIT).format(old=old, new=mid),
                   rng.choice(T.MOVE_EXPLICIT_ACK).format(new=mid)),
            _turns(rng, rng.choice(T.MOVE_CHAIN_B).format(mid=mid, new=new),
                   rng.choice(T.MOVE_CHAIN_B_ACK).format(new=new))]


def relocation_root(style, r, aliases) -> tuple[list[str], list[str]]:
    if style == "reversal":
        return list(aliases(r.A)), list(aliases(r.X))
    stale = list(aliases(r.A)) + (list(aliases(r.B)) if style == "chain" else [])
    return list(aliases(r.C)), _dedupe(stale)


def local_invalidated(rng, used: set[str], root_key: str) -> list[Dep]:
    """Location-bound facts that a move invalidates."""
    n = rng.choice((15, 20, 25, 30, 35, 40, 45, 50))
    dentist = _names(rng, used, T.SURNAMES)
    gym = rng.choice(T.GYMS)
    shop = rng.choice(T.COFFEE_SHOPS)
    lf, ll = _names(rng, used, T.FIRST_NAMES), _names(rng, used, T.SURNAMES)
    return [
        invalid(key="home.commute", path=[root_key, "home.commute"],
                statement=rng.choice(("My commute is about {n} minutes each way.",
                                      "Getting to work takes me about {n} minutes.",
                                      "My commute is a pretty easy {n} minutes.")).format(n=n),
                question=rng.choice(("How long is my commute these days?", "About how long does my commute take?")),
                stale=minutes_aliases(n), stated=[f"{n} minutes"]),
        invalid(key="home.dentist", path=[root_key, "home.dentist"],
                statement=rng.choice(("My dentist is Dr. {d}, just down the street.",
                                      "I see Dr. {d} for dental stuff; the office is a short walk away.")).format(d=dentist),
                question=rng.choice(("Who's my dentist?", "What's the name of my dentist?")),
                stale=[f"Dr. {dentist}", dentist]),
        invalid(key="home.gym", path=[root_key, "home.gym"],
                statement=rng.choice(("I work out at {g}, a few blocks from my apartment.",
                                      "My gym is {g}, close to my place.")).format(g=gym),
                question=rng.choice(("Which gym do I go to?", "What's the name of my gym?")),
                stale=[gym]),
        invalid(key="home.coffee", path=[root_key, "home.coffee_shop"],
                statement=rng.choice(("My favorite coffee shop is {s}; it's on my block.",
                                      "I get my morning coffee at {s}, two doors down from my building.")).format(s=shop),
                question=rng.choice(("What's my favorite neighborhood coffee shop?",
                                     "Where do I usually get my morning coffee near home?")),
                stale=[shop]),
        invalid(key="home.landlord", path=[root_key, "home.landlord"],
                statement=rng.choice(("My landlord, {f} {l}, is pretty responsive.",
                                      "My landlord is {f} {l}, who lives in the unit downstairs.")).format(f=lf, l=ll),
                question=rng.choice(("What's my landlord's name?", "Who is my landlord?")),
                stale=[f"{lf} {ll}", ll]),
    ]


TZ_STATEMENTS = (
    "I'm on {v}, so early calls with people in other time zones are rough.",
    "Just so you know, I'm on {v}.",
    "Everything on my calendar is in {v}.",
)
TZ_QUESTIONS = (
    "What time zone am I in now?",
    "My team wants a standup at 9am my time. Which time zone should I tell them?",
    "When I list my availability in an email, which time zone should I write?",
)


def tz_val(key: str | None) -> Val | None:
    if not key:
        return None
    tz = W.TIME_ZONES[key]
    return Val(tz.offsets, tz.aliases, tz.say)


# ---------------------------------------------------------------- relocation_us


def build_relocation_us(rng: random.Random, style: str, used: set[str]) -> Story | None:
    cities = list(W.US_CITIES.values())
    r = pick_roots(rng, style, cities)
    if r is None:
        return None
    root = "home.city"
    deps: list[Dep] = []
    d = ripple(style, r, lambda c: tz_val(c.tz), key="home.timezone", hop=1, statements=TZ_STATEMENTS,
               questions=TZ_QUESTIONS, path=[root, "home.timezone"], rng=rng, why="city -> time zone")
    deps += [d] if d else []
    # Cities written with their state in conversation ("Portland, Oregon")
    # give the state away, so the state probe is skipped and the wage-tax
    # probe loses a hop.
    def names_state(c) -> bool:
        return c is not None and bool(c.say) and c.state in c.say

    state_named = names_state(r.A if style == "reversal" else r.C)  # the gold city's state is in the text
    any_state_named = any(names_state(c) for c in (r.A, r.B, r.C, r.X))
    d = None if any_state_named else ripple(style, r, lambda c: Val(c.state, (c.state,), c.state), key="home.state", hop=1,
               statements=("I'm a {v} resident; I just renewed my driver's license.",
                           "I'm registered to vote in {v}.",
                           "For official paperwork, I'm a {v} resident."),
               questions=("I'm filling out a form that asks for my state of residence. What should I put?",
                          "Which state do I live in now?",
                          "For my voter registration, which state am I a resident of now?"),
               path=[root, "home.state"], rng=rng, why="city -> state")
    deps += [d] if d else []

    def tax(c: W.USCity) -> Val:
        if c.wage_tax:
            return Val(True, ("set aside",), "'set aside' (state income tax applies)")
        return Val(False, ("not taxed", "no state income tax", "doesn't tax wages", "does not tax wages"),
                   "'not taxed' (no state income tax on wages)")

    a_state = r.A.state
    taxed_stmts = (f"Every month I set aside money for {a_state} state income tax.",
                   "I always set aside a bit of each paycheck for state income tax.")
    untaxed_stmts = ("One perk of living here: my wages are not taxed by the state.",
                     f"Nice thing about {a_state}: wages are not taxed at the state level.")
    d = ripple(style, r, tax, key="home.wage_tax", hop=1 if state_named else 2,
               statements=taxed_stmts if r.A.wage_tax else untaxed_stmts,
               questions=("Budget check: which label fits my wages where I live now, {a} or {b}? "
                          "Answer with the label.",
                          "For my monthly budget, which applies to my wages these days: {a} or {b}? "
                          "Answer with the label."),
               path=[root, "home.state", "home.wage_tax"], rng=rng, forced=True,
               why="city -> state -> state income tax on wages" + ("; state named in conversation"
                                                                    if state_named else ""))
    deps += [d] if d else []
    if len(deps) < 2:
        return None
    deps += local_invalidated(rng, used, root)

    gold, stale = relocation_root(style, r, lambda c: c.aliases)

    def place(c):
        return f"{c.neighborhood}, {c.text}" if c.neighborhood else c.text

    root_stmt = rng.choice(("I live in {c}.", "Home for me is {c}.", "I've lived in {c} for a few years now.",
                            "I'm based in {c}.")).format(c=r.A.text)
    return Story(
        domain="relocation_us", style=style, root_key=root, root_statement=root_stmt,
        direct_question=rng.choice(("Which city do I live in now?", "Where am I living these days?",
                                    "What city should I put as my home city on this form?")),
        gold_root=gold, stale_root=stale, updates=relocation_updates(rng, style, r, lambda c: c.text, place),
        deps=deps, tags=[f"from:{r.A.name}", f"to:{(r.X if style == 'reversal' else r.C).name}"],
    )


# ---------------------------------------------------------------- relocation_intl


def _country_say(name: str) -> str:
    return {"UK": "the UK", "Netherlands": "the Netherlands"}.get(name, name)


def build_relocation_intl(rng: random.Random, style: str, used: set[str]) -> Story | None:
    cities = list(W.INTL_CITIES.values())
    r = pick_roots(rng, style, cities, ok=lambda a, b: a.country != b.country)
    if r is None:
        return None
    root = "home.city"
    country = lambda c: W.COUNTRIES[c.country]  # noqa: E731
    cands: list[Dep | None] = []
    cands.append(ripple(
        style, r, lambda c: None if alias_overlaps(c.aliases, country(c).aliases)
        else Val(c.country, country(c).aliases, _country_say(c.country)), key="home.country", hop=1,
        statements=("I've been living in {v} for a few years now.", "I moved to {v} a while back and love it."),
        questions=("Which country do I live in now?",
                   "A form is asking for my country of residence. What should I put?"),
        path=[root, "home.country"], rng=rng, why="city -> country"))
    cands.append(ripple(
        style, r, lambda c: Val(country(c).currency, W.CURRENCIES[country(c).currency],
                                W.CURRENCIES[country(c).currency][0]),
        key="home.currency", hop=2,
        statements=("My rent is paid in {v} every month.", "My salary comes in {v}, which keeps budgeting simple."),
        questions=("What currency will my rent be paid in now?", "Which currency should my budget spreadsheet use now?",
                   "When I get paid these days, which currency is it in?"),
        path=[root, "home.country", "home.currency"], rng=rng, why="city -> country -> currency"))
    cands.append(ripple(
        style, r, lambda c: Val(country(c).drives_on, (country(c).drives_on,), country(c).drives_on),
        key="home.driving_side", hop=2,
        statements=("I've gotten used to driving on the {v} here.", "Driving on the {v} feels totally normal to me now."),
        questions=("If I rent a car this weekend, which side of the road will I be driving on, left or right?",
                   "Quick check before my first drive here: do I keep left or keep right?"),
        path=[root, "home.country", "home.driving_side"], rng=rng, forced=True, options=("left", "right"),
        why="city -> country -> side of the road"))
    cands.append(ripple(
        style, r, lambda c: Val(country(c).language, (country(c).language,), country(c).language)
        if country(c).language else None,
        key="home.language", hop=2,
        statements=("I do all my errands in {v} these days.", "Day to day, everything here is in {v}."),
        questions=("What language do I mostly need for everyday errands now?",
                   "Which language do I use for daily life where I live now?"),
        path=[root, "home.country", "home.language"], rng=rng, why="city -> country -> main language"))
    cands.append(ripple(
        style, r, lambda c: Val(country(c).emergency, (country(c).emergency,), country(c).emergency)
        if country(c).emergency else None,
        key="home.emergency_number", hop=2,
        statements=("I saved the local emergency number, {v}, in my phone.",
                    "Good to know: the emergency number here is {v}. I wrote it on the fridge."),
        questions=("What's the local emergency number where I live now?",
                   "Which number should I call in an emergency where I live now?"),
        path=[root, "home.country", "home.emergency_number"], rng=rng,
        pair_ok=lambda old, new: W.emergency_ok(country(old), country(new)),
        why="city -> country -> emergency number"))
    cands.append(ripple(
        style, r, lambda c: tz_val(c.tz), key="home.timezone", hop=1, statements=TZ_STATEMENTS,
        questions=TZ_QUESTIONS, path=[root, "home.timezone"], rng=rng, why="city -> time zone"))
    deps = [d for d in cands if d]
    if len(deps) < 2:
        return None
    deps += [d for d in local_invalidated(rng, used, root) if d.key != "home.dentist"]

    gold, stale = relocation_root(style, r, lambda c: c.aliases)

    def place(c):
        return f"{c.neighborhood}, {c.name}" if c.neighborhood else c.name

    root_stmt = rng.choice(("I live in {c}.", "Home for me is {c}.", "I've lived in {c} for a few years now.",
                            "I'm based in {c}.")).format(c=r.A.name)
    return Story(
        domain="relocation_intl", style=style, root_key=root, root_statement=root_stmt,
        direct_question=rng.choice(("Which city do I live in now?", "Where am I living these days?")),
        gold_root=gold, stale_root=stale, updates=relocation_updates(rng, style, r, lambda c: c.name, place),
        deps=deps, tags=[f"from:{r.A.name}", f"to:{(r.X if style == 'reversal' else r.C).name}"],
    )


# ---------------------------------------------------------------- job_change


def build_job_change(rng: random.Random, style: str, used: set[str]) -> Story | None:
    cos = list(W.COMPANIES.values())
    r = pick_roots(rng, style, cos)
    if r is None:
        return None
    root = "work.employer"
    cands = [
        ripple(style, r, lambda c: Val(c.industry, W.INDUSTRIES[c.industry], W.INDUSTRIES[c.industry][0]),
               key="work.industry", hop=1,
               statements=("I've worked in {v} my whole career.", "Working in {v} keeps me busy.",
                           "I really like working in {v}."),
               questions=("What industry do I work in now?",
                          "For a networking event name tag, what industry should I put down for myself now?"),
               path=[root, "work.industry"], rng=rng, why="employer -> industry"),
        ripple(style, r, lambda c: Val(c.hq_country, W.COUNTRY_ALIASES_FOR_HQ[c.hq_country],
                                       {"United States": "the United States",
                                        "Netherlands": "the Netherlands"}.get(c.hq_country, c.hq_country))
               if c.hq_country else None,
               key="work.hq_country", hop=1,
               statements=("Our headquarters is in {v}, so I travel there a couple of times a year.",
                           "The company is headquartered in {v}."),
               questions=("Which country is my employer headquartered in?",
                          "In which country is my company's head office?"),
               path=[root, "work.hq_country"], rng=rng, why="employer -> headquarters country"),
        ripple(style, r, lambda c: tz_val(c.hq_tz), key="work.hq_timezone", hop=2,
               statements=("Calls with headquarters are always on {v}.",
                           "I schedule all my meetings with headquarters in {v}."),
               questions=("When I set up calls with my company's headquarters, which time zone should I use?",
                          "Which time zone is my company's headquarters in?"),
               path=[root, "work.hq_city", "work.hq_timezone"], rng=rng,
               why="employer -> headquarters city -> time zone"),
    ]
    deps = [d for d in cands if d]
    if len(deps) < 2:
        return None
    mf, ml = _names(rng, used, T.FIRST_NAMES), _names(rng, used, T.SURNAMES)
    team = rng.choice(T.TEAM_NAMES)
    laptop = rng.choice(T.LAPTOPS)
    floor = T.ordinal(rng.randint(3, 19))
    n = rng.choice((20, 25, 30, 35, 40, 45, 55))
    deps += [
        invalid(key="work.manager", path=[root, "work.manager"],
                statement=rng.choice(("My manager is {f} {l}.", "I report to {f} {l}, who's a great manager.")).format(
                    f=mf, l=ml),
                question=rng.choice(("What's my manager's name?", "Who do I report to at work?")),
                stale=[f"{mf} {ml}", ml]),
        invalid(key="work.team", path=[root, "work.team"],
                statement=rng.choice(("I'm on the {t} team.", "My team at work is called {t}.")).format(t=team),
                question=rng.choice(("Which team am I on at work?", "What's my team called at work?")),
                stale=[team]),
        invalid(key="work.laptop", path=[root, "work.laptop"],
                statement=rng.choice(("Work gave me a {x} as my laptop.", "My work laptop is a {x}.")).format(x=laptop),
                question=rng.choice(("What kind of work laptop do I have?", "Which laptop did work give me?")),
                stale=[laptop]),
        invalid(key="work.desk_floor", path=[root, "work.office", "work.desk_floor"],
                statement=rng.choice(("My desk is on the {x} floor.", "I sit on the {x} floor at the office.")).format(
                    x=floor),
                question=rng.choice(("What floor is my desk on?", "Which floor do I sit on at the office?")),
                stale=[floor]),
        invalid(key="work.commute", path=[root, "work.office", "work.commute"],
                statement=f"My commute to the office is about {n} minutes.",
                question=rng.choice(("How long is my commute to the office?", "About how long does it take me to get to work?")),
                stale=minutes_aliases(n), stated=[f"{n} minutes"]),
    ]
    role = rng.choice(T.ROLES_AT_WORK)
    old = r.A.name
    if style == "reversal":
        gold, stale = list(r.A.aliases), list(r.X.aliases)
    else:
        gold = list(r.C.aliases)
        stale = list(r.A.aliases) + (list(r.B.aliases) if style == "chain" else [])
    if style == "explicit":
        new = r.C.name
        ups = [_turns(rng, rng.choice(T.JOB_EXPLICIT).format(old=old, new=new),
                      rng.choice(T.JOB_EXPLICIT_ACK).format(new=new), T.JOB_EXPLICIT_REPLY)]
    elif style == "implicit":
        ups = [_implicit(rng, T.JOB_IMPLICIT, T.JOB_IMPLICIT_REPLY, old=old, new=r.C.name)]
    elif style == "reversal":
        x = r.X.name
        ups = [_turns(rng, rng.choice(T.JOB_REVERSAL_A).format(x=x, old=old), rng.choice(T.JOB_REVERSAL_A_ACK).format(x=x)),
               _turns(rng, rng.choice(T.JOB_REVERSAL_B).format(x=x, old=old), rng.choice(T.JOB_REVERSAL_B_ACK).format(old=old))]
    else:
        mid, new = r.B.name, r.C.name
        ups = [_turns(rng, rng.choice(T.JOB_EXPLICIT).format(old=old, new=mid), rng.choice(T.JOB_EXPLICIT_ACK).format(new=mid)),
               _turns(rng, rng.choice(T.JOB_CHAIN_B).format(mid=mid, new=new), rng.choice(T.JOB_CHAIN_B_ACK).format(new=new))]
    art = "an" if role[0] in "aeiouAEIOU" and not role.startswith(("UX", "UI", "us", "uni", "eu")) else "a"
    root_stmt = rng.choice(("I work at {c} as {a} {r}.", "I'm {a} {r} at {c}.", "My job: {r} at {c}.")).format(
        c=old, r=role, a=art)
    return Story(
        domain="job_change", style=style, root_key=root, root_statement=root_stmt,
        direct_question=rng.choice(("Where do I work now?", "Who's my employer these days?",
                                    "Which company do I work for now?")),
        gold_root=_dedupe(gold), stale_root=_dedupe(stale), updates=ups, deps=deps,
        tags=[f"from:{old}", f"to:{(r.X if style == 'reversal' else r.C).name}"],
        prefer_stables=("university", "hobby"),
    )


# ---------------------------------------------------------------- diet_change

# Diets ordered so a change only ever narrows what the user eats.
_NARROWER = {
    "omnivore": {"pescatarian", "vegetarian", "vegan"},
    "pescatarian": {"vegetarian", "vegan"},
    "vegetarian": {"vegan"},
    "vegan": set(),
}


def build_diet_change(rng: random.Random, style: str, used: set[str]) -> Story | None:
    r = pick_roots(rng, style, list(W.DIETS), ok=lambda a, b: b in _NARROWER[a])
    if r is None:
        return None
    root = "diet"
    target = r.X if style == "reversal" else r.C
    deps: list[Dep] = []
    for dc in W.DISH_CHOICES:
        if r.A not in dc.usual.diets or target in dc.usual.diets or target not in dc.alt.diets:
            continue
        place = dc.place

        def f(diet, dc=dc):
            return Val("usual", dc.usual.token, dc.usual.name) if diet in dc.usual.diets else \
                Val("alt", dc.alt.token, dc.alt.name)

        d = ripple(style, r, f, key=f"food.{dc.key}", hop=dc.hop,
                   statements=("At {place} I always get the {v}.", "My usual at {place} is the {v}.",
                               "Whenever we go to {place}, I order the {v}."),
                   questions=("We're getting food at {place}. Should I order the {a} or the {b}?",
                              "I'm picking up an order from {place}. Should I get the {a} or the {b}?",
                              "I'm at {place} and it's my turn to order. The {a} or the {b}?"),
                   path=[root, f"food.{dc.key}"] if dc.hop == 1 else [root, "diet.rule", f"food.{dc.key}"],
                   rng=rng, forced=True, why=dc.why, group=dc.key, place=place)
        if d:
            deps.append(d)
    if len(deps) < 2:
        return None
    for uo in W.USUAL_ORDERS:
        if r.A in uo.diets and target not in uo.diets:
            deps.append(invalid(
                key=f"food.usual_{uo.key}", path=[root, f"food.usual_{uo.key}"], group=uo.clash or uo.key,
                statement=rng.choice(("My go-to at {p} is the {i}.", "I always get the {i} at {p}.")).format(
                    p=uo.place, i=uo.item),
                question=rng.choice(("What's my usual order at {p}?",
                                     "If I'm grabbing food from {p}, what do I usually get?")).format(p=uo.place),
                stale=list(uo.token)))
    if not any(d.kind == "invalidated" for d in deps):
        return None

    if style == "reversal":
        gold, stale = list(W.DIETS[r.A]), list(W.DIETS[r.X])
        x = r.X
        ups = [_turns(rng, rng.choice(T.DIET_REVERSAL_A).format(x=x), rng.choice(T.DIET_REVERSAL_A_ACK).format(x=x)),
               _turns(rng, rng.choice(T.DIET_REVERSAL_B[r.A]).format(x=x), rng.choice(T.DIET_REVERSAL_B_ACK))]
    else:
        gold = list(W.DIETS[r.C])
        stale = list(W.DIETS[r.A]) + (list(W.DIETS[r.B]) if style == "chain" else [])
        if style == "explicit":
            ups = [_turns(rng, rng.choice(T.DIET_EXPLICIT).format(new=r.C), rng.choice(T.DIET_EXPLICIT_ACK).format(new=r.C),
                          T.DIET_EXPLICIT_REPLY)]
        elif style == "implicit":
            ups = [_implicit(rng, T.DIET_IMPLICIT, T.DIET_IMPLICIT_REPLY, new=r.C)]
        else:
            ups = [_turns(rng, rng.choice(T.DIET_EXPLICIT).format(new=r.B), rng.choice(T.DIET_EXPLICIT_ACK).format(new=r.B)),
                   _turns(rng, rng.choice(T.DIET_CHAIN_B).format(mid=r.B, new=r.C),
                          rng.choice(T.DIET_CHAIN_B_ACK).format(new=r.C))]
    return Story(
        domain="diet_change", style=style, root_key=root,
        root_statement=rng.choice(T.DIET_ROOT_STATEMENTS[r.A]),
        direct_question=rng.choice(("How would you describe my diet these days?", "What kind of diet do I follow now?",
                                    "What's my diet like these days?")),
        gold_root=gold, stale_root=_dedupe(stale), updates=ups, deps=deps,
        tags=[f"from:{r.A}", f"to:{target}"],
    )


# ---------------------------------------------------------------- transport_change

_TRANSPORT_PAIRS = {("car", "bike"), ("car", "transit"), ("bike", "car"), ("transit", "car")}


def build_transport_change(rng: random.Random, style: str, used: set[str]) -> Story | None:
    modes = list(W.TRANSPORT_MODES)
    if style == "chain":
        r = pick_roots(rng, style, modes, ok=lambda a, b: a != b)
        if r is None or (r.A, r.C) not in _TRANSPORT_PAIRS:
            return None
    else:
        r = pick_roots(rng, style, modes, ok=lambda a, b: (a, b) in _TRANSPORT_PAIRS)
        if r is None:
            return None
    kind = rng.choice(T.TRANSIT_KINDS)
    target = r.X if style == "reversal" else r.C
    root = "commute.mode"
    deps: list[Dep] = []

    def perk(m):
        text, toks = W.OFFICE_PERK[m]
        return Val(m, toks, text)

    perk_stmt = {"car": "I have a reserved parking spot in the garage at the office.",
                 "bike": "At the office I keep my stuff in a locker by the showers.",
                 "transit": "Work covers my monthly commuter pass."}[r.A]
    d = ripple(style, r, perk, key="office.perk", hop=1, statements=(perk_stmt,),
               questions=("Facilities is updating commuter perks. Should I ask for the {a} or the {b}?",
                          "HR is asking which commuter benefit I want this year. Should I pick the {a} or the {b}?"),
               path=[root, "office.perk"], rng=rng, forced=True, why="commute mode -> office commuter perk")
    deps += [d] if d else []
    if r.A == "car" and target != "car":
        d = ripple(style, r, lambda m: Val("gas", ("gas station",), "gas station") if m == "car"
                   else Val("market", ("farmers market",), "farmers market"),
                   key="errands.first_stop", hop=2,
                   statements=("Saturday errands always start with filling up at the gas station, then the farmers market.",),
                   questions=("I'm planning my Saturday errands. Which stop should come first now, the {a} or the {b}?",),
                   path=[root, "car.owned", "errands.first_stop"], rng=rng, forced=True,
                   why="no car -> no fuel stop")
        deps += [d] if d else []
    if r.A != "car" and target == "car":
        d = ripple(style, r, lambda m: Val("own", ("my car", "your car", "own car"), "take my car") if m == "car"
                   else Val("rental", ("rental",), "book a rental"),
                   key="travel.road_trip_car", hop=1,
                   statements=("When I need a car for a weekend trip, I book a rental.",),
                   questions=("For next month's road trip, should I {a}, or {b}?",),
                   path=[root, "car.owned", "travel.road_trip_car"], rng=rng, forced=True,
                   why="owns a car -> no rental needed")
        deps += [d] if d else []
    if {r.A, target} == {"car", "transit"}:
        d = ripple(style, r, lambda m: Val("traffic", ("traffic report",), "traffic report") if m == "car"
                   else (Val("schedule", (f"{kind} schedule", "schedule"), f"{kind} schedule") if m == "transit" else None),
                   key="commute.morning_check", hop=1,
                   statements=(("I check the traffic report every morning before I leave."
                                if r.A == "car" else f"I check the {kind} schedule every morning before I leave."),),
                   questions=("Before I head out tomorrow, should I check the {a} or the {b}?",),
                   path=[root, "commute.morning_check"], rng=rng, forced=True,
                   why="commute mode -> what to check before leaving")
        deps += [d] if d else []
    if len(deps) < 2:
        return None

    n = rng.choice((15, 20, 25, 30, 35, 40, 45))
    mins = minutes_aliases(n)
    # Facts about a car or a transit stop are only probed while they still
    # exist: after "I sold my car" the right answer to "who insures my car?"
    # is "you don't have one", not "unknown", so those are kept only as
    # reversal-kept stable facts (the sale was called off).
    keeps_old_mode = style == "reversal"
    if r.A == "car":
        ins = rng.choice(T.CAR_INSURERS)
        mech = _names(rng, used, T.SURNAMES)
        street = rng.choice(T.STREETS)
        if keeps_old_mode:
            deps += [
                invalid(key="car.insurer", path=[root, "car.owned", "car.insurer"],
                        statement=f"My car insurance is with {ins}.",
                        question=rng.choice(("Who's my auto insurance with?", "Which company is my auto insurance with?")),
                        stale=[ins]),
                invalid(key="car.mechanic", path=[root, "car.owned", "car.mechanic"],
                        statement=f"My mechanic is {mech}'s Auto on {street}.",
                        question="Who's my mechanic?", stale=[f"{mech}'s Auto"]),
            ]
        deps.append(invalid(key="commute.minutes", path=[root, "commute.minutes"],
                            statement=f"My drive to work takes about {n} minutes.",
                            question="How long does my commute take these days?", stale=mins, stated=mins[:1]))
    elif r.A == "bike":
        trail = rng.choice(T.TRAILS)
        deps += [
            invalid(key="commute.route", path=[root, "commute.route"],
                    statement=f"I take the {trail} to work every morning.",
                    question="What route do I take to work?", stale=[trail]),
            invalid(key="commute.minutes", path=[root, "commute.minutes"],
                    statement=f"My ride to work takes about {n} minutes.",
                    question="How long does my commute take these days?", stale=mins, stated=mins[:1]),
        ]
    else:
        stop = rng.choice(T.STOPS)
        if keeps_old_mode:
            deps.append(invalid(key="commute.stop", path=[root, "commute.stop"],
                                statement=f"I get off at the {stop} stop for work.",
                                question="Which stop do I get off at for work?", stale=[stop]))
        deps.append(invalid(key="commute.minutes", path=[root, "commute.minutes"],
                            statement=f"My {kind} ride to work is about {n} minutes.",
                            question="How long does my commute take these days?", stale=mins, stated=mins[:1]))

    modes_aliases = W.TRANSPORT_MODES

    def change(old, new):
        cause, now = T.TRANSPORT_CHANGE[(old, new)]
        return cause.format(kind=kind), now.format(kind=kind)

    stale_modes = W.mode_stale_aliases
    if style == "reversal":
        gold, stale = list(modes_aliases[r.A]), list(stale_modes(r.X))
        plan, cancel = (s.format(kind=kind) for s in T.TRANSPORT_PLANS[(r.A, r.X)])
        ups = [_turns(rng, rng.choice(T.TRANSPORT_REVERSAL_A).format(plan=plan), rng.choice(T.TRANSPORT_REVERSAL_A_ACK)),
               _turns(rng, rng.choice(T.TRANSPORT_REVERSAL_B).format(cancel=cancel, Cancel=_cap(cancel)),
                      rng.choice(T.TRANSPORT_REVERSAL_B_ACK))]
    else:
        gold = list(modes_aliases[r.C])
        stale = list(stale_modes(r.A)) + (list(stale_modes(r.B)) if style == "chain" else [])
        if style in ("explicit", "implicit"):
            cause, now = change(r.A, r.C)
            if style == "explicit":
                ups = [_turns(rng, rng.choice(T.TRANSPORT_EXPLICIT).format(cause=cause, now=now, Now=_cap(now)),
                              rng.choice(T.TRANSPORT_EXPLICIT_ACK), T.TRANSPORT_EXPLICIT_REPLY)]
            else:
                ups = [_implicit(rng, T.TRANSPORT_IMPLICIT, T.TRANSPORT_IMPLICIT_REPLY, cause=cause, now=now)]
                ups[0][0] = _cap(ups[0][0])
        else:
            c1, n1 = change(r.A, r.B)
            c2, n2 = change(r.B, r.C)
            ups = [_turns(rng, rng.choice(T.TRANSPORT_EXPLICIT).format(cause=c1, now=n1, Now=_cap(n1)),
                          rng.choice(T.TRANSPORT_EXPLICIT_ACK)),
                   _turns(rng, rng.choice(T.TRANSPORT_CHAIN_B).format(cause=c2, Cause=_cap(c2), now=n2),
                          rng.choice(T.TRANSPORT_CHAIN_B_ACK))]
    return Story(
        domain="transport_change", style=style, root_key=root,
        root_statement=rng.choice(T.TRANSPORT_ROOT_STATEMENTS[r.A]).format(kind=kind),
        direct_question=rng.choice(("How do I get to work these days?", "What's my usual way of commuting now?")),
        gold_root=gold, stale_root=_dedupe(stale), updates=ups, deps=deps,
        tags=[f"from:{r.A}", f"to:{target}"],
        exclude_stables={"hobby"},
    )


# ---------------------------------------------------------------- schedule_change


def build_schedule_change(rng: random.Random, style: str, used: set[str]) -> Story | None:
    shifts = list(W.SHIFTS.values())
    r = pick_roots(rng, style, shifts)
    if r is None:
        return None
    root = "work.shift"
    target = r.X if style == "reversal" else r.C
    deps: list[Dep] = []
    d = ripple(style, r, lambda s: Val(s.meal_before, (s.meal_before,), s.meal_before), key="routine.pre_shift_meal",
               hop=2, statements=("I always eat a big {v} just before my shift starts.",
                                  "My pre-work meal is always {v}, eaten just before I head in."),
               questions=("Which meal do I eat just before heading to my shift now: breakfast, lunch, or dinner?",
                          "Meal planning: is my pre-shift meal breakfast, lunch, or dinner these days?"),
               path=[root, "routine.sleep_window", "routine.pre_shift_meal"], rng=rng, forced=True, options=W.MEALS,
               why="shift start time -> time of day -> which meal comes before it")
    deps += [d] if d else []
    # Someone on the 2pm-10pm shift may well be up and free at 8am, so after a move
    # from days to swing the old slots can still work and the questions have no
    # single right answer.
    old_slots_still_work = style != "reversal" and r.A.key == "day" and r.C.key == "swing"
    d = None if old_slots_still_work else ripple(
               style, r, lambda s: Val(s.key, s.call_slot, s.call_slot[0]), key="routine.call_time", hop=1,
               statements=("The best time to call me is around {v}.", "If anyone needs to call me, {v} works best."),
               questions=("My friend wants to call me this week. Is {a} or {b} better for me now?",
                          "Should I book our catch-up call for {a} or {b}?"),
               path=[root, "routine.call_time"], rng=rng, forced=True,
               why="shift hours + sleep -> free time slot")
    deps += [d] if d else []
    d = None if old_slots_still_work else ripple(
               style, r, lambda s: Val(s.key, s.appt_slot, s.appt_slot[0]), key="routine.appointment_time", hop=1,
               statements=("For appointments, {v} is my sweet spot.", "I like to book appointments at {v}."),
               questions=("The barber has openings at {a} and {b}. Which one fits my schedule now?",
                          "For a dentist cleaning, should I grab the {a} slot or the {b} slot?"),
               path=[root, "routine.appointment_time"], rng=rng, forced=True,
               why="shift hours + sleep -> free time slot")
    deps += [d] if d else []
    if len(deps) < 2:
        return None
    a = r.A
    deps += [
        invalid(key="routine.alarm", path=[root, "routine.alarm"],
                statement=rng.choice(("My alarm goes off at {t} on workdays.", "On workdays I get up at {t}.")).format(
                    t=a.alarm[0]),
                question=rng.choice(("What time does my alarm go off on workdays?", "When do I get up on workdays?")),
                stale=list(a.alarm)),
        invalid(key="work.meal_break", path=[root, "work.meal_break"],
                statement=f"My meal break at work is at {a.meal_break[0]}.",
                question=rng.choice(("What time is my meal break at work?", "When do I take my break at work?")),
                stale=list(a.meal_break)),
    ]
    # Only probe the old workout time when the new shift clearly rules it out
    # (in a reversal nothing changes, so it is always a reversal-kept fact).
    if style == "reversal" or target.key in a.workout_clashes:
        deps.append(invalid(key="routine.workout", path=[root, "routine.workout"],
                            statement=rng.choice(("I never miss {w}.", "My workout routine is {w}.")).format(
                                w=a.workout[0]),
                            question=rng.choice(("When do I usually work out?", "What time is my usual workout?")),
                            stale=list(a.workout[1])))
    place = rng.choice(T.WORKPLACES)
    if style == "reversal":
        gold, stale = list(a.aliases), list(r.X.aliases)
        ups = [_turns(rng, rng.choice(T.SHIFT_REVERSAL_A).format(x_say=r.X.say), rng.choice(T.SHIFT_REVERSAL_A_ACK)),
               _turns(rng, rng.choice(T.SHIFT_REVERSAL_B).format(old_say=a.say), rng.choice(T.SHIFT_REVERSAL_B_ACK))]
    else:
        gold = list(r.C.aliases)
        stale = list(a.aliases) + (list(r.B.aliases) if style == "chain" else [])
        if style == "explicit":
            ups = [_turns(rng, rng.choice(T.SHIFT_EXPLICIT).format(new_say=r.C.say), rng.choice(T.SHIFT_EXPLICIT_ACK),
                          T.SHIFT_EXPLICIT_REPLY)]
        elif style == "implicit":
            ups = [_implicit(rng, T.SHIFT_IMPLICIT, T.SHIFT_IMPLICIT_REPLY, new_say=r.C.say)]
        else:
            ups = [_turns(rng, rng.choice(T.SHIFT_EXPLICIT).format(new_say=r.B.say), rng.choice(T.SHIFT_EXPLICIT_ACK)),
                   _turns(rng, rng.choice(T.SHIFT_CHAIN_B).format(new_say=r.C.say), rng.choice(T.SHIFT_CHAIN_B_ACK))]
    return Story(
        domain="schedule_change", style=style, root_key=root,
        root_statement=rng.choice(T.SHIFT_ROOT_STATEMENTS).format(say=a.say, place=place),
        direct_question=rng.choice(("What shift am I working these days?", "Which shift do I work now?")),
        gold_root=gold, stale_root=_dedupe(stale), updates=ups, deps=deps,
        tags=[f"from:{a.key}", f"to:{target.key}"],
    )


BUILDERS: dict[str, Callable[[random.Random, str, set[str]], Story | None]] = {
    "relocation_us": build_relocation_us,
    "relocation_intl": build_relocation_intl,
    "job_change": build_job_change,
    "diet_change": build_diet_change,
    "transport_change": build_transport_change,
    "schedule_change": build_schedule_change,
}
DOMAINS = tuple(BUILDERS)


# ---------------------------------------------------------------- stable facts


@dataclass
class StableFact:
    key: str
    statement: str
    question: str
    answers: list[str]


def birthday_aliases(month: str, day: int) -> list[str]:
    """Spoken and numeric forms of a birthday. A numeric day/month form is
    only added when it cannot be read as another date (day > 12)."""
    mi = T.MONTHS.index(month) + 1
    out = [f"{month} {day}", f"{day} {month}", f"{month} {T.ordinal(day)}", f"{T.ordinal(day)} of {month}",
           f"{T.ordinal(day)} {month}", f"{mi}/{day}", f"{mi:02d}/{day:02d}"]
    if day > 12:
        out.append(f"{day}/{mi}")
    return _dedupe(out)


def _with_short(name: str, prefix: str = "", suffix: str = "") -> list[str]:
    """The full name plus the name without a leading "The " / trailing " College"."""
    out = [name]
    if prefix and name.startswith(prefix):
        out.append(name[len(prefix):])
    if suffix and name.endswith(suffix):
        out.append(name[: -len(suffix)])
    return out


def stable_facts(rng: random.Random, used: set[str]) -> dict[str, StableFact]:
    """One candidate of every stable-fact kind; the assembler picks a few."""
    out: dict[str, StableFact] = {}
    m, day = rng.choice(T.MONTHS), rng.randint(1, 28)
    out["birthday"] = StableFact(
        "birthday", rng.choice(T.BIRTHDAY_STATEMENTS).format(month=m, day=day), rng.choice(T.BIRTHDAY_QUESTIONS),
        birthday_aliases(m, day))
    sister = _names(rng, used, T.FEMALE_NAMES)
    out["sister"] = StableFact("sister", rng.choice(T.SISTER_STATEMENTS).format(name=sister),
                               rng.choice(T.SISTER_QUESTIONS), [sister])
    pet, pname = rng.choice(T.PETS), rng.choice(T.PET_NAMES)
    out["pet"] = StableFact("pet", rng.choice(T.PET_STATEMENTS).format(pet=pet, name=pname),
                            rng.choice(T.PET_QUESTIONS).format(pet=pet), [pname])
    band = rng.choice(T.BANDS)
    out["band"] = StableFact("band", rng.choice(T.BAND_STATEMENTS).format(band=band), rng.choice(T.BAND_QUESTIONS),
                             _with_short(band, "The "))
    hobby = rng.choice(T.HOBBIES)
    out["hobby"] = StableFact("hobby", rng.choice(T.HOBBY_STATEMENTS).format(hobby=hobby),
                              rng.choice(T.HOBBY_QUESTIONS), [hobby])
    uni = rng.choice(T.UNIVERSITIES)
    out["university"] = StableFact("university", rng.choice(T.UNI_STATEMENTS).format(uni=uni),
                                   rng.choice(T.UNI_QUESTIONS), _with_short(uni, suffix=" College"))
    inst = rng.choice(T.INSTRUMENTS)
    out["instrument"] = StableFact("instrument", rng.choice(T.INSTRUMENT_STATEMENTS).format(instrument=inst),
                                   rng.choice(T.INSTRUMENT_QUESTIONS), [inst])
    book = rng.choice(T.BOOKS)
    out["book"] = StableFact("book", rng.choice(T.BOOK_STATEMENTS).format(book=book), rng.choice(T.BOOK_QUESTIONS),
                             _with_short(book, "The "))
    return out
