"""World-knowledge tables used to derive ripple answers.

Every row was checked in December 2026. ``tests/test_facts.py`` compares the
time zones with the IANA database, ``scripts/check_facts.py`` compares countries,
cities and companies with Wikidata, and data/README.md lists the other sources. Only
facts that are common, stable and unambiguous are kept; anything with a
real exception was left out rather than hedged:

* State wage tax: WA, TX, FL, NV, TN and SD levy no state income tax on
  wages (WA's capital-gains tax and TN's repealed Hall tax do not touch
  wages). New Hampshire is left out on purpose.
* Area codes are not used (overlays and number portability make them unsafe).
* Cities spanning two states or time zones are left out (Kansas City, El Paso,
  Phoenix with its no-DST rule, New York where city and state share a name).
  Dublin and Vancouver are used without a time zone: what theirs is called no
  longer says which hours it means.
* Emergency numbers are only used where the old country's main number is
  not also an official number in the new one (112 also works in the UK and
  Australia, so those pairs are skipped by ``emergency_ok``).
* Main language for daily life is omitted for bilingual or ambiguous places
  (Toronto, Vancouver, Singapore, Zurich).
* Company facts use companies whose industry and head-office country are
  widely known and not split (no IKEA or Spotify, whose legal seats differ
  from their famous home cities).

Run ``python -m butterflybench.generate.world`` to run the sanity checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------- time zones


@dataclass(frozen=True)
class TimeZone:
    key: str
    aliases: tuple[str, ...]
    say: str  # how a user names it in passing; must contain an alias
    offsets: tuple[float, float]  # (standard, summer) UTC offsets in hours


TIME_ZONES: dict[str, TimeZone] = {
    tz.key: tz
    for tz in [
        TimeZone("US/Eastern", ("Eastern", "ET", "EST", "EDT"), "Eastern time", (-5, -4)),
        TimeZone("US/Central", ("Central", "CT", "CST", "CDT"), "Central time", (-6, -5)),
        TimeZone("US/Mountain", ("Mountain", "MT", "MST", "MDT"), "Mountain time", (-7, -6)),
        TimeZone("US/Pacific", ("Pacific", "PT", "PST", "PDT"), "Pacific time", (-8, -7)),
        TimeZone(
            "Europe/London",
            ("UK time", "London time", "British time", "GMT", "BST", "Greenwich Mean Time", "British Summer Time"),
            "UK time (GMT, or BST in summer)",
            (0, 1),
        ),
        TimeZone(
            "Europe/Lisbon",
            ("WET", "WEST", "Western European Time", "Western European Summer Time"),
            "Western European Time",
            (0, 1),
        ),
        TimeZone(
            "Europe/Central",
            ("CET", "CEST", "Central European Time", "Central European Summer Time"),
            "Central European Time",
            (1, 2),
        ),
        TimeZone("Asia/Tokyo", ("JST", "Japan Standard Time", "Japan time"), "Japan Standard Time", (9, 9)),
        TimeZone("Asia/Seoul", ("KST", "Korea Standard Time", "Korea time"), "Korea Standard Time", (9, 9)),
        TimeZone("Asia/Singapore", ("SGT", "Singapore time"), "Singapore time", (8, 8)),
        TimeZone(
            "Australia/Sydney",
            ("AEST", "AEDT", "AET", "Australian Eastern Standard Time", "Australian Eastern Daylight Time",
             "Australian Eastern Time", "Sydney time"),
            "AEST",
            (10, 11),
        ),
        TimeZone("Pacific/Auckland", ("NZST", "NZDT", "New Zealand time"), "New Zealand time", (12, 13)),
        TimeZone("America/Sao_Paulo", ("BRT", "Brasilia time", "Brasília time"), "Brasília time", (-3, -3)),
        TimeZone(
            "America/Mexico_City",
            ("CST", "Central Standard Time", "Mexico City time"),
            "Central Standard Time",
            (-6, -6),  # Mexico dropped DST in 2022
        ),
    ]
}

US_TZ_KEYS = ("US/Eastern", "US/Central", "US/Mountain", "US/Pacific")

# ---------------------------------------------------------------- US cities


@dataclass(frozen=True)
class USCity:
    name: str
    aliases: tuple[str, ...]
    state: str
    tz: str
    wage_tax: bool  # does the state tax wages?
    neighborhood: str | None = None  # a real neighborhood, for implicit updates
    say: str | None = None  # how the city is written in conversation, when the bare name is ambiguous

    @property
    def text(self) -> str:
        return self.say or self.name


NO_WAGE_TAX_STATES = {"Washington", "Texas", "Florida", "Nevada", "Tennessee", "South Dakota"}

US_CITIES: dict[str, USCity] = {
    c.name: c
    for c in [
        USCity("Boston", ("Boston",), "Massachusetts", "US/Eastern", True, "Jamaica Plain"),
        USCity("Philadelphia", ("Philadelphia", "Philly"), "Pennsylvania", "US/Eastern", True, "Fishtown"),
        USCity("Pittsburgh", ("Pittsburgh",), "Pennsylvania", "US/Eastern", True, "Lawrenceville"),
        USCity("Atlanta", ("Atlanta",), "Georgia", "US/Eastern", True, "Inman Park"),
        USCity("Miami", ("Miami",), "Florida", "US/Eastern", False, "Wynwood"),
        USCity("Tampa", ("Tampa",), "Florida", "US/Eastern", False, "Ybor City"),
        USCity("Raleigh", ("Raleigh",), "North Carolina", "US/Eastern", True, "Five Points"),
        USCity("Detroit", ("Detroit",), "Michigan", "US/Eastern", True, "Corktown"),
        USCity("Columbus", ("Columbus",), "Ohio", "US/Eastern", True, "German Village"),
        USCity("Chicago", ("Chicago",), "Illinois", "US/Central", True, "Logan Square"),
        USCity("Minneapolis", ("Minneapolis",), "Minnesota", "US/Central", True, "Northeast"),
        USCity("Austin", ("Austin",), "Texas", "US/Central", False, "Hyde Park"),
        USCity("Dallas", ("Dallas",), "Texas", "US/Central", False, "Deep Ellum"),
        USCity("Houston", ("Houston",), "Texas", "US/Central", False, "the Heights"),
        USCity("Nashville", ("Nashville",), "Tennessee", "US/Central", False, "Germantown"),
        USCity("Memphis", ("Memphis",), "Tennessee", "US/Central", False, "Midtown"),
        USCity("St. Louis", ("St. Louis", "Saint Louis"), "Missouri", "US/Central", True, "Soulard"),
        USCity("New Orleans", ("New Orleans", "NOLA"), "Louisiana", "US/Central", True, "the Marigny"),
        USCity("Sioux Falls", ("Sioux Falls",), "South Dakota", "US/Central", False, None),
        USCity("Denver", ("Denver",), "Colorado", "US/Mountain", True, "Capitol Hill"),
        USCity("Salt Lake City", ("Salt Lake City", "Salt Lake"), "Utah", "US/Mountain", True, "Sugar House"),
        USCity("Boise", ("Boise",), "Idaho", "US/Mountain", True, "the North End"),
        USCity("Albuquerque", ("Albuquerque",), "New Mexico", "US/Mountain", True, "Nob Hill"),
        USCity("Seattle", ("Seattle",), "Washington", "US/Pacific", False, "Capitol Hill"),
        USCity("Spokane", ("Spokane",), "Washington", "US/Pacific", False, None),
        USCity("Portland", ("Portland",), "Oregon", "US/Pacific", True, "Sellwood", "Portland, Oregon"),
        USCity("San Francisco", ("San Francisco", "SF"), "California", "US/Pacific", True, "the Mission"),
        USCity("Los Angeles", ("Los Angeles", "LA", "L.A."), "California", "US/Pacific", True, "Silver Lake"),
        USCity("San Diego", ("San Diego",), "California", "US/Pacific", True, "North Park"),
        USCity("Sacramento", ("Sacramento",), "California", "US/Pacific", True, "Midtown"),
        USCity("Las Vegas", ("Las Vegas", "Vegas"), "Nevada", "US/Pacific", False, "Summerlin"),
    ]
}

# ---------------------------------------------------------------- countries

CURRENCIES: dict[str, tuple[str, ...]] = {
    # first alias is how a user says it in passing
    "GBP": ("pounds", "pound", "pound sterling", "sterling", "GBP"),
    "EUR": ("euros", "euro", "EUR"),
    "JPY": ("yen", "JPY"),
    "KRW": ("Korean won", "KRW"),  # bare "won" is an English word
    "CAD": ("Canadian dollars", "Canadian dollar", "CAD"),
    "AUD": ("Australian dollars", "Australian dollar", "AUD"),
    "MXN": ("Mexican pesos", "Mexican peso", "pesos", "peso", "MXN"),
    "SGD": ("Singapore dollars", "Singapore dollar", "SGD"),
    "NZD": ("New Zealand dollars", "New Zealand dollar", "NZD"),
    "CHF": ("Swiss francs", "Swiss franc", "francs", "franc", "CHF"),
    "SEK": ("Swedish kronor", "Swedish krona", "kronor", "krona", "SEK"),
    "DKK": ("Danish kroner", "Danish krone", "kroner", "krone", "DKK"),
    "BRL": ("Brazilian reais", "Brazilian real", "reais", "BRL"),
}


@dataclass(frozen=True)
class Country:
    name: str
    aliases: tuple[str, ...]
    currency: str
    drives_on: str  # "left" or "right"
    language: str | None  # main language of daily life, None if ambiguous
    emergency: str | None  # main emergency number, None if we skip it
    emergency_official: frozenset[str] = field(default_factory=frozenset)


COUNTRIES: dict[str, Country] = {
    c.name: c
    for c in [
        Country("UK", ("UK", "United Kingdom", "Britain", "England"), "GBP", "left", "English", "999",
                frozenset({"999", "112"})),
        Country("Germany", ("Germany",), "EUR", "right", "German", "112", frozenset({"112", "110"})),
        Country("France", ("France",), "EUR", "right", "French", "112", frozenset({"112", "15", "17", "18"})),
        Country("Netherlands", ("Netherlands", "Holland"), "EUR", "right", "Dutch", "112", frozenset({"112"})),
        Country("Spain", ("Spain",), "EUR", "right", "Spanish", "112", frozenset({"112"})),
        Country("Italy", ("Italy",), "EUR", "right", "Italian", "112", frozenset({"112"})),
        Country("Portugal", ("Portugal",), "EUR", "right", "Portuguese", "112", frozenset({"112"})),
        Country("Sweden", ("Sweden",), "SEK", "right", "Swedish", "112", frozenset({"112"})),
        Country("Denmark", ("Denmark",), "DKK", "right", "Danish", "112", frozenset({"112"})),
        Country("Ireland", ("Ireland",), "EUR", "left", "English", None),  # 999 and 112 both official
        Country("Switzerland", ("Switzerland",), "CHF", "right", None, None),
        Country("Japan", ("Japan",), "JPY", "left", "Japanese", None),
        Country("South Korea", ("South Korea", "Korea"), "KRW", "right", "Korean", None),
        Country("Singapore", ("Singapore",), "SGD", "left", None, None),
        Country("Canada", ("Canada",), "CAD", "right", None, "911", frozenset({"911"})),
        Country("Mexico", ("Mexico",), "MXN", "right", "Spanish", "911", frozenset({"911"})),
        Country("Australia", ("Australia",), "AUD", "left", "English", "000", frozenset({"000", "112"})),
        Country("New Zealand", ("New Zealand",), "NZD", "left", "English", None),  # 111
        Country("Brazil", ("Brazil",), "BRL", "right", "Portuguese", None),
    ]
}


@dataclass(frozen=True)
class IntlCity:
    name: str
    aliases: tuple[str, ...]
    country: str
    tz: str | None
    neighborhood: str | None = None


INTL_CITIES: dict[str, IntlCity] = {
    c.name: c
    for c in [
        IntlCity("London", ("London",), "UK", "Europe/London", "Hackney"),
        IntlCity("Berlin", ("Berlin",), "Germany", "Europe/Central", "Kreuzberg"),
        IntlCity("Munich", ("Munich", "München"), "Germany", "Europe/Central", "Schwabing"),
        IntlCity("Paris", ("Paris",), "France", "Europe/Central", "the Marais"),
        IntlCity("Amsterdam", ("Amsterdam",), "Netherlands", "Europe/Central", "De Pijp"),
        IntlCity("Madrid", ("Madrid",), "Spain", "Europe/Central", "Malasaña"),
        IntlCity("Rome", ("Rome",), "Italy", "Europe/Central", "Trastevere"),
        IntlCity("Lisbon", ("Lisbon",), "Portugal", "Europe/Lisbon", "Alfama"),
        IntlCity("Stockholm", ("Stockholm",), "Sweden", "Europe/Central", "Södermalm"),
        IntlCity("Copenhagen", ("Copenhagen",), "Denmark", "Europe/Central", "Nørrebro"),
        IntlCity("Dublin", ("Dublin",), "Ireland", None, "Rathmines"),  # Irish Standard Time naming is confusing
        IntlCity("Zurich", ("Zurich", "Zürich"), "Switzerland", "Europe/Central", None),
        IntlCity("Tokyo", ("Tokyo",), "Japan", "Asia/Tokyo", "Shimokitazawa"),
        IntlCity("Osaka", ("Osaka",), "Japan", "Asia/Tokyo", None),
        IntlCity("Seoul", ("Seoul",), "South Korea", "Asia/Seoul", "Mapo"),
        IntlCity("Singapore", ("Singapore",), "Singapore", "Asia/Singapore", "Tiong Bahru"),
        IntlCity("Toronto", ("Toronto",), "Canada", "US/Eastern", "the Annex"),
        IntlCity("Vancouver", ("Vancouver",), "Canada", None, "Kitsilano"),  # UTC-7 all year, still called Pacific
        IntlCity("Mexico City", ("Mexico City", "CDMX"), "Mexico", "America/Mexico_City", "Coyoacán"),
        IntlCity("Sydney", ("Sydney",), "Australia", "Australia/Sydney", "Newtown"),
        IntlCity("Melbourne", ("Melbourne",), "Australia", "Australia/Sydney", "Fitzroy"),
        IntlCity("Auckland", ("Auckland",), "New Zealand", "Pacific/Auckland", "Ponsonby"),
        IntlCity("São Paulo", ("São Paulo", "Sao Paulo"), "Brazil", "America/Sao_Paulo", "Vila Madalena"),
    ]
}


def emergency_ok(old: Country, new: Country) -> bool:
    """True when asking for the new emergency number has one clear answer and
    the old main number is not also an official number in the new country."""
    if not old.emergency or not new.emergency:
        return False
    if old.emergency == new.emergency:
        return False
    return old.emergency not in new.emergency_official


# ---------------------------------------------------------------- companies

INDUSTRIES: dict[str, tuple[str, ...]] = {
    # first alias is how a user says it in passing
    "banking": ("banking", "finance", "financial services", "investment banking"),
    "video games": ("video games", "video game", "gaming", "game industry"),
    "automotive": ("the auto industry", "automotive", "auto industry", "car industry", "carmaker", "cars"),
    "toys": ("toys", "toy industry", "toy"),
    "packaged food": ("packaged food", "food industry", "food and beverage", "food"),
    "beer": ("beer", "brewing", "brewery", "alcoholic beverages", "beverages", "drinks", "alcohol"),
    "sportswear": ("sportswear", "athletic apparel", "sporting goods"),
    "shipping": ("shipping", "logistics", "freight"),
    "airline": ("the airline industry", "airline", "airlines", "aviation"),
    "telecom": ("telecom", "telecommunications", "telecoms"),
    "electronics": ("consumer electronics", "electronics", "tech", "technology"),
    "streaming": ("streaming", "streaming entertainment", "entertainment"),
}

COUNTRY_ALIASES_FOR_HQ: dict[str, tuple[str, ...]] = {
    # "US" is left out on purpose: it is also the pronoun "us". "U.S." and
    # "U.S.A." normalize to "u s" / "u s a", which no English word produces.
    "United States": ("United States", "USA", "America", "U.S.", "U.S.A."),
    "Japan": ("Japan",),
    "Germany": ("Germany",),
    "Denmark": ("Denmark",),
    "Switzerland": ("Switzerland",),
    "Netherlands": ("Netherlands", "Holland"),
    "Sweden": ("Sweden",),
    "South Korea": ("South Korea", "Korea"),
}


@dataclass(frozen=True)
class Company:
    name: str
    aliases: tuple[str, ...]
    industry: str
    hq_country: str | None
    hq_city: str | None
    hq_tz: str | None


COMPANIES: dict[str, Company] = {
    c.name: c
    for c in [
        Company("Goldman Sachs", ("Goldman Sachs", "Goldman"), "banking", "United States", "New York", "US/Eastern"),
        Company("JPMorgan Chase", ("JPMorgan Chase", "JPMorgan", "JP Morgan"), "banking", "United States",
                "New York", "US/Eastern"),
        Company("Nintendo", ("Nintendo",), "video games", "Japan", "Kyoto", "Asia/Tokyo"),
        Company("Toyota", ("Toyota",), "automotive", "Japan", "Toyota City", "Asia/Tokyo"),
        Company("Honda", ("Honda",), "automotive", "Japan", "Tokyo", "Asia/Tokyo"),
        Company("Ford", ("Ford", "Ford Motor Company"), "automotive", "United States", "Dearborn", "US/Eastern"),
        Company("Volkswagen", ("Volkswagen", "VW"), "automotive", "Germany", "Wolfsburg", "Europe/Central"),
        Company("BMW", ("BMW",), "automotive", "Germany", "Munich", "Europe/Central"),
        Company("Lego", ("Lego", "LEGO Group", "the LEGO Group"), "toys", "Denmark", "Billund", "Europe/Central"),
        Company("Nestlé", ("Nestlé", "Nestle"), "packaged food", "Switzerland", "Vevey", "Europe/Central"),
        Company("Heineken", ("Heineken",), "beer", "Netherlands", "Amsterdam", "Europe/Central"),
        Company("Adidas", ("Adidas",), "sportswear", "Germany", "Herzogenaurach", "Europe/Central"),
        Company("Nike", ("Nike",), "sportswear", "United States", "Beaverton", "US/Pacific"),
        Company("Maersk", ("Maersk",), "shipping", "Denmark", "Copenhagen", "Europe/Central"),
        Company("FedEx", ("FedEx",), "shipping", "United States", "Memphis", "US/Central"),
        Company("Delta Air Lines", ("Delta Air Lines", "Delta"), "airline", "United States", "Atlanta",
                "US/Eastern"),
        Company("Ericsson", ("Ericsson",), "telecom", "Sweden", "Stockholm", "Europe/Central"),
        Company("Samsung", ("Samsung", "Samsung Electronics"), "electronics", "South Korea", "Suwon",
                "Asia/Seoul"),
        Company("Netflix", ("Netflix",), "streaming", "United States", "Los Gatos", "US/Pacific"),
    ]
}


# ---------------------------------------------------------------- diets

DIETS: dict[str, tuple[str, ...]] = {
    "omnivore": ("omnivore", "eat everything", "no dietary restrictions", "no restrictions"),
    "vegetarian": ("vegetarian",),
    "vegan": ("vegan", "plant-based"),
    "pescatarian": ("pescatarian", "pescetarian"),
}
# Which diets each food is compatible with (O=omnivore, V=vegetarian,
# P=pescatarian, N=vegan).
_O, _V, _P, _N = "omnivore", "vegetarian", "pescatarian", "vegan"


@dataclass(frozen=True)
class Dish:
    name: str  # as the user says it
    token: tuple[str, ...]  # aliases used for scoring
    diets: frozenset[str]


@dataclass(frozen=True)
class DishChoice:
    """A forced choice between the user's usual dish and an alternative."""

    key: str
    place: str
    usual: Dish
    alt: Dish
    hop: int
    why: str  # the world-knowledge link, for the note


# Every alternative dish is one that the target diet can eat without debate:
# no cheese (rennet), no stock or broth, no refried beans (lard), no sauces
# that may hold dairy for vegans. Where a dish is only safe for some meat-free
# diets (ghee, eggs), it is listed for those diets only.
DISH_CHOICES: tuple[DishChoice, ...] = (
    DishChoice("italian", "Luigi's",
               Dish("chicken parm", ("chicken",), frozenset({_O})),
               Dish("penne arrabbiata", ("arrabbiata", "penne"), frozenset({_O, _V, _P})), 1,
               "chicken is meat; penne arrabbiata is pasta in a tomato and chili sauce"),
    DishChoice("bistro", "the bistro on the corner",
               Dish("steak frites", ("steak",), frozenset({_O})),
               Dish("grilled salmon", ("salmon",), frozenset({_O, _P})), 1, "steak is meat, salmon is fish"),
    DishChoice("curry", "the curry house",
               Dish("chicken tikka masala", ("chicken tikka",), frozenset({_O})),
               Dish("chana masala", ("chana", "chickpea", "chickpeas"), frozenset({_O, _V, _P})), 1,
               "chicken is meat; chana masala is a chickpea curry (may use ghee, so not offered to vegans)"),
    DishChoice("wrap", "the lunch counter at work",
               Dish("bacon cheeseburger", ("bacon",), frozenset({_O})),
               Dish("falafel wrap", ("falafel",), frozenset({_O, _V, _P})), 1,
               "bacon is meat; falafel is fried chickpeas (sauce may hold yogurt, so not offered to vegans)"),
    DishChoice("coffee", "the coffee cart",
               Dish("whole milk latte", ("whole milk",), frozenset({_O, _V, _P})),
               Dish("oat milk latte", ("oat", "oat milk"), frozenset({_O, _V, _P, _N})), 2,
               "vegans skip dairy, milk is dairy"),
    DishChoice("soup", "the soup place",
               Dish("French onion soup", ("French onion",), frozenset({_O})),
               Dish("gazpacho", ("gazpacho",), frozenset({_O, _V, _P, _N})), 2,
               "French onion soup is made with beef broth; gazpacho is cold blended vegetables"),
    DishChoice("breakfast", "Sunday brunch",
               Dish("veggie omelette", ("omelette", "omelet"), frozenset({_O, _V, _P})),
               Dish("tofu scramble", ("tofu",), frozenset({_O, _V, _P, _N})), 2, "vegans skip eggs"),
    DishChoice("sandwich", "the sandwich shop",
               Dish("tuna melt", ("tuna",), frozenset({_O, _P})),
               Dish("hummus and veggie sandwich", ("hummus",), frozenset({_O, _V, _P})), 1,
               "tuna is fish"),
    DishChoice("tacos", "the taco truck",
               Dish("shrimp tacos", ("shrimp",), frozenset({_O, _P})),
               Dish("black bean tacos", ("black bean", "bean", "beans"), frozenset({_O, _V, _P})), 1,
               "shrimp is seafood"),
)


@dataclass(frozen=True)
class UsualOrder:
    """An open-ended usual order that a diet change invalidates."""

    key: str
    place: str
    item: str
    token: tuple[str, ...]
    diets: frozenset[str]
    clash: str = ""  # a DishChoice key this would be confusing next to


USUAL_ORDERS: tuple[UsualOrder, ...] = (
    UsualOrder("burger", "Burger Barn", "double bacon cheeseburger", ("double bacon cheeseburger",),
               frozenset({_O}), "wrap"),
    UsualOrder("friedchicken", "Crispy Coop", "spicy fried chicken sandwich", ("fried chicken",), frozenset({_O})),
    UsualOrder("deli", "Sal's Deli", "turkey club", ("turkey club",), frozenset({_O})),
    UsualOrder("bbq", "Smokey Joe's", "brisket plate", ("brisket",), frozenset({_O})),
    UsualOrder("sushi", "Hana Sushi", "spicy tuna roll", ("spicy tuna roll",), frozenset({_O, _P}), "sandwich"),
    UsualOrder("icecream", "Scoops", "mint chocolate chip cone", ("mint chocolate chip",), frozenset({_O, _V, _P})),
    UsualOrder("bagel", "the bagel shop", "everything bagel with cream cheese and lox", ("lox",),
               frozenset({_O, _P})),
)


# ---------------------------------------------------------------- schedules


def time_aliases(h: int, m: int, ampm: str) -> tuple[str, ...]:
    """Common ways to write a clock time, deduplicated by normalized form.

    Matching normalizes ":" and "." to spaces, so "7:30pm" and "7.30pm" are
    the same string to the scorer; this lists the forms that normalize
    differently ("7:30pm", "7:30 pm", "7:30 p.m.", "19:30", "7:30"...).
    The first alias is the canonical one used in sentences."""
    from butterflybench.matching import normalize

    dots = "a.m." if ampm == "am" else "p.m."
    h24 = (h % 12) + (12 if ampm == "pm" else 0)
    if m == 0:
        forms = [f"{h}{ampm}", f"{h} {ampm}", f"{h}:00{ampm}", f"{h}:00 {ampm}", f"{h} {dots}",
                 f"{h}:00 {dots}", f"{h}:00", f"{h} o'clock"]
    else:
        forms = [f"{h}:{m:02d}{ampm}", f"{h}:{m:02d} {ampm}", f"{h}.{m:02d}{ampm}", f"{h}:{m:02d} {dots}",
                 f"{h}:{m:02d}"]
    forms.append(f"{h24:02d}:{m:02d}")
    out: list[str] = []
    seen: set[str] = set()
    for f in forms:
        n = normalize(f)
        if n not in seen:
            seen.add(n)
            out.append(f)
    return tuple(out)


@dataclass(frozen=True)
class Shift:
    key: str
    aliases: tuple[str, ...]
    say: str  # contains an alias
    meal_before: str  # meal eaten right before the shift
    call_slot: tuple[str, ...]  # a time free ONLY on this shift (awake and off work)
    appt_slot: tuple[str, ...]  # a second such time, for appointments
    alarm: tuple[str, ...]
    meal_break: tuple[str, ...]
    workout: tuple[str, tuple[str, ...]]  # (sentence fragment, scoring aliases)
    # Shifts on which this workout time is clearly impossible (asleep or at
    # work). A workout probe is only kept when the new shift is listed.
    workout_clashes: frozenset[str] = frozenset()


# Day 9am-5pm, sleep ~11pm-7am. Night 10pm-6am, sleep ~7am-2pm.
# Swing 2pm-10pm, sleep ~1am-9am.  8am and 7:30am are free (awake, off work)
# only on days, 4pm and 3:30pm only on nights, 11am and 10:30am only on swing.
# The day shift's 7am spin class clashes with swing (asleep) but not clearly
# with nights (the shift ends at 6am), so it is never probed after day->night.
SHIFTS: dict[str, Shift] = {
    s.key: s
    for s in [
        Shift("day", ("day shift", "9am to 5pm", "9 to 5", "9-5", "9am-5pm", "9 am to 5 pm"),
              "the day shift, 9am to 5pm", "breakfast",
              time_aliases(8, 0, "am"), time_aliases(7, 30, "am"), time_aliases(6, 30, "am"),
              time_aliases(12, 30, "pm"), ("the 7am spin class", time_aliases(7, 0, "am")),
              frozenset({"swing"})),
        Shift("night", ("night shift", "overnight shift", "nights", "graveyard shift", "10pm to 6am", "10pm-6am",
                        "10 pm to 6 am"),
              "the night shift, 10pm to 6am", "dinner",
              time_aliases(4, 0, "pm"), time_aliases(3, 30, "pm"), time_aliases(1, 30, "pm"),
              time_aliases(2, 0, "am"), ("lifting at the gym at 3pm", time_aliases(3, 0, "pm")),
              frozenset({"day", "swing"})),
        Shift("swing", ("swing shift", "evening shift", "afternoon shift", "2pm to 10pm", "2-10pm", "2pm-10pm",
                        "2 pm to 10 pm"),
              "the swing shift, 2pm to 10pm", "lunch",
              time_aliases(11, 0, "am"), time_aliases(10, 30, "am"), time_aliases(8, 30, "am"),
              time_aliases(6, 0, "pm"), ("swimming laps at 10am", time_aliases(10, 0, "am")),
              frozenset({"day", "night"})),
    ]
}

MEALS = ("breakfast", "lunch", "dinner")

# ---------------------------------------------------------------- transport

TRANSPORT_MODES: dict[str, tuple[str, ...]] = {
    "car": ("drive", "drives", "driving", "by car", "car"),
    "bike": ("bike", "bikes", "biking", "bicycle", "cycle", "cycling"),
    "transit": ("transit", "bus", "train", "subway", "public transportation"),
}
# Aliases too generic to count as naming the OLD mode: "you sold your car and
# bike now" is a correct answer, so bare "car" is gold-only.
_GOLD_ONLY_MODE_ALIASES = {"car"}


def mode_stale_aliases(mode: str) -> tuple[str, ...]:
    return tuple(a for a in TRANSPORT_MODES[mode] if a not in _GOLD_ONLY_MODE_ALIASES)


# What the office sets aside for each kind of commuter.
OFFICE_PERK: dict[str, tuple[str, tuple[str, ...]]] = {
    "car": ("reserved parking spot in the garage", ("parking",)),
    "bike": ("locker by the showers", ("locker",)),
    "transit": ("monthly commuter pass", ("commuter pass",)),
}


# ---------------------------------------------------------------- sanity


def sanity() -> list[str]:
    """Return a list of problems found in the tables (empty means OK)."""
    problems: list[str] = []
    for tz in TIME_ZONES.values():
        if not any(a.lower() in tz.say.lower() for a in tz.aliases):
            problems.append(f"time zone {tz.key}: 'say' names no alias")
    for c in US_CITIES.values():
        if c.tz not in US_TZ_KEYS:
            problems.append(f"{c.name}: tz {c.tz} is not a US zone")
        if c.wage_tax == (c.state in NO_WAGE_TAX_STATES):
            problems.append(f"{c.name}: wage_tax disagrees with NO_WAGE_TAX_STATES")
        if c.state == "New Hampshire":
            problems.append(f"{c.name}: New Hampshire is excluded")
    for c in INTL_CITIES.values():
        if c.country not in COUNTRIES:
            problems.append(f"{c.name}: unknown country {c.country}")
        if c.tz and c.tz not in TIME_ZONES:
            problems.append(f"{c.name}: unknown tz {c.tz}")
    for c in COUNTRIES.values():
        if c.currency not in CURRENCIES:
            problems.append(f"{c.name}: unknown currency {c.currency}")
        if c.drives_on not in ("left", "right"):
            problems.append(f"{c.name}: drives_on must be left/right")
        if c.emergency and c.emergency not in c.emergency_official:
            problems.append(f"{c.name}: main emergency number missing from official set")
    from butterflybench.matching import contains_any as _ca

    for co in COMPANIES.values():
        if _ca(co.name, INDUSTRIES.get(co.industry, ())):
            problems.append(f"{co.name}: display name contains its own industry")
        if co.industry not in INDUSTRIES:
            problems.append(f"{co.name}: unknown industry {co.industry}")
        if co.hq_country and co.hq_country not in COUNTRY_ALIASES_FOR_HQ:
            problems.append(f"{co.name}: unknown hq country {co.hq_country}")
        if co.hq_tz and co.hq_tz not in TIME_ZONES:
            problems.append(f"{co.name}: unknown hq tz {co.hq_tz}")
    for dc in DISH_CHOICES:
        if dc.usual.diets >= dc.alt.diets:
            problems.append(f"dish choice {dc.key}: alternative is not more permissive")
        if "omnivore" not in dc.alt.diets or "omnivore" not in dc.usual.diets:
            problems.append(f"dish choice {dc.key}: omnivores can eat everything")
    slots = [s.call_slot[0] for s in SHIFTS.values()] + [s.appt_slot[0] for s in SHIFTS.values()]
    if len(set(slots)) != len(slots):
        problems.append("call slots must differ per shift")
    meals = [s.meal_before for s in SHIFTS.values()]
    if len(set(meals)) != len(meals):
        problems.append("pre-shift meals must differ per shift")
    return problems


if __name__ == "__main__":
    probs = sanity()
    print("\n".join(probs) if probs else "world tables OK")
    raise SystemExit(1 if probs else 0)
