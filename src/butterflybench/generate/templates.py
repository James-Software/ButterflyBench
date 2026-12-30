"""Utterance templates for the ButterflyBench generator.

Rules every template here follows:

* The assistant never states a fact the user did not give. Its lines are
  acknowledgements, questions back, or generic help on an unrelated task.
* Update templates name the root change only. They never restate a
  dependent fact (time zone, commute, usual order...).
* Filler sessions are about unrelated topics. The validator rejects a filler
  session for a scenario if it contains any probe alias, and the generator
  then picks another one, so filler stays clear of words like "left",
  "right", "Pacific", "mountain", "drive", "bus" or meal names.
"""

from __future__ import annotations

# ---------------------------------------------------------------- people

FIRST_NAMES = (
    "Aisha", "Mateo", "Priya", "Kenji", "Olivia", "Tunde", "Sofia", "Liam", "Mei", "Diego",
    "Hannah", "Arjun", "Zara", "Noah", "Amara", "Lucas", "Yuki", "Fatima", "Ethan", "Ines",
    "Kwame", "Chloe", "Rahul", "Leila", "Owen", "Nadia", "Tomas", "Grace", "Samir", "Elena",
    "Malik", "Freya", "Jonah", "Anika", "Rafael", "Maya", "Dmitri", "Imani", "Felix", "Rosa",
    "Hiro", "Clara", "Andre", "Sana", "Elijah", "Lina", "Marcus", "Ayumi", "Theo", "Nia",
    "Omar", "Julia", "Kai", "Esther", "Ravi", "Ingrid", "Luis", "Mira", "Caleb", "Adaeze",
    "Jasper", "Talia", "Emeka", "Signe", "Bruno", "Keiko", "Daniel", "Farah", "Wes", "Lucia",
)

# Conventionally female names from FIRST_NAMES, used for a "sister" so the
# name and the relation agree (no sister called Bruno).
FEMALE_NAMES = (
    "Aisha", "Priya", "Olivia", "Sofia", "Mei", "Hannah", "Zara", "Amara", "Fatima", "Ines",
    "Chloe", "Leila", "Nadia", "Grace", "Elena", "Freya", "Anika", "Maya", "Imani", "Rosa",
    "Clara", "Sana", "Lina", "Ayumi", "Nia", "Julia", "Esther", "Ingrid", "Mira", "Adaeze",
    "Talia", "Signe", "Keiko", "Farah", "Lucia",
)

SURNAMES = (
    "Alvarez", "Okafor", "Lindqvist", "Nakamura", "Patel", "Brennan", "Haddad", "Kowalski",
    "Moreau", "Osei", "Reyes", "Sato", "Whitfield", "Abernathy", "Castellanos", "Duarte",
    "Ferreira", "Gallagher", "Ibarra", "Jensen", "Kaur", "Lombardi", "Mbeki", "Novak",
    "Ortega", "Petrov", "Quinlan", "Rasmussen", "Silva", "Tanaka", "Ueda", "Varga",
)

# Local businesses are made up so no real place is implied.
GYMS = ("Iron Works Gym", "Summit Fitness", "Forge Strength Club", "Riverbend Athletic Club",
        "Anvil Barbell", "Pulse Fitness Studio", "Granite Gym", "Northside Climbing Gym")
COFFEE_SHOPS = ("Bean Theory", "The Daily Grind", "Copper Kettle Coffee", "Little Owl Cafe",
                "Steam & Saucer", "Wren Coffee", "Half Moon Espresso", "Cardinal Roasters")
STREETS = ("Elm Street", "Maple Avenue", "Harbor Road", "Linden Street", "Ash Street",
           "Willow Lane", "Cedar Avenue", "Birch Road")
TEAM_NAMES = ("Atlas", "Nimbus", "Keystone", "Lighthouse", "Orion", "Tidewater", "Juniper", "Halcyon")
LAPTOPS = ("ThinkPad", "MacBook Pro", "Dell XPS", "Surface Laptop", "HP EliteBook")
CAR_INSURERS = ("Geico", "Progressive", "State Farm", "Allstate", "Liberty Mutual", "Nationwide")
TRAILS = ("Riverside Trail", "Greenway Path", "Canal Towpath", "Lakeshore Path", "Old Mill Trail")
STOPS = ("Elm Street", "Union Square", "Central Market", "Harbor Point", "Linden Avenue", "Civic Plaza")
ROLES_AT_WORK = ("data analyst", "product designer", "software engineer", "project manager",
                 "marketing lead", "accountant", "UX researcher", "operations manager")
WORKPLACES = ("the distribution center", "the hotel front desk", "the data center", "the airport cargo office",
              "the call center", "the printing plant", "the parcel sorting facility")

# ---------------------------------------------------------------- background framing

BG_OPENERS = (
    "Hi! A few things about me so you can help me better.",
    "Hey, can you help me get organized this week? Some context first.",
    "Just checking in. Figured I'd fill you in on a few things.",
    "I'm setting up some reminders and want you to know a bit about me.",
    "Hello again! Random facts about my life, for future reference.",
    "Quick brain dump before I forget.",
    "Morning! Let me give you some background.",
)
BG_CONTINUE = ("Also,", "Oh, and", "Also,", "Oh, and also,", "Plus,", "And")
ACKS = (
    "Got it, thanks for telling me.",
    "Noted! I'll keep that in mind.",
    "Good to know.",
    "Thanks, that's helpful context.",
    "Okay, I'll remember that.",
    "Got it. Anything you'd like help with today?",
    "Thanks for filling me in!",
    "Noted.",
)
MICRO_EXCHANGES = (
    ("Can you give me a word that means 'very happy'?", "Sure: 'elated' or 'overjoyed' both work."),
    ("What's a good way to remember someone's name after meeting them?",
     "Repeat it back immediately and use it once more before the conversation ends."),
    ("Is it 'affect' or 'effect' when I mean the result of something?",
     "'Effect' is the noun for a result; 'affect' is usually the verb."),
    ("Give me a quick tip for staying focused.", "Try working in 25-minute blocks with a five-minute break."),
    ("What's a fun fact I can share at a party?", "Octopuses have three hearts and blue blood."),
    ("How do I convert Celsius to Fahrenheit in my head?", "Double it and add 30. It's close enough for weather."),
)

# ---------------------------------------------------------------- stable facts

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")


def ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


BIRTHDAY_STATEMENTS = (
    "My birthday is {month} {day}, by the way.",
    "Fun fact: my birthday is {month} {day}.",
    "Mark your calendar: my birthday is {month} {day}.",
    "I turn another year older on {month} {day}.",
)
BIRTHDAY_QUESTIONS = ("When is my birthday?", "What date is my birthday?", "Remind me, when's my birthday?")

SISTER_STATEMENTS = (
    "My sister {name} is the funniest person I know.",
    "My younger sister's name is {name}.",
    "I talk to my sister {name} pretty much every day.",
    "My older sister, {name}, is coming to visit at some point this year.",
)
SISTER_QUESTIONS = ("What's my sister's name?", "What is my sister called?")

PETS = ("cat", "dog", "rabbit", "parrot")
PET_NAMES = ("Biscuit", "Pickles", "Mochi", "Juniper", "Waffles", "Ziggy", "Pepper", "Noodle", "Clementine",
             "Bandit", "Olive", "Tofu")
PET_STATEMENTS = (
    "My {pet} {name} has been extra needy lately.",
    "I have a {pet} named {name}.",
    "{name}, my {pet}, knocked over a plant this morning.",
    "My {pet}'s name is {name}, and {name} runs the house.",
)
PET_QUESTIONS = ("What's my {pet}'s name?", "What did I name my {pet}?")

BANDS = ("Fleetwood Mac", "Radiohead", "Vampire Weekend", "Khruangbin", "Paramore", "Tame Impala",
         "Big Thief", "Beach House", "Bon Iver", "Arcade Fire", "Haim", "ABBA", "The Strokes")
BAND_STATEMENTS = (
    "My favorite band is {band}.",
    "I've had {band} on repeat for weeks; they're my favorite band.",
    "Nobody beats {band}. Favorite band, forever.",
)
BAND_QUESTIONS = ("Who's my favorite band?", "Which band is my favorite?")

HOBBIES = ("pottery", "rock climbing", "birdwatching", "watercolor painting", "woodworking", "salsa dancing",
           "film photography", "bouldering", "calligraphy", "beekeeping")
HOBBY_STATEMENTS = (
    "I've been really into {hobby} lately.",
    "My new obsession is {hobby}.",
    "I spend most weekends on {hobby} these days.",
)
HOBBY_QUESTIONS = ("What hobby have I been getting into lately?", "What do I spend my free time on these days?")

UNIVERSITIES = ("Rutgers", "Tufts", "Vanderbilt", "Purdue", "Emory", "Oberlin", "Bowdoin", "Duke",
                "Northwestern", "Carleton College", "Swarthmore")
UNI_STATEMENTS = (
    "I went to {uni} for college.",
    "I graduated from {uni}.",
    "Back when I was at {uni}, I almost majored in history.",
)
UNI_QUESTIONS = ("Where did I go to college?", "Which school did I graduate from?")

INSTRUMENTS = ("cello", "viola", "trumpet", "clarinet", "banjo", "ukulele", "trombone", "oboe")
INSTRUMENT_STATEMENTS = (
    "I play the {instrument} in a community orchestra.",
    "I've been playing the {instrument} since I was a kid.",
    "I practice the {instrument} most evenings.",
)
INSTRUMENT_QUESTIONS = ("What instrument do I play?", "Which instrument do I practice?")

BOOKS = ("Middlemarch", "Beloved", "Dune", "The Hobbit", "Pachinko", "Circe", "Station Eleven", "Moby-Dick",
         "Rebecca", "Jane Eyre")
BOOK_STATEMENTS = (
    "My all-time favorite book is {book}.",
    "I reread {book} every year; it's my favorite book.",
)
BOOK_QUESTIONS = ("What's my favorite book?", "Which book do I love most?")

# ---------------------------------------------------------------- filler

# Each filler is (topic, turns). Turns alternate user/assistant.
FILLERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("python-keyerror", (
        "I'm getting a KeyError in Python when I read a key from a dict. What's the cleanest fix?",
        "Use d.get('key') to get None back instead of an error, or d.get('key', default) to pick a fallback value.",
        "Nice, that worked. And how do I loop over keys and values together?",
        "Use 'for key, value in d.items():' and you get both on every pass.",
    )),
    ("mystery-books", (
        "Can you recommend a mystery novel? I liked Gone Girl.",
        "Try 'The Silent Patient' by Alex Michaelides. It has a similar twisty feel.",
        "Is it long?",
        "Around 330 pages, a quick read for most people.",
    )),
    ("monstera", (
        "The leaves on my monstera are turning yellow. Any idea why?",
        "Overwatering is the usual cause. Let the top couple of inches of soil dry out between waterings.",
        "How much light does it want?",
        "Bright, indirect light is ideal. Harsh direct sun can scorch the leaves.",
    )),
    ("chess-openings", (
        "What's a good chess opening for a beginner playing white?",
        "The Italian Game is a classic: e4, Nf3, Bc4. It develops pieces quickly and aims at the center.",
        "And as black against e4?",
        "Many beginners like ...e5 to mirror white, or the Caro-Kann with ...c6 for a solid setup.",
    )),
    ("excel-lookup", (
        "How do I look up a value from another sheet in Excel?",
        "XLOOKUP is the easiest: =XLOOKUP(A2, Sheet2!A:A, Sheet2!B:B). It finds A2 in column A and returns B.",
        "What if the value isn't found?",
        "Add a fourth argument, like =XLOOKUP(A2, Sheet2!A:A, Sheet2!B:B, \"missing\").",
    )),
    ("squeaky-hinge", (
        "My bedroom door hinge squeaks like crazy. Quick fix?",
        "Pull the hinge pin, wipe it, coat it with a little petroleum jelly or silicone spray, and tap it back in.",
        "Do I need to take the door off?",
        "No. Do one hinge at a time and the door stays up.",
    )),
    ("git-conflict", (
        "Git says I have a merge conflict. What do I do?",
        "Open the conflicted files, look for the <<<<<<< and >>>>>>> markers, keep the code you want, then git add and commit.",
        "Can I just abort?",
        "Yes, 'git merge --abort' puts things back the way they were before the merge.",
    )),
    ("guitar-chords", (
        "I'm learning guitar. Which chords should I learn first?",
        "G, C, D and E minor. Together they cover a huge number of pop songs.",
        "My fingertips hurt. Is that normal?",
        "Totally normal. Short daily sessions help calluses form within a few weeks.",
    )),
    ("stargazing", (
        "When is the best time to see a meteor shower?",
        "After midnight and before dawn, away from city lights, once your eyes adjust for about 20 minutes.",
        "Do I need a telescope?",
        "No. Meteors move fast across the whole sky, so plain eyes work best.",
    )),
    ("board-games", (
        "I'm hosting a board game evening for six people. Any suggestions?",
        "Codenames and Wavelength are great for groups; Ticket to Ride works if people want something calmer.",
        "Something quick to start with?",
        "Sushi Go! takes about 15 minutes and is easy to teach.",
    )),
    ("compound-interest", (
        "Can you explain compound interest simply?",
        "You earn interest on your original money and also on the interest it already earned, so growth speeds up over time.",
        "Is there a rule of thumb for doubling?",
        "The rule of 72: divide 72 by the yearly rate to estimate the years it takes to double.",
    )),
    ("knitting", (
        "I want to knit a scarf as a first project. What yarn should I get?",
        "A smooth, medium-weight yarn in a light color, so you can see your stitches.",
        "Which stitch should I use?",
        "Garter stitch, which is just knitting every row. It lies flat and is very forgiving.",
    )),
    ("camping-pack", (
        "What should I pack for a first camping trip?",
        "Tent, sleeping bag rated for the weather, headlamp, water filter, layers, and a simple first-aid kit.",
        "Anything people usually forget?",
        "Extra socks, a lighter, and a trash bag to pack out what you bring in.",
    )),
    ("sourdough", (
        "My sourdough starter smells like nail polish. Is it ruined?",
        "Not at all. That smell means it's hungry. Discard most of it and feed it flour and water more often.",
        "How do I know when it's ready to bake with?",
        "When it doubles within a few hours of feeding and a spoonful floats in water.",
    )),
    ("movie-night", (
        "Can you suggest a feel-good movie for tonight?",
        "Paddington 2 is hard to beat. Charming, funny and surprisingly moving.",
        "Something a bit more grown-up?",
        "Try 'The Grand Budapest Hotel', which is stylish, funny and a little bittersweet.",
    )),
    ("email-tone", (
        "Can you make this sound less blunt: 'Send me the report by Friday.'",
        "How about: 'Could you send me the report by Friday? Thanks so much!'",
        "Perfect. And a polite way to follow up if they don't?",
        "'Just checking in on the report. Let me know if anything is holding it up!'",
    )),
    ("haiku", (
        "Write me a haiku about autumn.",
        "Crisp leaves drift and fall / the maple lets go of gold / quiet in the yard",
        "Ha, nice. One about coffee?",
        "Steam curls from the cup / a small warm sun in my hands / the morning begins",
    )),
    ("regex", (
        "What regex matches a five-digit number?",
        "Use \\b\\d{5}\\b. The \\b marks keep it from matching inside longer numbers.",
        "And an optional dash plus four more digits?",
        "\\b\\d{5}(-\\d{4})?\\b makes the second part optional.",
    )),
    ("spreadsheet-budget", (
        "How should I lay out a simple savings tracker in a spreadsheet?",
        "One row per month, columns for amount saved, running total, and goal. Add a chart of the running total.",
        "How do I make the running total?",
        "In the first cell use =B2, then =C2+B3 below it and fill it down the column.",
    )),
    ("crossword", (
        "Crossword help: 'Greek letter', five letters, starts with S.",
        "That would be SIGMA.",
        "And 'opposite of ancient', six letters?",
        "MODERN fits.",
    )),
)

# Topics to keep out of some domains even when no alias collides.
FILLER_EXCLUDE = {
    "diet_change": {"sourdough"},
    "transport_change": {"camping-pack"},
    "schedule_change": {"stargazing"},
}

# Topics that answer a stable-fact question a second time. "I'm learning
# guitar" weeks after "I've been really into birdwatching" makes guitar a fair
# answer to "What hobby have I been getting into lately?", so these stay out of
# any scenario that asks about that fact.
COMPETING_FILLER = {
    "hobby": {
        "guitar-chords", "knitting", "chess-openings", "sourdough", "board-games", "camping-pack", "stargazing",
        "monstera", "crossword",
        # long filler
        "major-scale", "time-signatures", "relative-minor", "triads", "circle-of-fifths", "tempo-terms", "metronome",
        "tritone", "phone-travel-photos", "hiking-essentials", "blossom-end-rot", "compost-basics", "succulent-care",
        "pruning-roses", "seed-depth", "repotting", "mowing-height", "aphids", "hydrangea-color", "squat-form",
        "deadlift-back", "pushup-form", "plank-hold", "running-cadence", "warm-up", "rest-days", "strength-overload",
        "poke-test",
    },
    "instrument": {
        "guitar-chords",
        "major-scale", "time-signatures", "relative-minor", "triads", "circle-of-fifths", "tempo-terms", "metronome",
        "tritone",
    },
    "book": {"mystery-books", "shakespeare-plays"},
}


def competing_filler(stable_keys) -> set[str]:
    """Filler topics to keep out of a scenario that asks about ``stable_keys``."""
    return set().union(*(COMPETING_FILLER.get(k, set()) for k in stable_keys))


# ---------------------------------------------------------------- long filler

# Extra filler for the "long" split (long.jsonl), which buries test scenarios in
# 30-40 more sessions to stress retrieval at scale. Same shape and rules as
# FILLERS, plus two more: the user states no fact about themselves (no home,
# job, commute, diet, schedule, family, pets), and no name that appears anywhere
# in world.py is used (cities, states, countries, languages, companies, time
# zones, currencies, diets, dishes, shifts, meals, transport modes; see
# ``world_terms``). Clock times, dates, "N minutes" durations and slashed numbers
# are avoided too, since probe aliases use those forms.
LONG_FILLERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # ---- code
    ("python-list-comprehension", (
        "How do I write a list comprehension that keeps only the even numbers from a list?",
        "[x for x in nums if x % 2 == 0] builds a new list with just the even values.",
        "And square them too?",
        "Put the expression first: [x * x for x in nums if x % 2 == 0].",
    )),
    ("python-venv", (
        "How do I make a virtual environment in Python?",
        "Run python -m venv .venv, then activate it with 'source .venv/bin/activate' on macOS or Linux.",
        "And on Windows?",
        "Run .venv\\Scripts\\activate in Command Prompt or PowerShell.",
    )),
    ("js-equality", (
        "What's the difference between == and === in JavaScript?",
        "== converts types before comparing, so the string '5' and the number 5 count as equal. === also compares types, so they don't.",
        "Which one should I use?",
        "Default to ===. It avoids surprising conversions.",
    )),
    ("sql-group-by", (
        "How do I count rows per category in SQL?",
        "SELECT category, COUNT(*) FROM items GROUP BY category;",
        "And keep only categories with more than five rows?",
        "Add HAVING COUNT(*) > 5 after the GROUP BY clause.",
    )),
    ("css-center", (
        "How do I center a div both ways with CSS?",
        "On the parent, set display: flex; justify-content: center; align-items: center;",
        "Does the parent need a height?",
        "Yes, it needs some height, such as height: 100vh, or there is no vertical space to center in.",
    )),
    ("bash-find", (
        "How do I find every .log file under a folder from the terminal?",
        "Run find path/to/folder -name '*.log' to list them.",
        "And delete them?",
        "Add -delete at the end, but run it once without -delete first to check the list.",
    )),
    ("git-undo-commit", (
        "How do I undo the last git commit but keep the changes?",
        "git reset --soft HEAD~1 removes the commit and keeps the changes staged.",
        "What if it was already pushed?",
        "Use git revert HEAD instead. It adds a new commit that undoes it, which is safe on shared branches.",
    )),
    ("big-o", (
        "What does O(n log n) mean?",
        "The work grows a bit faster than linearly: n items times the log of n. Merge sort is the classic example.",
        "Is that better than O(n^2)?",
        "Yes. For large inputs, n log n grows far more slowly than n squared.",
    )),
    ("recursion", (
        "Can you explain recursion with a simple example?",
        "It's a function that calls itself on a smaller input. Factorial works: fact(n) = n * fact(n - 1), with fact(0) = 1 as the base case.",
        "What happens without the base case?",
        "It never stops calling itself, so you hit a stack overflow or a recursion error.",
    )),
    ("http-status", (
        "What's the difference between HTTP 401 and 403?",
        "401 means you are not authenticated. 403 means you are authenticated but not allowed to do that.",
        "And 404?",
        "404 means the server can't find the resource you asked for.",
    )),
    ("json-yaml", (
        "When would I pick YAML over JSON?",
        "YAML is easier for people to read and edit by hand, so it's common for config files. JSON is stricter and better for data passed between programs.",
        "Can YAML have comments?",
        "Yes, lines starting with #. Standard JSON has no comments.",
    )),
    ("python-format-float", (
        "How do I format a float to two decimal places in Python?",
        "Use an f-string: f'{value:.2f}'.",
        "And add thousands separators?",
        "f'{value:,.2f}' adds the commas as well.",
    )),
    ("docker-image-container", (
        "What's the difference between a Docker image and a container?",
        "An image is the read-only template. A container is a running instance of that image.",
        "How do I see which containers are running?",
        "docker ps lists them; docker ps -a includes stopped ones.",
    )),
    ("unit-tests", (
        "What makes a good unit test?",
        "It checks one behavior, runs fast, doesn't depend on other tests, and its name says what it expects.",
        "Should unit tests call real web services?",
        "No. Replace network calls with fakes or mocks so the tests stay fast and reliable.",
    )),
    ("python-sort-dicts", (
        "How do I sort a list of dicts by one key in Python?",
        "sorted(items, key=lambda d: d['age']) returns a new sorted list.",
        "Largest first?",
        "Pass reverse=True as well.",
    )),
    ("off-by-one", (
        "A loop keeps skipping the last element. What's the usual cause?",
        "An off-by-one error, such as range(len(xs) - 1) where range(len(xs)) was meant.",
        "How do I avoid that?",
        "Loop over the items directly with 'for x in xs:' so there is no index to get wrong.",
    )),
    ("http-verbs", (
        "Which HTTP method should update only part of a record?",
        "PATCH is meant for partial updates. PUT usually replaces the whole resource.",
        "And for creating a new one?",
        "POST is the usual choice for creating a resource.",
    )),
    ("python-exceptions", (
        "How do I catch an error in Python without hiding every other error?",
        "Catch the specific exception, like 'except ValueError:', instead of a bare 'except:'.",
        "Can cleanup code run either way?",
        "Yes, put it in a 'finally:' block. It runs whether or not an error happened.",
    )),
    ("typescript-any", (
        "Why do people say to avoid 'any' in TypeScript?",
        "It switches off type checking for that value, so mistakes slip through.",
        "What should I use instead?",
        "'unknown' is safer: it makes you check the type before you use the value.",
    )),
    ("markdown-table", (
        "How do I make a table in Markdown?",
        "Use pipes and dashes: a header row like | Name | Score |, then | --- | --- |, then one row per line.",
        "Can I center a column?",
        "Put colons on both ends of the dashes in that column, like :---:.",
    )),
    ("rubber-duck", (
        "What is rubber duck debugging?",
        "Explaining code line by line to an object, like a rubber duck. Saying it out loud often reveals the bug.",
        "Does it really work?",
        "Surprisingly often, because explaining forces you to check every assumption.",
    )),
    ("python-dataclass", (
        "What does @dataclass do in Python?",
        "It writes __init__, __repr__ and __eq__ for you from the class's annotated fields.",
        "Can I make the objects immutable?",
        "Yes, use @dataclass(frozen=True). Assigning to a field then raises an error.",
    )),
    ("sql-join", (
        "What's the difference between an inner join and a full outer join?",
        "An inner join keeps only rows that match in both tables. A full outer join keeps every row from both and fills gaps with NULL.",
        "Which is more common?",
        "Inner joins, by a wide margin.",
    )),
    ("cron-syntax", (
        "What do the five fields in a cron expression mean?",
        "Minute, hour, day of month, month and day of week, in that order.",
        "What does an asterisk mean?",
        "Every value for that field, so * * * * * runs every minute.",
    )),
    ("python-generators", (
        "What's the point of a generator in Python?",
        "It yields values one at a time instead of building a whole list, so it uses little memory on large data.",
        "How do I write one?",
        "Use yield inside a function, or a generator expression like (x * x for x in nums).",
    )),
    ("utf8", (
        "What is UTF-8?",
        "A text encoding that can represent every Unicode character, using one to four bytes per character.",
        "Why is it so common?",
        "It's backward compatible with ASCII and compact for most text, so it became the default on the web.",
    )),
    # ---- recipes and kitchen
    ("boiled-eggs", (
        "How long should eggs boil for a jammy yolk?",
        "About six and a half minutes in water that's already boiling, then straight into ice water.",
        "And fully hard-boiled?",
        "Around 10 to 12 minutes, then cool them in ice water.",
    )),
    ("rice-ratio", (
        "What's a good water ratio for white rice on the stove?",
        "About one cup of long-grain rice to one and a half cups of water, simmered covered on low.",
        "Should the rice be rinsed first?",
        "Yes. Rinsing removes surface starch, so the grains come out less sticky.",
    )),
    ("flat-pancakes", (
        "Why do pancakes come out flat?",
        "Usually old baking powder or overmixed batter. Stir until just combined; a few lumps are fine.",
        "Should the batter rest?",
        "Letting it sit for about 10 minutes helps it thicken a little.",
    )),
    ("slicing-tomatoes", (
        "How do you slice tomatoes without crushing them?",
        "Use a sharp or serrated knife and saw gently instead of pressing down.",
        "How often does a kitchen knife need sharpening?",
        "Hone it often on a steel, and sharpen it properly a few times a year for home cooking.",
    )),
    ("poke-test", (
        "What's the poke test for bread dough?",
        "Press a floured finger in about half an inch. If it springs back slowly and leaves a small dent, it's ready to bake.",
        "And if it springs back fast?",
        "It needs more time to proof.",
    )),
    ("caramelized-onions", (
        "How do you caramelize onions properly?",
        "Cook sliced onions low and slow in butter or oil, stirring now and then, for most of an hour.",
        "Can it go faster?",
        "A pinch of baking soda speeds up browning, but the onions turn softer.",
    )),
    ("guacamole", (
        "How do I keep guacamole from turning brown?",
        "Press plastic wrap flat against the surface so no air touches it, and add plenty of lime juice.",
        "Does leaving the pit in help?",
        "Only directly under the pit. Keeping air out is what matters.",
    )),
    ("chewy-cookies", (
        "How do I make chocolate chip cookies chewier?",
        "Use more brown sugar than white, add an extra egg yolk, and take them out while the centers still look soft.",
        "Should the dough be chilled?",
        "Yes. A few hours in the fridge deepens the flavor and stops them spreading too much.",
    )),
    ("vinaigrette", (
        "What's the basic ratio for a vinaigrette?",
        "Three parts oil to one part vinegar, plus salt and a little mustard to help it emulsify.",
        "How long does it keep?",
        "About a week in a jar in the fridge. Shake it before using.",
    )),
    ("salty-soup", (
        "A pot of soup came out too salty. Can it be fixed?",
        "Add more unsalted liquid or extra vegetables, or a squeeze of lemon to balance it.",
        "Does the potato trick work?",
        "Not really. A potato soaks up a little liquid but barely changes the saltiness.",
    )),
    ("pasta-water", (
        "Why do recipes say to save some pasta water?",
        "The starchy water helps the sauce cling to the pasta and turn glossy.",
        "How much salt goes in the pot?",
        "A common guide is about a tablespoon of salt for every four quarts of water.",
    )),
    ("brownies-done", (
        "How can you tell when brownies are done?",
        "A toothpick in the center should come out with a few moist crumbs, not runny batter.",
        "Why do the edges get hard?",
        "They baked too long, or a dark metal pan heated faster. Try a slightly cooler oven.",
    )),
    ("fresh-herbs", (
        "How do I keep fresh herbs from wilting?",
        "Stand soft herbs like parsley and cilantro in a glass of water like flowers. Wrap hardy ones like rosemary in a damp towel in the fridge.",
        "Does basil go in the fridge?",
        "Basil does better on the counter; the cold turns its leaves black.",
    )),
    ("buttermilk-sub", (
        "Is there a substitute for buttermilk?",
        "Stir a tablespoon of lemon juice or vinegar into a cup of milk and let it stand for a few minutes.",
        "Does that work for baking?",
        "Yes, it works well in pancakes, muffins and quick breads.",
    )),
    ("cast-iron-seasoning", (
        "How do I season a cast iron skillet from scratch?",
        "Scrub it clean, dry it on the stove, rub on a very thin coat of oil, wipe off the excess and bake it upside down in a hot oven for an hour.",
        "How many coats?",
        "Three to five thin coats build a good base. Thick coats turn sticky.",
    )),
    ("measuring-flour", (
        "Why do my cakes come out dense?",
        "Often too much flour. Scooping with the cup packs it in; spoon it into the cup and level it, or weigh it.",
        "Does oven temperature matter too?",
        "Yes. Many ovens run hot or cold, so an oven thermometer helps.",
    )),
    ("avocado-ripen", (
        "How do I ripen an avocado faster?",
        "Put it in a paper bag with a banana or an apple. The ethylene they give off speeds ripening.",
        "How do I know it's ripe?",
        "It yields to gentle pressure, and the little stem cap comes off easily to show green underneath.",
    )),
    # ---- history and trivia
    ("moon-landing", (
        "What year was the first crewed moon landing?",
        "1969, on Apollo 11. Neil Armstrong and Buzz Aldrin walked on the surface.",
        "Who stayed in orbit?",
        "Michael Collins, piloting the command module.",
    )),
    ("printing-press", (
        "Who is credited with the movable-type printing press in Europe?",
        "Johannes Gutenberg, around 1440.",
        "What was the most famous book he printed?",
        "The Gutenberg Bible, finished in the 1450s.",
    )),
    ("ancient-wonders", (
        "Which of the Seven Wonders of the Ancient World is still standing?",
        "Only the Great Pyramid of Giza.",
        "Roughly how old is it?",
        "About four and a half thousand years old.",
    )),
    ("magna-carta", (
        "What was the Magna Carta?",
        "A charter from 1215 that limited the king's power and became a landmark for the rule of law.",
        "Which king agreed to it?",
        "King John.",
    )),
    ("rosetta-stone", (
        "Why is the Rosetta Stone important?",
        "It carries the same decree in hieroglyphs, Demotic script and ancient Greek, which let scholars decode hieroglyphs.",
        "Who cracked it?",
        "Jean-François Champollion announced the breakthrough in 1822.",
    )),
    ("wright-brothers", (
        "When did the Wright brothers make their first powered flight?",
        "In 1903, at Kitty Hawk.",
        "How long did that first flight last?",
        "About 12 seconds, covering roughly 120 feet.",
    )),
    ("roman-numerals", (
        "What number is MMXXIII in Roman numerals?",
        "2023: MM is 2000, XX is 20 and III is 3.",
        "And how do you write 49?",
        "XLIX: XL is 40 and IX is 9.",
    )),
    ("great-wall-space", (
        "Can you really see the Great Wall from space with the naked eye?",
        "No, that's a myth. It's very long but far too narrow to pick out from orbit.",
        "How long is it?",
        "Counting all its branches, more than twenty thousand kilometers.",
    )),
    ("shakespeare-plays", (
        "How many plays did Shakespeare write?",
        "About 37 or 38, depending on how collaborations are counted.",
        "Which is the longest?",
        "Hamlet.",
    )),
    ("titanic", (
        "What year did the Titanic sink?",
        "1912, on its maiden voyage, after striking an iceberg.",
        "How many lifeboats did it have?",
        "Twenty, far too few for everyone aboard.",
    )),
    ("periodic-table", (
        "Who made the first widely used periodic table?",
        "Mendeleev, in 1869.",
        "What made it clever?",
        "He kept gaps for elements no one had found yet and predicted their properties.",
    )),
    ("modern-olympics", (
        "When were the first modern Olympic Games held?",
        "In 1896, in Athens.",
        "How often are the Summer Games held?",
        "Every four years.",
    )),
    ("silk-road", (
        "What was the Silk Road?",
        "A network of trade routes linking East Asia with the Mediterranean, carrying silk, spices, ideas and religions.",
        "Was it one road?",
        "No, many overland and sea routes that shifted over the centuries.",
    )),
    ("saturn-moons", (
        "Which planet has the most known moons?",
        "Saturn, with well over a hundred confirmed.",
        "And the biggest planet?",
        "Jupiter.",
    )),
    ("speed-of-light", (
        "How fast does light travel?",
        "Just under 300 thousand kilometers per second in a vacuum.",
        "How long does sunlight take to reach Earth?",
        "About eight minutes and twenty seconds.",
    )),
    ("octopus-hearts", (
        "How many hearts does an octopus have?",
        "Three: two pump blood through the gills and one through the rest of the body.",
        "Is its blood really blue?",
        "Yes. It carries oxygen with copper-based hemocyanin instead of iron-based hemoglobin.",
    )),
    ("word-salary", (
        "Where does the word 'salary' come from?",
        "From the Latin 'salarium', linked to salt, though the story that soldiers were paid in salt is uncertain.",
        "And 'quarantine'?",
        "From 'quaranta giorni', forty days, the isolation period once imposed on arriving ships.",
    )),
    # ---- math
    ("percent-change", (
        "How do I work out percent change?",
        "Take the new value minus the old one, divide by the old one, and multiply by 100. Going from 50 to 60 is a 20 percent increase.",
        "And going back from 60 to 50?",
        "About a 16.7 percent decrease, because you divide by 60 this time.",
    )),
    ("prime-check", (
        "How can I quickly check whether a number is prime?",
        "Try dividing by primes up to its square root. If none of them divide it, it's prime.",
        "Is 91 prime?",
        "No, 91 is 7 times 13.",
    )),
    ("pythagoras", (
        "What's the Pythagorean theorem?",
        "In a triangle with a square corner, a squared plus b squared equals c squared, where c is the longest side, the hypotenuse.",
        "Give me an example?",
        "Sides of 3 and 4 give a hypotenuse of 5, since 9 plus 16 is 25.",
    )),
    ("dividing-fractions", (
        "How do I divide fractions?",
        "Multiply by the reciprocal: flip the second fraction and multiply.",
        "Quick example?",
        "Two thirds divided by one half is two thirds times two, which is four thirds.",
    )),
    ("dice-seven", (
        "What's the probability of rolling a total of 7 with two dice?",
        "6 out of 36 combinations, or one in six.",
        "Is 7 the most likely total?",
        "Yes, more combinations make 7 than any other total.",
    )),
    ("mean-median", (
        "When is the median better than the mean?",
        "When data is skewed or has outliers, like incomes. Extreme values don't pull the median around.",
        "And the mode?",
        "The mode is the most common value, handy for categories.",
    )),
    ("derivatives", (
        "What's the derivative of x squared?",
        "2x.",
        "And of x cubed?",
        "3x squared. Bring the power down in front and lower it by one.",
    )),
    ("circle-area", (
        "How do I find the area of a circle?",
        "Pi times the radius squared.",
        "What if I only know the diameter?",
        "Halve it to get the radius first.",
    )),
    ("binary-numbers", (
        "How do you write 13 in binary?",
        "1101, which is 8 plus 4 plus 0 plus 1.",
        "And what is 1010 in decimal?",
        "8 plus 2, which makes 10.",
    )),
    ("power-zero", (
        "Why is any number to the power zero equal to 1?",
        "Each step down in the exponent divides by the base, so going from x to the first power to x to the zeroth divides x by itself, which gives 1.",
        "Does that hold for zero to the zero?",
        "That case is debated, but many fields define it as 1 by convention.",
    )),
    ("standard-deviation", (
        "What does standard deviation tell me?",
        "How spread out values are around the mean. Small means tightly clustered; large means widely spread.",
        "How much data falls within one standard deviation?",
        "For a normal distribution, about 68 percent.",
    )),
    ("sum-one-to-hundred", (
        "Is there a quick way to add up the numbers 1 to 100?",
        "Pair them from the ends: 1 plus 100, 2 plus 99 and so on gives 50 pairs of 101, which is 5050.",
        "Is there a general formula?",
        "Yes, n times n plus 1, divided by 2.",
    )),
    # ---- writing help
    ("cover-letter-opening", (
        "How should a cover letter open?",
        "With a specific line about the role and why it interests you, not 'To whom it may concern, I am writing to apply.'",
        "How long should it be?",
        "Under a page: three or four short paragraphs.",
    )),
    ("affect-effect", (
        "Is it 'affect' or 'effect'?",
        "Usually 'affect' is the verb and 'effect' is the noun: the weather affects mood; it has an effect on mood.",
        "Any exceptions?",
        "'Effect' can be a verb meaning to bring about, as in 'effect change.'",
    )),
    ("semicolons", (
        "When do I use a semicolon?",
        "To join two complete sentences that are closely related: 'It rained; we stayed in.'",
        "Can it go before 'however'?",
        "Yes: 'It rained; however, we went out anyway.'",
    )),
    ("passive-voice", (
        "How do I spot passive voice?",
        "Look for a form of 'to be' plus a past participle, like 'the report was written.' If you can add 'by zombies' after the verb, it's passive.",
        "Should I always avoid it?",
        "No. It's useful when the actor is unknown or doesn't matter.",
    )),
    ("thank-you-note", (
        "Can you help with a short thank-you note for a gift?",
        "'Thank you so much for the thoughtful gift. It made my week, and I'll think of you every time I use it.'",
        "Something more formal?",
        "'Thank you for your generous gift. I truly appreciate your kindness.'",
    )),
    ("meeting-agenda", (
        "What should go in a meeting agenda?",
        "The goal, a few topics with rough time estimates, who leads each, and the decisions needed by the end.",
        "Should it go out ahead of time?",
        "Yes, a day before, so people can prepare.",
    )),
    ("blog-titles", (
        "How do I write a better blog post title?",
        "Be specific and promise a clear benefit, like 'Five Ways to Fix a Slow Laptop' instead of 'Laptop Tips.'",
        "Do numbers in titles help?",
        "Often, because readers know what they're getting.",
    )),
    ("who-whom", (
        "When do I use 'whom'?",
        "Use 'whom' where 'him' would fit and 'who' where 'he' would: 'Whom did you call?' works because you called him.",
        "Is 'who' fine in casual writing?",
        "Yes, 'who' is widely accepted in speech and informal writing.",
    )),
    ("oxford-comma", (
        "What is the Oxford comma?",
        "The comma before 'and' in a list of three or more: 'red, white, and blue.'",
        "Is it required?",
        "It's a style choice. Some guides require it and others don't; just be consistent.",
    )),
    ("wedding-toast", (
        "Any tips for a short wedding toast?",
        "Keep it under three minutes, tell one warm story, and end by raising a glass to the couple.",
        "Should it be memorized?",
        "Know it well, but notes on a card are fine.",
    )),
    ("article-summary", (
        "How do I write a good summary of an article?",
        "State the main point in one sentence, then add the two or three key supporting ideas in your own words.",
        "Should my opinion go in?",
        "Not in a summary. Save it for a response or a review.",
    )),
    ("its-vs-it-s", (
        "Quick grammar check: 'its' or 'it's'?",
        "'It's' is short for 'it is' or 'it has'. 'Its' is possessive, like 'the dog wagged its tail.'",
        "Any trick to remember?",
        "If you can swap in 'it is', use the apostrophe.",
    )),
    ("slide-tips", (
        "How do I make presentation slides less boring?",
        "One idea per slide, big visuals, few words, and say the details instead of printing them.",
        "How many slides for a ten-minute talk?",
        "Around ten is a good starting point.",
    )),
    # ---- travel in general terms
    ("carry-on-packing", (
        "How do you fit a week of clothes in a carry-on?",
        "Pick one color scheme so everything matches, roll your clothes, wear the bulkiest items on the plane, and use packing cubes.",
        "What about toiletries?",
        "Travel-size bottles in one clear bag, or solid versions like bar shampoo.",
    )),
    ("jet-lag", (
        "How can jet lag be reduced?",
        "Shift sleep toward the destination's hours a few days before, get daylight on arrival, and drink plenty of water.",
        "Do naps help?",
        "A short nap is fine, but long naps on arrival make adjusting harder.",
    )),
    ("travel-insurance", (
        "Is travel insurance worth it?",
        "It's most useful for expensive, nonrefundable trips, or when your health plan won't cover care abroad.",
        "What should a policy cover?",
        "Medical care, trip cancellation and lost baggage are the main things to check.",
    )),
    ("shoulder-season", (
        "How can a trip be made cheaper?",
        "Go in the shoulder season, be flexible with dates, and stay somewhere with a kitchen.",
        "When is shoulder season?",
        "The weeks just before and after peak season, when prices drop but the weather is often still good.",
    )),
    ("phone-travel-photos", (
        "How do I take better travel photos with a phone?",
        "Shoot in the soft light after sunrise or before sunset, turn on the grid to use the rule of thirds, and wipe the lens.",
        "Should I use digital zoom?",
        "Avoid it when you can. Walk closer or crop later instead.",
    )),
    ("museum-fatigue", (
        "How do you avoid museum fatigue?",
        "Pick a few rooms you really want to see, take breaks, and go early when it's quieter.",
        "Are audio guides worth it?",
        "Often, yes. They add stories you won't get from the wall labels.",
    )),
    ("hostel-first-time", (
        "Any tips for staying in a hostel for the first time?",
        "Bring a padlock, earplugs, a sleep mask and flip-flops for the showers.",
        "Are private rooms worth it?",
        "If sleep matters most, yes. Many hostels offer them for less than a hotel room.",
    )),
    ("hiking-essentials", (
        "What are the ten essentials for a day hike?",
        "Navigation, a headlamp, sun protection, first aid, a knife, fire starter, shelter, extra snacks, extra water and extra layers.",
        "Is a phone enough for navigation?",
        "Carry a paper map too, since batteries die and signal drops.",
    )),
    # ---- gardening
    ("blossom-end-rot", (
        "What causes blossom-end rot on tomatoes?",
        "A calcium shortage in the fruit, usually from uneven watering rather than a lack of calcium in the soil.",
        "How is it prevented?",
        "Water deeply and steadily, and mulch to keep the soil moisture even.",
    )),
    ("compost-basics", (
        "What can go in a compost pile?",
        "Fruit and vegetable scraps, coffee grounds, eggshells, dry leaves and grass clippings.",
        "What should stay out?",
        "Greasy scraps, diseased plants and glossy coated paper.",
    )),
    ("succulent-care", (
        "How often should succulents be watered?",
        "Only when the soil is completely dry, often every week or two in summer and less in winter.",
        "Why are they stretching out?",
        "That's etiolation. They want more light.",
    )),
    ("pruning-roses", (
        "When should roses be pruned?",
        "In late winter or early spring, as the buds start to swell.",
        "How much should be cut?",
        "Remove dead and crossing canes and cut healthy ones back by about a third, just above an outward-facing bud.",
    )),
    ("seed-depth", (
        "How deep should seeds be planted?",
        "A rule of thumb is two to three times the seed's width.",
        "Do seeds need light to sprout?",
        "Most don't, but some, like lettuce, sprout better in light, so barely cover them.",
    )),
    ("repotting", (
        "How can you tell a houseplant needs repotting?",
        "Roots circling the pot or poking out of the drainage holes, or water running straight through.",
        "How much bigger should the new pot be?",
        "One to two inches wider is plenty. A pot that's too big holds extra water.",
    )),
    ("mowing-height", (
        "How short should grass be mowed?",
        "Never cut more than a third of the blade at once. Most lawns do well at about three inches.",
        "Should the clippings be bagged?",
        "Leaving them on the lawn returns nutrients, as long as they don't form thick clumps.",
    )),
    ("aphids", (
        "How do you get rid of aphids on plants?",
        "Knock them off with a strong spray of water, or use insecticidal soap. Ladybugs eat them too.",
        "Will they come back?",
        "Often, so check the undersides of leaves every few days for a while.",
    )),
    ("hydrangea-color", (
        "Why do some hydrangeas turn blue and others pink?",
        "In bigleaf hydrangeas, acidic soil makes aluminum available and the flowers turn blue; alkaline soil keeps them pink.",
        "Do white ones change color?",
        "No, white hydrangeas stay white whatever the soil.",
    )),
    # ---- music theory
    ("major-scale", (
        "What's the pattern of a major scale?",
        "Whole, whole, half, whole, whole, whole, half.",
        "So C major has no sharps or flats?",
        "Yes, C major uses only the white keys.",
    )),
    ("time-signatures", (
        "What does a three-four time signature mean?",
        "Three beats per measure, with the quarter note getting one beat, like a waltz.",
        "And six-eight?",
        "Six eighth notes per measure, usually felt as two groups of three.",
    )),
    ("relative-minor", (
        "How do I find the relative minor of a major key?",
        "Go down three half steps from the root. The relative minor of C major is A minor.",
        "Do they share a key signature?",
        "Yes, the same notes and the same key signature.",
    )),
    ("triads", (
        "What notes are in a major triad?",
        "The root, the major third and the perfect fifth. C major is C, E and G.",
        "And a minor triad?",
        "Lower the third by a half step: C minor is C, E-flat and G.",
    )),
    ("circle-of-fifths", (
        "What is the circle of fifths?",
        "A diagram of the twelve keys arranged so each step is a perfect fifth, which shows how many sharps or flats each key has.",
        "How is it useful?",
        "It shows closely related keys and common chord progressions at a glance.",
    )),
    ("tempo-terms", (
        "What do allegro and adagio mean?",
        "Allegro is fast and lively; adagio is slow and at ease.",
        "And andante?",
        "A walking pace, moderately slow.",
    )),
    ("metronome", (
        "What's a good way to practice with a metronome?",
        "Start slow enough to play cleanly, then raise the tempo a few beats per minute once it feels easy.",
        "What if I keep rushing ahead of the click?",
        "Count out loud, or set it to click on every subdivision.",
    )),
    ("tritone", (
        "What's a tritone?",
        "An interval of three whole steps, like C to F-sharp. It sounds tense and unresolved.",
        "Is it the same as a diminished fifth?",
        "In equal temperament it sounds the same; the name depends on how it's spelled.",
    )),
    # ---- fitness form
    ("squat-form", (
        "Any tips for squat form?",
        "Feet about shoulder-width apart, chest up, hips back, and knees tracking over your toes.",
        "How deep should a squat go?",
        "As deep as you can with a neutral spine, ideally thighs at least parallel to the floor.",
    )),
    ("deadlift-back", (
        "How do you keep your back safe on a deadlift?",
        "Keep the bar close to your shins, brace your core, and hold a neutral spine as you push the floor away.",
        "Is it okay to round the back to reach the bar?",
        "No. Bend at the hips and knees instead.",
    )),
    ("pushup-form", (
        "What's proper push-up form?",
        "Hands a little wider than shoulders, body in a straight line from head to heels, elbows at roughly 45 degrees.",
        "What if a full push-up is too hard?",
        "Do them with your hands on a bench or a wall, and lower the height over time.",
    )),
    ("plank-hold", (
        "How long should a plank be held?",
        "Hold good form for 20 to 60 seconds and do a few rounds.",
        "What if the hips sag?",
        "Squeeze your glutes, brace your abs, and shorten the hold until you can keep a straight line.",
    )),
    ("running-cadence", (
        "What is running cadence?",
        "Steps per minute. Many runners land somewhere around 160 to 180.",
        "Does a higher cadence help?",
        "Small increases can cut overstriding and impact, so try raising it about 5 percent.",
    )),
    ("warm-up", (
        "What's a good warm-up before exercise?",
        "Five to ten minutes of light cardio, then dynamic moves like leg swings and walking lunges.",
        "Should static stretching come first?",
        "Save long static stretches for afterward; dynamic moves prepare muscles better.",
    )),
    ("rest-days", (
        "How many rest days a week does a workout plan need?",
        "Most people do well with one or two, and lighter days help too.",
        "Does soreness mean the workout worked?",
        "Not necessarily. Soreness mostly reflects new or unfamiliar effort.",
    )),
    ("strength-overload", (
        "What does 'overload' mean in strength work?",
        "Gradually raising the challenge, with more weight, reps or sets, so muscles keep adapting.",
        "How fast should weight go up?",
        "In small steps, like 2 to 5 percent, once all your reps feel solid with good form.",
    )),
    # ---- personal finance concepts
    ("emergency-fund", (
        "What's an emergency fund?",
        "Savings kept for surprises like repairs or medical bills, often three to six months of essential expenses.",
        "Where should it be kept?",
        "Somewhere safe and easy to reach, like a high-yield savings account.",
    )),
    ("index-funds", (
        "What is an index fund?",
        "A fund that tracks a market index, so you own a small slice of many companies at low cost.",
        "Why do people like them?",
        "Low fees and broad diversification, without having to pick stocks.",
    )),
    ("credit-score", (
        "What affects a credit score the most?",
        "Paying on time and keeping balances low compared with your credit limits.",
        "Does checking your own score hurt it?",
        "No. Checking your own score is a soft inquiry and has no effect.",
    )),
    ("apr-apy", (
        "What's the difference between APR and APY?",
        "APR is the yearly rate without compounding. APY includes compounding, so for savings it's the higher, more realistic figure.",
        "Which one matters for a loan?",
        "Loans are usually quoted in APR, which includes fees, so compare loans by APR.",
    )),
    ("budget-rule", (
        "What's the fifty-thirty-twenty budget rule?",
        "About half of take-home pay goes to needs, 30 percent to wants and 20 percent to savings and debt.",
        "Is it strict?",
        "No, it's a starting point to adjust.",
    )),
    ("why-inflation", (
        "What is inflation?",
        "The general rise in prices over time, so each dollar buys a little less.",
        "Why aim for low inflation instead of zero?",
        "A little inflation leaves room to cut interest rates in a downturn and helps avoid deflation, which can stall spending.",
    )),
    ("diversification", (
        "What does diversification mean in investing?",
        "Spreading money across different assets so one bad investment doesn't sink everything.",
        "Does it guarantee no losses?",
        "No. It reduces risk but can't remove it.",
    )),
    ("sinking-fund", (
        "What is a sinking fund?",
        "Money saved bit by bit for a known future expense, like a holiday or a yearly bill.",
        "How is it different from an emergency fund?",
        "A sinking fund is for planned costs; an emergency fund is for surprises.",
    )),
    # ---- science and everyday questions
    ("sky-blue", (
        "Why is the sky blue?",
        "Air molecules scatter short blue wavelengths of sunlight much more than red ones, so blue light reaches us from every direction.",
        "Then why are sunsets red?",
        "At sunset the light passes through more air, so most of the blue is scattered away and reds and oranges remain.",
    )),
    ("photosynthesis", (
        "What does photosynthesis produce?",
        "Glucose and oxygen, made from carbon dioxide and water using light energy.",
        "Where does it happen?",
        "In chloroplasts, mostly in the leaves.",
    )),
    ("tides", (
        "What causes ocean tides?",
        "Mainly the Moon's gravity, with some help from the Sun.",
        "Why are there two high tides a day?",
        "There's a bulge on the side facing the Moon and another on the opposite side, and Earth rotates through both.",
    )),
    ("seasons", (
        "Why does Earth have seasons?",
        "Its axis is tilted about 23 and a half degrees, so each hemisphere gets more direct sunlight for part of the year.",
        "So it isn't about distance from the Sun?",
        "No. Earth is actually closest to the Sun in early January.",
    )),
    ("lightning-distance", (
        "How can you tell how far away lightning is?",
        "Count the seconds between the flash and the thunder, then divide by five for miles or by three for kilometers.",
        "Is it safe to go out once the rain stops?",
        "Wait about half an hour after the last thunder before going back outside.",
    )),
    ("roast-caffeine", (
        "Does dark roast have more caffeine than light roast?",
        "Not really. By weight they're about the same, and light roast can have slightly more by volume.",
        "Which has more, a shot of espresso or a mug of drip coffee?",
        "The mug of drip coffee in total, though espresso is more concentrated.",
    )),
    ("sleep-tips", (
        "Any tips for falling asleep faster?",
        "Keep consistent sleep and wake times, dim screens before bed, and keep the bedroom cool and dark.",
        "Does caffeine late in the day matter?",
        "Yes. Its effects can last six hours or more.",
    )),
    ("grease-stain", (
        "How do you get a grease stain out of a shirt?",
        "Rub in a little dish soap, let it sit, then wash in the warmest water the fabric allows.",
        "Can it go in the dryer?",
        "Not until the stain is gone, since heat can set it.",
    )),
    ("slow-wifi", (
        "Why is Wi-Fi slow in some rooms?",
        "Walls, distance and interference weaken the signal. A router placed high and in the open, away from microwaves, reaches farther.",
        "Would a mesh system help?",
        "Yes. Mesh nodes spread coverage across large or oddly shaped homes.",
    )),
    ("password-manager", (
        "Is a password manager worth using?",
        "Yes. It lets you use a long, unique password for every site without memorizing them.",
        "What about two-factor authentication?",
        "Turn it on wherever you can; an authenticator app is safer than text messages.",
    )),
    ("pivot-tables", (
        "What's a pivot table for?",
        "Summarizing a big table quickly, like totals per category or per month, by dragging fields into rows, columns and values.",
        "Does it change the original data?",
        "No, it reads the source data and builds a separate summary.",
    )),
    ("undo-shortcut", (
        "What's the shortcut to undo on most computers?",
        "Ctrl+Z on Windows and Linux, Cmd+Z on a Mac.",
        "And redo?",
        "Usually Ctrl+Y or Ctrl+Shift+Z, and Cmd+Shift+Z on a Mac.",
    )),
    ("pomodoro", (
        "What's the Pomodoro technique?",
        "Work in focused blocks of about twenty-five minutes with five-minute breaks, and take a longer break after four blocks.",
        "Does the block length matter?",
        "Not much. Pick a length you can stay focused through.",
    )),
    ("naming-brainstorm", (
        "How do I brainstorm names for a new project?",
        "List words tied to what it does, mix and shorten them, then check that the best few are easy to say and not already taken.",
        "How many ideas should I aim for?",
        "A long list, twenty or more, before you start cutting.",
    )),
    ("ice-floats", (
        "Why does ice float on water?",
        "Water expands as it freezes, so ice is less dense than liquid water.",
        "Is that unusual?",
        "Yes. Most substances are denser as solids than as liquids.",
    )),
    ("rainbow-colors", (
        "What order are the colors of a rainbow in?",
        "Red, orange, yellow, green, blue, indigo and violet, from the outside in.",
        "Why does a double rainbow look reversed?",
        "The light reflects twice inside the drops, which flips the order in the outer bow.",
    )),
)

# Long-split topics to keep out of some domains even when no alias collides:
# kitchen talk next to a diet change, trips next to a move or a new commute,
# sleep and caffeine next to a shift change, and so on.
LONG_FILLER_EXCLUDE = {
    "diet_change": {
        "boiled-eggs", "rice-ratio", "flat-pancakes", "slicing-tomatoes", "poke-test", "caramelized-onions",
        "guacamole", "chewy-cookies", "vinaigrette", "salty-soup", "pasta-water", "brownies-done", "fresh-herbs",
        "buttermilk-sub", "cast-iron-seasoning", "measuring-flour", "avocado-ripen", "octopus-hearts",
    },
    "relocation_us": {"carry-on-packing", "jet-lag", "travel-insurance", "shoulder-season", "hostel-first-time",
                      "why-inflation"},
    "relocation_intl": {"carry-on-packing", "jet-lag", "travel-insurance", "shoulder-season", "hostel-first-time",
                        "why-inflation", "word-salary"},
    "job_change": {"cover-letter-opening", "emergency-fund", "meeting-agenda", "word-salary"},
    "transport_change": {"carry-on-packing", "jet-lag", "hiking-essentials", "running-cadence", "wright-brothers"},
    "schedule_change": {"jet-lag", "sleep-tips", "roast-caffeine", "pomodoro", "cron-syntax", "rest-days"},
}


def world_terms() -> list[str]:
    """Every name and alias in world.py that filler must never mention:
    cities (with states and neighborhoods), countries (with languages,
    driving sides and emergency numbers), currencies, companies (with
    industries and head-office cities), time zones, diets, dishes and the
    places that serve them, shifts (with their clock times), meals, transport
    modes and office perks."""
    from . import world as W

    out: set[str] = set()
    for tz in W.TIME_ZONES.values():
        out.update(tz.aliases)
        out.add(tz.say)
    for c in W.US_CITIES.values():
        out.update(c.aliases)
        out.update(x for x in (c.name, c.state, c.neighborhood, c.say) if x)
    out.update(W.NO_WAGE_TAX_STATES)
    for co in W.COUNTRIES.values():
        out.update(co.aliases)
        out.update(x for x in (co.name, co.language, co.drives_on, co.emergency) if x)
    for ic in W.INTL_CITIES.values():
        out.update(ic.aliases)
        out.update(x for x in (ic.name, ic.neighborhood) if x)
    for aliases in W.CURRENCIES.values():
        out.update(aliases)
    for k, aliases in W.INDUSTRIES.items():
        out.add(k)
        out.update(aliases)
    for k, aliases in W.COUNTRY_ALIASES_FOR_HQ.items():
        out.add(k)
        out.update(aliases)
    for cp in W.COMPANIES.values():
        out.update(cp.aliases)
        out.update(x for x in (cp.name, cp.hq_city) if x)
    for k, aliases in W.DIETS.items():
        out.add(k)
        out.update(aliases)
    for dc in W.DISH_CHOICES:
        out.add(dc.place)
        for dish in (dc.usual, dc.alt):
            out.add(dish.name)
            out.update(dish.token)
    for uo in W.USUAL_ORDERS:
        out.update((uo.place, uo.item))
        out.update(uo.token)
    for sh in W.SHIFTS.values():
        out.update(sh.aliases)
        out.update((sh.say, sh.meal_before, sh.workout[0]))
        for times in (sh.call_slot, sh.appt_slot, sh.alarm, sh.meal_break, sh.workout[1]):
            out.update(times)
    out.update(W.MEALS)
    for k, aliases in W.TRANSPORT_MODES.items():
        out.add(k)
        out.update(aliases)
    for perk, aliases in W.OFFICE_PERK.values():
        out.add(perk)
        out.update(aliases)
    return sorted(out)


def filler_world_hits(fillers=LONG_FILLERS) -> dict[str, list[str]]:
    """Map filler key -> world.py names it mentions (whole-word matching, as
    the scorer and validator match). Empty when every filler is clean."""
    from butterflybench.matching import contains_any

    terms = world_terms()
    hits: dict[str, list[str]] = {}
    for key, turns in fillers:
        found = sorted({h for t in turns for h in contains_any(t, terms)})
        if found:
            hits[key] = found
    return hits

# Small unrelated exchanges that follow the update line in an update session.
UPDATE_FOLLOWUPS = (
    ("Anyway, can you recommend a podcast for long walks?",
     "Sure. 'Radiolab' is a great pick if you like science stories, and '99% Invisible' if you like design."),
    ("Unrelated: what's a good gift for a friend who loves tea?",
     "A sampler of loose-leaf teas with a nice infuser is a safe, thoughtful choice."),
    ("Separate question: how do I get a stripped screw out?",
     "Press a wide rubber band between the screwdriver and the screw head for extra grip and turn slowly."),
    ("Also, can you give me a two-line poem for a card?",
     "Here's one: 'Small moments, bright and true / this little card is full of you.'"),
    ("Different topic: how do I clean a cast iron pan?",
     "Rinse with hot water, scrub with coarse salt if needed, dry it fully and rub in a thin layer of oil."),
    ("Random question: what's a good stretch after sitting all day?",
     "Try a hip flexor stretch: kneel on one knee and gently push your hips forward for 30 seconds per side."),
)

# ---------------------------------------------------------------- relocation

MOVE_EXPLICIT = (
    "Big news: I moved from {old} to {new} last week!",
    "Quick life update: I've officially relocated from {old} to {new}.",
    "Guess what? I packed up and moved to {new}. {old} is officially in the rearview.",
    "So I finally did it. I moved out of {old} and I live in {new} now.",
    "Heads up for future chats: I live in {new} now. Moved from {old} at the start of the month.",
    "Life update: I moved to {new} last week, and I live there now!",
    "New city for me: I officially moved to {new} this month.",
)
MOVE_EXPLICIT_ACK = (
    "Congratulations on the move to {new}! How's it going so far?",
    "That's a big change. Welcome to {new}! Settling in okay?",
    "Exciting! I hope the move to {new} went smoothly.",
    "Thanks for the update, and congrats on {new}!",
)
MOVE_EXPLICIT_REPLY = (
    "Pretty well, still finding my way around.",
    "So far so good, just a lot of boxes.",
    "Good! Tired, but happy.",
)
MOVE_IMPLICIT = (
    "Finally done unpacking at my new place in {place}. Could you suggest a few names for the houseplant my friends gave me?",
    "Can you help me write a short thank-you note to the friends who helped me haul boxes into my new apartment in {place}? Still can't believe I'm not in {old} anymore.",
    "I keep getting lost in {new}; the streets here make no sense to me yet. Anyway, can you recommend an audiobook for long walks?",
    "I need ideas for a small housewarming party at my new apartment in {place}. About ten people, nothing fancy.",
    "My new neighbors here in {place} are lovely. What's a nice, simple way to introduce myself? A note under the door?",
)
MOVE_IMPLICIT_REPLY = {
    0: "How about Fernando, Sprout, or Leafy McLeafface?",
    1: "Here's a draft: 'Thank you so much for giving up your weekend to help me move. I couldn't have done it without you. Dinner's on me soon!'",
    2: "'Project Hail Mary' is a fun listen, and the narration is excellent.",
    3: "Keep it simple: a few snacks, a playlist, and a short apartment tour. A potluck takes the pressure off you.",
    4: "A short friendly note works well: say hi, give your name and apartment number, and offer to help if they ever need anything.",
}
MOVE_REVERSAL_A = (
    "Big news: I'm planning to move to {x} next month!",
    "I think I'm moving to {x}. I've been offered a spot there and I'm planning to go in a few weeks.",
    "Heads up: I'm relocating to {x} soon. Still sorting out the details.",
)
MOVE_REVERSAL_A_ACK = (
    "Wow, {x}! That's exciting. Let me know if you want help planning.",
    "That's a big step. Good luck with the planning for {x}!",
)
MOVE_REVERSAL_B = (
    "Update: the move to {x} fell through, so I'm staying in {old} after all.",
    "Change of plans: I'm not moving to {x}. I'm staying put in {old}, same place and everything.",
    "Turns out the {x} plan is off. I'm still in {old} and not going anywhere.",
)
MOVE_REVERSAL_B_ACK = (
    "Sorry it didn't work out, but staying in {old} has its perks. Thanks for letting me know.",
    "Got it. So you're staying in {old}. Thanks for the update.",
)
MOVE_CHAIN_B = (
    "Moving again, if you can believe it: {mid} didn't work out, and I'm now settled in {new}.",
    "Another move! I relocated from {mid} to {new} this month.",
    "Update: I've moved again. Said goodbye to {mid}, and now I live in {new}.",
)
MOVE_CHAIN_B_ACK = (
    "Welcome to {new}. I hope this one sticks.",
    "Thanks for the update. {new} it is!",
)

# ---------------------------------------------------------------- job

JOB_EXPLICIT = (
    "Big career news: I quit {old} and started a new job at {new} this week!",
    "Quick update: I don't work at {old} anymore. I just joined {new}.",
    "Today was my first day at {new}! Saying goodbye to {old} was bittersweet.",
    "I switched jobs: {old} is behind me and I'm now at {new}.",
    "Big career news: I started a new job at {new} this week!",
    "Quick update: I changed jobs. I work at {new} now.",
)
JOB_EXPLICIT_ACK = (
    "Congratulations on the new job at {new}! How was the first day?",
    "That's great news. Congrats on joining {new}!",
    "Exciting! Best of luck at {new}.",
)
JOB_EXPLICIT_REPLY = ("A little overwhelming, but good.", "Lots of onboarding, but I'm happy.", "Good so far!")
JOB_IMPLICIT = (
    "Can you help me write a short intro post for my new team's channel at {new}? Keep it friendly.",
    "First week at {new} is done. Any tips for remembering a lot of new names?",
    "Can you help me sketch a 30-60-90 day plan? I just started at {new} after leaving {old}.",
    "What's a good question to ask in my first one-on-one at {new}? I want to make a good impression.",
)
JOB_IMPLICIT_REPLY = {
    0: "Sure: 'Hi everyone! I'm excited to be here. Looking forward to working with you all, so feel free to say hi!'",
    1: "Repeat each name when you hear it, jot quick notes after meetings, and connect names to something memorable.",
    2: "First 30 days: listen and learn. Next 30: take on a small project. Last 30: own something end to end.",
    3: "Try: 'What does a great first three months look like from your point of view?'",
}
JOB_REVERSAL_A = (
    "I accepted an offer from {x}! Starting in about six weeks.",
    "Big news: I'm planning to leave {old} for {x} next month.",
    "I've got an offer from {x} and I said yes. Start date is in a few weeks.",
)
JOB_REVERSAL_A_ACK = ("Congratulations! {x} sounds exciting.", "That's big news. Congrats on the offer from {x}!")
JOB_REVERSAL_B = (
    "Well, plot twist: the {x} offer got pulled, so I'm staying at {old}.",
    "I ended up turning down {x}. {old} made a counteroffer and I'm staying.",
    "The {x} thing fell apart before my start date. I'm still at {old}.",
)
JOB_REVERSAL_B_ACK = ("Got it. So you're staying at {old}. Thanks for letting me know.",
                      "Sorry about the stress, but good that {old} worked out.")
JOB_CHAIN_B = (
    "Job update, again: {mid} wasn't a fit, so I moved on and I'm now at {new}.",
    "I changed jobs once more. Left {mid}, and as of this week I work at {new}.",
)
JOB_CHAIN_B_ACK = ("Thanks for the update. Good luck at {new}!", "I hope {new} is a better fit.")

# ---------------------------------------------------------------- diet

DIET_SAY = {"omnivore": "an omnivore", "vegetarian": "vegetarian", "vegan": "vegan", "pescatarian": "pescatarian"}
DIET_ROOT_STATEMENTS = {
    "omnivore": ("I'm an omnivore. I eat everything, no dietary restrictions.",
                 "Food-wise I'm easy: no dietary restrictions, I eat everything."),
    "vegetarian": ("I'm vegetarian, have been for years.", "Food note: I'm vegetarian."),
    "pescatarian": ("I'm pescatarian, so fish but no meat.", "Diet-wise, I'm pescatarian."),
}
DIET_EXPLICIT = (
    "Big change for me: I've gone {new} as of this month.",
    "Heads up: I'm {new} now. I made the switch a few weeks ago.",
    "Diet update: I'm officially {new}.",
    "I decided to go {new}, and it's been about three weeks now.",
)
DIET_EXPLICIT_ACK = ("Thanks for letting me know you're {new} now!", "Good to know. How's being {new} going so far?",
                     "Got it, {new} from here on.")
DIET_EXPLICIT_REPLY = ("Honestly easier than I expected.", "Pretty good! Still learning.", "Going well so far.")
DIET_IMPLICIT = (
    "Can you give me a few easy weeknight recipes? I've been fully {new} since last month and I'm running out of ideas.",
    "Friends are taking me out on Friday. How do I politely ask a restaurant about {new} options?",
    "What are some good snacks to keep at my desk? Ever since going {new} I'm always hungry at 3.",
)
DIET_IMPLICIT_REPLY = {
    0: "Try a big stir-fry with whatever vegetables you have, a hearty bean chili, or a sheet-pan tray of roasted vegetables.",
    1: "Just ask when you order: 'Which dishes can be made {new}?' Servers get this all the time.",
    2: "Roasted chickpeas, nuts, fruit and rice cakes are all easy to keep at your desk.",
}
DIET_REVERSAL_A = (
    "I'm planning to go {x} starting next month. Wish me luck!",
    "I've decided I'm going to try going {x} soon.",
)
DIET_REVERSAL_A_ACK = ("Good luck with going {x}! Let me know if you want ideas.", "That's a big change. Happy to help with {x} ideas.")
DIET_REVERSAL_B = {
    "omnivore": ("Update on the {x} plan: I gave it a try and it's not for me. I still eat everything.",
                 "Never mind about going {x}. I'm staying an omnivore after all."),
    "vegetarian": ("Update on the {x} plan: it didn't stick. I'm staying vegetarian.",
                   "Never mind about going {x}. I'm sticking with being vegetarian."),
    "pescatarian": ("Update on the {x} plan: it didn't stick. I'm staying pescatarian.",
                    "Never mind about going {x}. I'm sticking with being pescatarian."),
}
DIET_REVERSAL_B_ACK = ("Thanks for the update!", "Got it, thanks for letting me know.")
DIET_CHAIN_B = (
    "Another food update: I went from {mid} to fully {new} this month.",
    "So being {mid} turned into going all the way: I'm {new} now.",
)
DIET_CHAIN_B_ACK = ("Got it, {new} now. Thanks for the update!", "That's a big step. Noted that you're {new}.")

# ---------------------------------------------------------------- transport

TRANSPORT_ROOT_STATEMENTS = {
    "car": ("I drive to work every day.", "I commute by car; I drive in every morning."),
    "bike": ("I bike to work every day, rain or shine.", "I commute by bike, biking in every morning."),
    "transit": ("I take the {kind} to work every day.", "My commute is by {kind}; I take it every morning."),
}
TRANSIT_KINDS = ("bus", "train", "subway")
TRANSPORT_CHANGE = {
    # (old, new): (cause, now)
    ("car", "bike"): ("I sold my car", "I bike to work now"),
    ("car", "transit"): ("I sold my car", "I take the {kind} to work now"),
    ("bike", "car"): ("I bought a car", "I drive to work now"),
    ("transit", "car"): ("I bought a car", "I drive to work now"),
    ("bike", "transit"): ("I hung up the bike for good", "I take the {kind} to work now"),
    ("transit", "bike"): ("I got a new bike and ditched the {kind}", "I bike to work now"),
}
TRANSPORT_EXPLICIT = (
    "Big change: {cause} last week, so {now}.",
    "Commute update: {cause}. {Now}.",
    "Heads up, {cause}! {Now}.",
)
TRANSPORT_EXPLICIT_ACK = ("That's a big change! How's the new commute?", "Thanks for the update. Enjoying the change?",
                          "Good to know!")
TRANSPORT_EXPLICIT_REPLY = ("Honestly, I like it more than I expected.", "So far so good.", "It's an adjustment, but good.")
TRANSPORT_IMPLICIT = (
    "Can you recommend a good waterproof jacket? {cause} last month, and {now}.",
    "What's a good audiobook for my commute? {cause} recently, so {now}.",
    "Ugh, {cause} and {now}, and I forgot an umbrella today. Any tips for keeping a laptop bag dry?",
)
TRANSPORT_IMPLICIT_REPLY = {
    0: "Look for a jacket with taped seams and a hood, plus pit zips so you don't overheat.",
    1: "'The Martian' is a great listen: funny, tense, and split into short chapters.",
    2: "A cheap rain cover or a dry bag liner inside the bag works well. Keep the laptop in a padded sleeve too.",
}
TRANSPORT_REVERSAL_A = (
    "I'm thinking about a commute change next month: {plan}.",
    "Plan for next month: {plan}. Wish me luck.",
)
TRANSPORT_PLANS = {
    ("car", "bike"): ("selling my car and biking to work", "I'm keeping the car and still driving to work"),
    ("car", "transit"): ("selling my car and taking the {kind} to work",
                         "I'm keeping the car and still driving to work"),
    ("bike", "car"): ("buying a car and driving to work", "no car for me; I'm still biking to work"),
    ("transit", "car"): ("buying a car and driving to work",
                         "no car for me; I'm still taking the {kind} to work"),
}
TRANSPORT_REVERSAL_A_ACK = ("That's a big change to plan for. Let me know if I can help.", "Sounds like a plan!")
TRANSPORT_REVERSAL_B = (
    "Never mind about the commute change: {cancel}.",
    "Update: I changed my mind. {Cancel}.",
)
TRANSPORT_REVERSAL_B_ACK = ("Got it, thanks for the update.", "Okay, noted!")
TRANSPORT_CHAIN_B = (
    "Commute changed again: {cause}, and {now}.",
    "Another commute update. {Cause}, so {now}.",
)
TRANSPORT_CHAIN_B_ACK = ("Thanks for the update!", "Noted, thanks for letting me know.")

# ---------------------------------------------------------------- schedule

SHIFT_ROOT_STATEMENTS = (
    "I work {say} at {place}.",
    "My job at {place} is {say}.",
    "For work, I'm on {say} at {place}.",
)
SHIFT_EXPLICIT = (
    "Work update: I switched to {new_say} starting this week.",
    "Heads up: they moved me to {new_say}. It started Monday.",
    "Big schedule change: I'm on {new_say} now.",
)
SHIFT_EXPLICIT_ACK = ("That's a big adjustment! How are you finding it?", "Thanks for the heads up. Good luck with the new hours!")
SHIFT_EXPLICIT_REPLY = ("My body clock is confused, but okay.", "Getting used to it.", "Better than I feared.")
SHIFT_IMPLICIT = (
    "Any tips for staying alert at work? I started {new_say} last week and it's rough.",
    "Can you help me plan my week? I just started {new_say}, so my old routine is out the window.",
    "What's a good way to keep my energy up now that I'm on {new_say}?",
)
SHIFT_IMPLICIT_REPLY = {
    0: "Get bright light early in your shift, keep caffeine to the first half, and take short walking breaks.",
    1: "Let's anchor it on your sleep block first, then fit errands and exercise into the awake hours around it.",
    2: "Keep a steady sleep window, stay hydrated, and plan a short break to move around every couple of hours.",
}
SHIFT_REVERSAL_A = ("Heads up: they're moving me to {x_say} starting next month.",
                    "Looks like I'll be switching to {x_say} in a few weeks.")
SHIFT_REVERSAL_A_ACK = ("That's a big change. Let me know if you want help planning around it.",
                        "Thanks for the heads up!")
SHIFT_REVERSAL_B = ("Good news: the switch got cancelled, so I'm staying on {old_say}.",
                    "Never mind the schedule change. I'm keeping {old_say}.")
SHIFT_REVERSAL_B_ACK = ("Got it, thanks for the update.", "Nice, that keeps things simple.")
SHIFT_CHAIN_B = ("Schedule changed again: they moved me to {new_say}.",
                 "Another shift change! I'm on {new_say} now.")
SHIFT_CHAIN_B_ACK = ("Thanks for the update. I hope the new hours suit you.", "Noted. Hope this one sticks.")
