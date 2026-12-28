"""Utterance templates for the RippleBench generator.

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
