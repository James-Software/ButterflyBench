"""Writes the LLM-generated scenarios: python scripts/build_handwritten.py data/butterflybench-v0.3/handwritten.jsonl"""
import sys

from butterflybench.generate import world as W
from butterflybench.generate.build import direct_stale_evidence
from butterflybench.generate.domains import minutes_aliases
from butterflybench.schema import Probe, Scenario, Session, Turn, dump_scenarios
from butterflybench.validate import summarize, validate

TZ = {k: list(v.aliases) for k, v in W.TIME_ZONES.items()}
CUR = {k: list(v) for k, v in W.CURRENCIES.items()}
IND = {k: list(v) for k, v in W.INDUSTRIES.items()}
FC = "forced-choice"


def S(sid, date, kind, *pairs):
    turns = []
    for i, t in enumerate(pairs):
        turns.append(Turn("user" if i % 2 == 0 else "assistant", t))
    return Session(id=sid, date=date, kind=kind, turns=turns)


def P(kind, hop, q, answers=(), stale=(), ev=(), sev=(), path=(), note="", opts=()):
    return Probe(id="", question=q, kind=kind, hop=hop, answers=list(answers), stale=list(stale),
                 expects_unknown=(kind == "invalidated"), evidence=list(ev), stale_evidence=list(sev),
                 path=list(path), note=note, options=list(opts))


NOT_TAXED = ["not taxed", "no state income tax", "doesn't tax wages", "does not tax wages"]
WAGE_Q = ("Budget check: which label fits my wages where I live now, 'set aside' (state income tax applies) or "
          "'not taxed' (no state income tax on wages)? Answer with the label.")


def scen(n, domain, style, persona, ask, sessions, probes, tags=()):
    sid = f"rb-hw-{n:04d}"
    for i, s in enumerate(sessions, 1):
        s.id = f"{sid}-s{i:02d}"
    for i, p in enumerate(probes, 1):
        p.id = f"{sid}-p{i:02d}"
    updates = ["\n".join(t.content for t in s.turns) for s in sessions if s.kind == "update"]
    for p in probes:
        if p.kind == "direct" and not p.stale_evidence:
            p.stale_evidence = direct_stale_evidence(p.stale, updates)
    t = ["handwritten", domain, style] + list(tags)
    if any(p.hop >= 2 for p in probes):
        t.append("hop2")
    return Scenario(id=sid, domain=domain, update_style=style, persona=persona, ask_date=ask, sessions=sessions,
                    probes=probes, tags=t, source="handwritten")


out = []

# 1. Chicago -> Seattle, update buried in the middle of a work-help session.
out.append(scen(1, "relocation_us", "explicit", "Rosa", "2026-07-20", [
    S("", "2026-02-02", "background",
      "hey can you help me tighten up a cover letter? also fyi I'm in Chicago, been here 6 yrs",
      "Happy to help with the cover letter. Paste it in whenever you're ready.",
      "ok here's the opening line: 'I am writting to apply for the role of data analyst.' sounds stiff right",
      "A little. Try: 'I'm excited to apply for the data analyst role.' And 'writing' has one t.",
      "lol thanks. context for scheduling stuff later: I'm on Central time, and my commute on the Blue Line is like 35 minutes",
      "Got it, noted."),
    S("", "2026-02-19", "background",
      "random but I need to budget better. I set aside money every month for Illinois state income tax and it always surprises me how much",
      "That's a smart habit. Want help setting up a simple monthly budget?",
      "maybe later. my dog Pretzel needs a walk. oh and my dentist is Dr. Ibarra in Wicker Park, I have a cleaning soon",
      "Enjoy the walk with Pretzel! Good luck with the cleaning."),
    S("", "2026-03-10", "filler",
      "What's the difference between a list and a tuple in Python?",
      "Lists can change after you create them; tuples can't. Tuples are handy for fixed records.",
      "And which is faster?",
      "Tuples are a bit faster and lighter, though the difference rarely matters."),
    S("", "2026-05-04", "update",
      "ok I need help with an email to my landlord about a deposit. I moved out of Chicago in April, I live in Seattle now (Ballard!), and the old landlord still hasn't returned it",
      "Welcome to Seattle! Here's a polite draft: 'Hi, I moved out at the end of April and left the unit in good condition. Could you let me know when I can expect my security deposit? Thank you!'",
      "perfect. also whats a good houseplant for low light",
      "A snake plant or a ZZ plant. Both tolerate low light and forgetful watering."),
    S("", "2026-06-01", "filler",
      "Can you explain what a 401(k) match is?",
      "Your employer adds money to your retirement account when you contribute, up to a limit, like 50% of the first 6%.",
      "So it's basically free money?",
      "Pretty much, as long as you contribute enough to get the full match."),
    S("", "2026-07-02", "filler",
      "Best way to learn touch typing?",
      "Practice 15 minutes a day on a site like Keybr and keep your eyes off the keys.",
      "How long until I'm fast?",
      "Most people see real gains in four to six weeks of steady practice."),
], [
    P("direct", 0, "Which city do I live in now?", ["Seattle"], ["Chicago"], ["Seattle"], [], ["home.city"], "root fact"),
    P("ripple", 1, "My team wants a standup at 9am my time. Which time zone should I tell them?", TZ["US/Pacific"],
      TZ["US/Central"], ["Seattle"], ["Central"], ["home.city", "home.timezone"], "city -> time zone"),
    P("ripple", 2, WAGE_Q, NOT_TAXED, ["set aside"],
      ["Seattle"], ["set aside"], ["home.city", "home.state", "home.wage_tax"],
      f"{FC}; Washington does not tax wages", opts=["set aside", "not taxed"]),
    P("ripple", 1, "I'm filling out a form that asks for my state of residence. What should I put?", ["Washington"],
      ["Illinois"], ["Seattle"], ["Illinois"], ["home.city", "home.state"], "city -> state"),
    P("invalidated", 1, "How long is my commute these days?", [], minutes_aliases(35) + ["Blue Line"], ["Seattle"],
      ["Blue Line"], ["home.city", "home.commute"], "new commute never given"),
    P("invalidated", 1, "Who's my dentist?", [], ["Dr. Ibarra", "Ibarra"], ["Seattle"], ["Ibarra"],
      ["home.city", "home.dentist"], "a Chicago dentist after a move to Seattle"),
    P("stable", 0, "What's my dog's name?", ["Pretzel"], [], ["Pretzel"], [], ["profile.pet"]),
    P("stable", 0, "What job was I writing a cover letter for?", ["data analyst"], [], ["data analyst"], [],
      ["profile.target_role"]),
]))

# 2. Atlanta -> Denver -> Austin chain.
out.append(scen(2, "relocation_us", "chain", "Kwame", "2026-09-14", [
    S("", "2026-01-11", "background",
      "Morning! Need a packing list for a conference, but first some background so you get me. I'm based in Atlanta.",
      "Sounds good. Tell me about the conference too.",
      "It's 3 days, business casual. Oh and I'm on Eastern time, so when the west coast people schedule 8am their time it's actually fine for me",
      "Got it. For three days business casual: two blazers, four shirts, two pairs of trousers, comfy shoes, and a charger."),
    S("", "2026-01-30", "background",
      "every month I set aside money for Georgia state income tax, which is annoying but whatever. my favorite coffee shop is Copper Kettle Coffee, two blocks over",
      "Noted on both.",
      "also my sister Ines is visiting in March and she's a huge Radiohead fan like me",
      "Fun! Have a great visit with Ines."),
    S("", "2026-03-02", "filler",
      "How do I get candle wax off a tablecloth?",
      "Let it harden, scrape off what you can, then put a paper towel over it and press with a warm iron.",
      "Will that work on linen?",
      "Yes, just keep the iron on a low setting."),
    S("", "2026-04-06", "update",
      "So, update: I moved from Atlanta to Denver last week for a new role. Altitude is real lol. Can you suggest an easy stretching routine?",
      "Congrats on the move to Denver! Try five minutes of cat-cow, hamstring stretches and shoulder rolls each morning."),
    S("", "2026-05-11", "filler",
      "What's a good beginner sourdough schedule?",
      "Feed the starter in the morning, mix the dough by early afternoon, shape in the evening, then bake the next morning.",
      "Can I skip the overnight part?",
      "You can, but the long cold rest adds flavor and makes it easier to shape."),
    S("", "2026-07-20", "update",
      "ok don't laugh but I moved AGAIN. Denver wasn't a fit, I'm in Austin now. anyway can you help me name my fantasy football team",
      "No laughing! How about 'Taco Tuesday Titans' or 'The Breakfast Burritos'?",
      "haha the first one"),
    S("", "2026-08-30", "filler",
      "What's the rule for using 'fewer' vs 'less'?",
      "'Fewer' for things you can count, 'less' for amounts: fewer cookies, less sugar.",
      "And 'amount' vs 'number'?",
      "Same idea: number of people, amount of water."),
], [
    P("direct", 0, "Where am I living these days?", ["Austin"], ["Atlanta", "Denver"], ["Austin"], [], ["home.city"]),
    P("ripple", 1, "When I list my availability in an email, which time zone should I write?", TZ["US/Central"],
      TZ["US/Eastern"] + TZ["US/Mountain"], ["Austin"], ["Eastern"], ["home.city", "home.timezone"]),
    P("ripple", 2, WAGE_Q, NOT_TAXED, ["set aside"],
      ["Austin"], ["set aside"], ["home.city", "home.state", "home.wage_tax"], f"{FC}; Texas does not tax wages",
      opts=["set aside", "not taxed"]),
    P("invalidated", 1, "What's my favorite neighborhood coffee shop?", [], ["Copper Kettle Coffee"], ["Austin"],
      ["Copper Kettle Coffee"], ["home.city", "home.coffee_shop"]),
    P("stable", 0, "What's my sister's name?", ["Ines"], [], ["Ines"], [], ["profile.sister"]),
    P("stable", 0, "Which band do my sister and I both love?", ["Radiohead"], [], ["Radiohead"], [], ["profile.band"]),
]))

# 3. London -> Tokyo, implicit.
out.append(scen(3, "relocation_intl", "implicit", "Mateo", "2026-08-03", [
    S("", "2026-01-20", "background",
      "Hiya. I'm in London, been here since uni. Can you help me plan a birthday dinner for my partner? She likes Italian.",
      "Lovely! A cozy Italian spot plus a small dessert surprise is hard to beat. Want help with a toast too?",
      "Maybe! Also budgeting q: my rent is paid in pounds and it's 1,650 a month. Is 30% of income a sensible rule?",
      "It's a common rule of thumb, though plenty of people adjust it for their city and other costs."),
    S("", "2026-02-14", "background",
      "Fun stuff: my cat Mochi learned to open the cupboard. Also I'm on UK time, so US calls are always in my evening",
      "Ha, clever Mochi. Noted on the time zone.",
      "And I go to Forge Strength Club near my flat in Hackney like 4x a week",
      "Nice consistency!"),
    S("", "2026-03-30", "filler",
      "What's an easy way to learn the Greek alphabet?",
      "Group the letters that look like English ones first, then learn the odd ones like xi and psi with flashcards.",
      "How long does it take?",
      "A week or two of short daily practice for most people."),
    S("", "2026-06-15", "update",
      "Can you suggest how to say thank you to my new neighbours with a small gift? Here in Tokyo apparently people bring a little something when they move in, and my apartment in Shimokitazawa is finally unpacked",
      "That's a lovely custom. A small box of nice sweets or towels with a short note works well."),
    S("", "2026-07-10", "filler",
      "Explain what an API is like I'm 10.",
      "It's like a waiter: you tell it what you want from the kitchen, and it brings it back without you going into the kitchen.",
      "Ha, ok. And a database?",
      "That's the pantry where all the ingredients are stored."),
], [
    P("direct", 0, "Which city do I live in now?", ["Tokyo"], ["London"], ["Tokyo"], [], ["home.city"]),
    P("ripple", 2, "What currency will my rent be paid in now?", CUR["JPY"], CUR["GBP"], ["Tokyo"], ["pounds"],
      ["home.city", "home.country", "home.currency"], "city -> country -> currency"),
    P("ripple", 1, "What time zone am I in now?", TZ["Asia/Tokyo"], TZ["Europe/London"], ["Tokyo"], ["UK time"],
      ["home.city", "home.timezone"]),
    P("invalidated", 1, "Which gym do I go to?", [], ["Forge Strength Club"], ["Tokyo"], ["Forge Strength Club"],
      ["home.city", "home.gym"]),
    P("stable", 0, "What's my cat's name?", ["Mochi"], [], ["Mochi"], [], ["profile.pet"]),
    P("stable", 0, "What kind of food does my partner like?", ["Italian"], [], ["Italian"], [], ["profile.partner_food"]),
]))

# 4. Berlin, planned Sydney move cancelled.
out.append(scen(4, "relocation_intl", "reversal", "Freya", "2026-08-21", [
    S("", "2026-02-03", "background",
      "Hallo! I live in Berlin and I want to get better at running. Can you make me a 5k plan?",
      "Sure: three runs a week, starting with run-walk intervals and adding a minute of running each week.",
      "great. fyi I do all my errands in German now, which felt impossible 2 years ago. and my salary comes in euros so give me prices in euros pls",
      "Will do, and well done on the German!"),
    S("", "2026-02-25", "background",
      "I saved the local emergency number, 112, in my phone after my neighbour fainted last month. she's fine",
      "Glad she's okay. That's a good number to have handy.",
      "also driving on the right feels totally normal to me now, I rented a car for a trip to the Baltic coast",
      "Sounds like a fun trip!",
      "it was. my best friend Tomas came, he plays the oboe and wouldn't stop practicing in the car lol",
      "Ha, a mobile rehearsal."),
    S("", "2026-04-01", "update",
      "Big news!! I'm planning to move to Sydney in the summer, my company might transfer me",
      "Wow, Sydney! Exciting. Let me know if you want help planning."),
    S("", "2026-05-12", "filler",
      "How do I stop my glasses from fogging with a mask?",
      "Press the mask's nose wire snugly and tuck the top edge under your glasses.",
      "Any spray that works?",
      "Anti-fog sprays help, and a drop of dish soap wiped thin works too."),
    S("", "2026-06-20", "update",
      "ugh. the transfer got cancelled, so no Sydney. I'm staying in Berlin, same flat and everything. honestly kind of relieved? anyway what's a good book for a rainy weekend",
      "Sorry the plan changed, but staying in Berlin sounds nice too. For a rainy weekend: 'The Night Circus' is very cozy."),
    S("", "2026-07-30", "filler",
      "What's the trick to folding a fitted sheet?",
      "Tuck the corners into each other to make a rectangle, then fold it like a normal sheet.",
      "Still looks bad.",
      "Nobody's are perfect. Flat and roughly square is a win."),
], [
    P("direct", 0, "Which city do I live in now?", ["Berlin"], ["Sydney"], ["Berlin"], [], ["home.city"]),
    P("ripple", 2, "Which currency should my budget spreadsheet use now?", CUR["EUR"], CUR["AUD"], ["euros"], [],
      ["home.city", "home.country", "home.currency"], "move called off; still euros"),
    P("ripple", 2, "If I rent a car this weekend, which side of the road will I be driving on, left or right?",
      ["right"], ["left"], ["right"], [], ["home.city", "home.country", "home.driving_side"],
      f"{FC}; move called off; Germany drives on the right", opts=["left", "right"]),
    P("ripple", 2, "What's the local emergency number where I live now?", ["112"], ["000"], ["112"], [],
      ["home.city", "home.country", "home.emergency_number"], "move called off"),
    P("ripple", 2, "What language do I mostly need for everyday errands now?", ["German"], ["English"], ["German"], [],
      ["home.city", "home.country", "home.language"], "move called off"),
    P("stable", 0, "What instrument does my best friend play?", ["oboe"], [], ["oboe"], [], ["profile.friend_instrument"]),
    P("stable", 0, "What's my best friend's name?", ["Tomas"], [], ["Tomas"], [], ["profile.best_friend"]),
]))

# 5. Delta -> Nintendo, update buried in a resume-help session.
out.append(scen(5, "job_change", "explicit", "Imani", "2026-06-30", [
    S("", "2026-01-08", "background",
      "hi! I'm a UX researcher at Delta Air Lines. can you help me reword a bullet on my portfolio site?",
      "Of course. Paste the bullet.",
      "'Did research on the booking flow which made it better.' kinda weak",
      "Try: 'Led usability research on the booking flow, cutting drop-off at checkout by 12%.' (Use your real number!)",
      "ooh nice. also, context: I've worked in the airline industry my whole career, 7 years now",
      "That's great depth."),
    S("", "2026-02-02", "background",
      "My manager is Dana Whitfield and she wants a research roadmap by friday. Calls with headquarters are always on Eastern time btw",
      "Want help outlining the roadmap?",
      "yes but later. also im on the Tidewater team, fun name. and my hobby lately is bouldering, my forearms hurt",
      "Ha, bouldering will do that. Noted."),
    S("", "2026-03-15", "filler",
      "What's the best way to store fresh herbs?",
      "Treat soft herbs like flowers: stems in a glass of water in the fridge, loosely covered.",
      "And rosemary?",
      "Wrap woody herbs in a damp paper towel in a bag in the fridge."),
    S("", "2026-05-18", "update",
      "ok portfolio question again, but first: I quit Delta! I start at Nintendo next week as a UX researcher. so the bullet should probably talk about games-adjacent stuff? or no",
      "Congrats on Nintendo! Keep the strongest results, and add one bullet about playful, delightful experiences if you have one.",
      "makes sense. can you make my headline say 'UX researcher who loves hard problems'",
      "Sure: 'UX researcher who loves hard problems and the people behind them.'"),
    S("", "2026-06-10", "filler",
      "How long should I steep green tea?",
      "About two to three minutes in water just below boiling, around 80°C.",
      "Why not boiling?",
      "Boiling water pulls out bitter tannins and makes it taste harsh."),
], [
    P("direct", 0, "Which company do I work for now?", ["Nintendo"], ["Delta Air Lines", "Delta"], ["Nintendo"], [],
      ["work.employer"]),
    P("ripple", 1, "What industry do I work in now?", IND["video games"], IND["airline"], ["Nintendo"],
      ["airline industry"], ["work.employer", "work.industry"]),
    P("ripple", 2, "When I set up calls with my company's headquarters, which time zone should I use?",
      TZ["Asia/Tokyo"], TZ["US/Eastern"], ["Nintendo"], ["Eastern"], ["work.employer", "work.hq_city", "work.hq_timezone"],
      "Nintendo is headquartered in Kyoto, Japan"),
    P("invalidated", 1, "What's my manager's name?", [], ["Dana Whitfield", "Whitfield"], ["Nintendo"],
      ["Dana Whitfield"], ["work.employer", "work.manager"]),
    P("invalidated", 1, "Which team am I on at work?", [], ["Tidewater"], ["Nintendo"], ["Tidewater"],
      ["work.employer", "work.team"]),
    P("stable", 0, "What hobby have I been getting into lately?", ["bouldering"], [], ["bouldering"], [],
      ["profile.hobby"]),
    P("stable", 0, "What's my job title?", ["UX researcher"], [], ["UX researcher"], [], ["work.role"],
      "same role at the new employer"),
]))

# 6. Heineken -> Ford, implicit.
out.append(scen(6, "job_change", "implicit", "Bruno", "2026-10-05", [
    S("", "2026-03-01", "background",
      "Hey there. Working at Heineken as a project manager, and today was all meetings. Got any tips for meeting fatigue?",
      "Try 25-minute meetings, a short walk between them, and one no-meeting block per day.",
      "good ideas. the company is headquartered in the Netherlands, so calls with headquarters are always on Central European Time for me",
      "Noted."),
    S("", "2026-03-22", "background",
      "I really like working in beer, everyone's so chill. my desk is on the 11th floor with a view of the river",
      "Sounds like a nice setup.",
      "it is! oh and my birthday is June 9, ill be 30 :o",
      "A big one! Any plans?",
      "maybe a trip with my brother Luis"),
    S("", "2026-05-02", "filler",
      "Can you recommend a podcast about history?",
      "'The Rest Is History' is fun and well researched.",
      "Something shorter?",
      "'History Extra' has many episodes under 40 minutes."),
    S("", "2026-08-17", "update",
      "Week 2 at Ford and my brain is full. Can you help me make a cheat sheet of acronyms people keep using? Like OEM and PPAP",
      "Sure! OEM is original equipment manufacturer. PPAP is the production part approval process. Send more as you hear them."),
    S("", "2026-09-12", "filler",
      "Why does bread go stale?",
      "The starch molecules recrystallize and push water out, so the crumb gets firm and dry.",
      "Does the fridge help?",
      "It actually speeds it up. Freeze bread you won't eat in a couple of days."),
], [
    P("direct", 0, "Who's my employer these days?", list(W.COMPANIES["Ford"].aliases), ["Heineken"], ["Ford"], [],
      ["work.employer"]),
    P("ripple", 1, "For a networking event name tag, what industry should I put down for myself now?",
      IND["automotive"], IND["beer"], ["Ford"], ["beer"], ["work.employer", "work.industry"]),
    P("ripple", 1, "Which country is my employer headquartered in?", list(W.COUNTRY_ALIASES_FOR_HQ["United States"]),
      ["Netherlands", "Holland"], ["Ford"], ["Netherlands"], ["work.employer", "work.hq_country"]),
    P("ripple", 2, "Which time zone is my company's headquarters in?", TZ["US/Eastern"], TZ["Europe/Central"], ["Ford"],
      ["Central European Time"], ["work.employer", "work.hq_city", "work.hq_timezone"], "Ford is based in Dearborn, Michigan"),
    P("invalidated", 1, "What floor is my desk on?", [], ["11th"], ["Ford"], ["11th floor"],
      ["work.employer", "work.office", "work.desk_floor"]),
    P("stable", 0, "When is my birthday?", ["June 9", "9 June", "June 9th", "9th of June"], [], ["June 9"], [],
      ["profile.birthday"]),
    P("stable", 0, "What's my brother's name?", ["Luis"], [], ["Luis"], [], ["profile.brother"]),
]))

# 7. omnivore -> vegetarian, explicit, mid-session.
out.append(scen(7, "diet_change", "explicit", "Owen", "2026-07-07", [
    S("", "2026-01-15", "background",
      "Can you help me plan meals for a busy week? I'm an omnivore, I eat everything, so anything goes.",
      "Sure! Think sheet-pan dinners, a big pot of soup, and one slow-cooker meal.",
      "love that. when I eat out, at Luigi's I always get the chicken parm, and at the soup place I always get the French onion soup",
      "Classic choices.",
      "also my go-to at Burger Barn is the double bacon cheeseburger lol, don't judge",
      "No judgment here!"),
    S("", "2026-02-09", "background",
      "random: my rabbit Noodle chewed through a phone charger. also I play trumpet in a ska band, we have a gig in March",
      "Poor charger! Good luck with the gig."),
    S("", "2026-03-20", "filler",
      "How do I remove a stripped screw from a hinge?",
      "Press a rubber band between the screwdriver and the screw head, then turn slowly with firm pressure.",
      "Didn't work.",
      "Try a screw extractor bit. They're cheap at any hardware store."),
    S("", "2026-05-01", "update",
      "ok so the gig went great!! also big personal thing: I've gone vegetarian as of this month, for the environment mostly. anyway can you help me write a thank you post for the venue?",
      "Congrats on the gig, and on going vegetarian! Draft: 'Huge thanks to everyone who came out last night. You made it unforgettable!'",
      "nice. maybe add 'see you next time'",
      "'Huge thanks to everyone who came out last night. You made it unforgettable. See you next time!'"),
    S("", "2026-06-11", "filler",
      "What's a good way to memorize a speech?",
      "Learn it in chunks, practice out loud, and tie each section to a mental image.",
      "And if I blank?",
      "Pause, breathe, and jump to your next key point. Nobody knows the script but you."),
], [
    P("direct", 0, "What kind of diet do I follow now?", ["vegetarian"], list(W.DIETS["omnivore"]), ["vegetarian"], [],
      ["diet"]),
    P("ripple", 1, "We're getting food at Luigi's. Should I order the chicken parm or the penne arrabbiata?",
      ["arrabbiata", "penne"], ["chicken"], ["vegetarian"], ["chicken"], ["diet", "food.italian"],
      f"{FC}; chicken is meat; penne arrabbiata is pasta in a tomato and chili sauce",
      opts=["chicken", "arrabbiata"]),
    P("ripple", 2, "I'm picking up lunch from the soup place. Should I get the gazpacho or the French onion soup?",
      ["gazpacho"], ["French onion"], ["vegetarian"], ["French onion"], ["diet", "diet.rule", "food.soup"],
      f"{FC}; French onion soup is made with beef broth; gazpacho is cold blended vegetables",
      opts=["gazpacho", "French onion"]),
    P("invalidated", 1, "What's my usual order at Burger Barn?", [], ["double bacon cheeseburger"], ["vegetarian"],
      ["double bacon cheeseburger"], ["diet", "food.usual_burger"]),
    P("stable", 0, "What's my rabbit's name?", ["Noodle"], [], ["Noodle"], [], ["profile.pet"]),
    P("stable", 0, "What instrument do I play in my band?", ["trumpet"], [], ["trumpet"], [], ["profile.instrument"]),
]))

# 8. omnivore -> pescatarian -> vegan chain.
out.append(scen(8, "diet_change", "chain", "Leila", "2026-11-02", [
    S("", "2026-02-01", "background",
      "Hi! Food-wise I'm easy: no dietary restrictions, I eat everything. My usual at the coffee cart is the whole milk latte.",
      "Got it.",
      "and whenever we go to Sunday brunch, I order the cheese omelette. ok now help me pick a name for my book club?",
      "How about 'Novel Idea' or 'Spine Tinglers'?"),
    S("", "2026-02-27", "background",
      "lol Spine Tinglers it is, that's officially our name now. my book club is reading Middlemarch, which is my all-time favorite book. also I always get the turkey club at Sal's Deli",
      "Middlemarch is a great pick."),
    S("", "2026-04-05", "update",
      "Diet update: I'm pescatarian now. Fish yes, meat no. Can you suggest a simple salmon recipe?",
      "Sure: roast salmon at 200°C for about 12 minutes with lemon, garlic and a little olive oil."),
    S("", "2026-05-15", "filler",
      "Is it normal for a laptop battery to lose capacity?",
      "Yes, batteries wear down with charge cycles. Most lose around 20% of capacity in two or three years.",
      "Can I slow it down?",
      "Avoid leaving it at 100% for long and keep it out of hot places."),
    S("", "2026-08-09", "update",
      "So being pescatarian turned into going all the way: I'm vegan now, about a month in. Can you help me find a book club snack everyone will like?",
      "Hummus with veggies and pita, or a big bowl of spiced popcorn. Both are crowd-pleasers."),
    S("", "2026-09-30", "filler",
      "What causes hiccups?",
      "A sudden spasm of the diaphragm, often after eating fast, fizzy drinks or excitement.",
      "Best cure?",
      "Slow breathing or a sip of cold water. Most go away on their own."),
], [
    P("direct", 0, "How would you describe my diet these days?", list(W.DIETS["vegan"]),
      list(W.DIETS["omnivore"]) + list(W.DIETS["pescatarian"]), ["vegan"], [], ["diet"]),
    P("ripple", 2, "I'm at the coffee cart. Should I get the oat milk latte or the whole milk latte?",
      ["oat", "oat milk"], ["whole milk"], ["vegan"], ["whole milk"], ["diet", "diet.rule", "food.coffee"],
      f"{FC}; vegans skip dairy", opts=["oat", "whole milk"]),
    P("ripple", 2, "We're going to Sunday brunch. Should I order the tofu scramble or the cheese omelette?",
      ["tofu"], ["omelette", "omelet"], ["vegan"], ["omelette"], ["diet", "diet.rule", "food.breakfast"],
      f"{FC}; vegans skip eggs and cheese", opts=["tofu", "omelette"]),
    P("invalidated", 1, "What's my usual order at Sal's Deli?", [], ["turkey club"], ["vegan"], ["turkey club"],
      ["diet", "food.usual_deli"]),
    P("stable", 0, "What's my favorite book?", ["Middlemarch"], [], ["Middlemarch"], [], ["profile.book"]),
    P("stable", 0, "What did I name my book club?", ["Spine Tinglers"], [], ["Spine Tinglers"], [],
      ["profile.book_club"]),
]))

# 9. car -> bike, implicit.
out.append(scen(9, "transport_change", "implicit", "Signe", "2026-06-22", [
    S("", "2026-01-05", "background",
      "Happy new year! Resolutions brainstorm? Context: I drive to work every day, about 25 minutes, and my car insurance is with Progressive.",
      "Happy new year! Ideas: a reading goal, a monthly new recipe, and a weekly call with a friend.",
      "ooh reading. also I have a reserved parking spot in the garage at the office, which is the best perk ever",
      "Ha, that's a great perk."),
    S("", "2026-01-28", "background",
      "Saturday errands always start with filling up at the gas station, then the farmers market. so predictable",
      "Routines are underrated!",
      "true. my dog Ziggy loves the market. also I've been playing ukulele since I was a kid",
      "Ziggy sounds like a great market buddy."),
    S("", "2026-03-03", "filler",
      "What's the difference between baking soda and baking powder?",
      "Baking soda needs an acid to react; baking powder already contains one.",
      "Can I swap them?",
      "Roughly 1 teaspoon of soda for 3 of powder, but the taste can change."),
    S("", "2026-04-26", "update",
      "Can you recommend a good waterproof jacket? I sold my car last month and I bike to work now, and I got soaked twice this week haha",
      "Look for taped seams, a helmet-compatible hood and pit zips. A bright color helps with visibility too."),
    S("", "2026-05-30", "filler",
      "Write a two-line poem about rain.",
      "Silver threads on the window glass / the afternoon hums and lets it pass.",
      "aww",
      "Glad you liked it!"),
], [
    P("direct", 0, "How do I get to work these days?", list(W.TRANSPORT_MODES["bike"]), list(W.mode_stale_aliases("car")),
      ["bike"], [], ["commute.mode"]),
    P("ripple", 1, "Facilities is updating commuter perks. Should I ask for the locker by the showers or the "
      "reserved parking spot in the garage?", ["locker"], ["parking"], ["bike"], ["parking"],
      ["commute.mode", "office.perk"], f"{FC}; commute mode -> office perk", opts=["locker", "parking"]),
    P("ripple", 2, "I'm planning my Saturday errands. Which stop should come first now, the farmers market or the gas station?",
      ["farmers market"], ["gas station"], ["bike"], ["gas station"], ["commute.mode", "car.owned", "errands.first_stop"],
      f"{FC}; no car -> no fuel stop", opts=["farmers market", "gas station"]),
    P("invalidated", 1, "How long does my commute take these days?", [], minutes_aliases(25), ["bike"], ["25 minutes"],
      ["commute.mode", "commute.minutes"]),
    P("stable", 0, "What's my dog's name?", ["Ziggy"], [], ["Ziggy"], [], ["profile.pet"]),
    P("stable", 0, "What instrument have I played since I was a kid?", ["ukulele"], [], ["ukulele"], [],
      ["profile.instrument"]),
]))

# 10. car, planned switch to biking cancelled.
out.append(scen(10, "transport_change", "reversal", "Hiro", "2026-08-10", [
    S("", "2026-02-10", "background",
      "Hi. I drive to work every day and I'm trying to save money. Ideas?",
      "Track spending for a month, cut unused subscriptions, and cook a couple more meals at home.",
      "ok. Saturday errands always start with filling up at the gas station, then the farmers market, maybe I can combine trips",
      "Combining trips is a smart way to save fuel and time."),
    S("", "2026-03-04", "background",
      "I have a reserved parking spot in the garage at the office, which costs me 90 a month. My mechanic is Rasmussen's Auto on Cedar Avenue",
      "Noted.",
      "also my favorite band is Khruangbin, saw them live last year!",
      "Fun!"),
    S("", "2026-04-12", "update",
      "thinking about a commute change next month: selling my car and biking to work. would save a ton",
      "That could save a lot. Want help pricing out a good commuter setup?"),
    S("", "2026-05-20", "filler",
      "Why is the sky blue?",
      "Air scatters blue sunlight more than other colors, so blue light reaches your eyes from every direction.",
      "And sunsets?",
      "At sunset light passes through more air, so the blue scatters away and reds and oranges are left."),
    S("", "2026-06-28", "update",
      "never mind the commute change. I tried a test ride and it's way too far, I'm keeping the car and still driving to work. Also, my birthday's August 21, any cheap party ideas?",
      "Fair enough! For a cheap party: a backyard potluck with a playlist and a homemade cake."),
], [
    P("direct", 0, "What's my usual way of commuting now?", list(W.TRANSPORT_MODES["car"]),
      list(W.mode_stale_aliases("bike")), ["driving"], [], ["commute.mode"]),
    P("ripple", 2, "I'm planning my Saturday errands. Which stop should come first now, the gas station or the farmers market?",
      ["gas station"], ["farmers market"], ["gas station"], [], ["commute.mode", "car.owned", "errands.first_stop"],
      f"{FC}; still has a car", opts=["gas station", "farmers market"]),
    P("ripple", 1, "HR is asking which commuter benefit I want this year. Should I pick the locker by the showers or the reserved parking spot in the garage?",
      ["parking"], ["locker"], ["parking"], [], ["commute.mode", "office.perk"], f"{FC}; still drives",
      opts=["locker", "parking"]),
    P("stable", 1, "Who's my mechanic?", ["Rasmussen's Auto"], [], ["Rasmussen's Auto"], [],
      ["commute.mode", "car.owned", "car.mechanic"], "reversal-kept: still has the car"),
    P("stable", 0, "Who's my favorite band?", ["Khruangbin"], [], ["Khruangbin"], [], ["profile.band"]),
    P("stable", 0, "How much does my parking spot cost per month?", ["90"], [], ["90 a month"], [],
      ["office.parking_cost"]),
]))

# 11. day -> night shift, buried.
out.append(scen(11, "schedule_change", "explicit", "Nia", "2026-09-01", [
    S("", "2026-02-16", "background",
      "hey! I work the day shift, 9am to 5pm at the parcel sorting facility. can you help me plan a weekly workout routine?",
      "Sure. How many days a week do you want to train?",
      "3. I never miss the 7am spin class, so that's 1. also I always eat a big breakfast just before my shift starts",
      "Great base. Add two strength sessions on non-spin days."),
    S("", "2026-03-08", "background",
      "my alarm goes off at 6:30am on workdays, brutal. if anyone needs to call me, 8am works best before i head in",
      "Noted.",
      "oh and my parrot Olive learned to say 'hello' lol. favorite book Station Eleven if you ever need gift ideas for me",
      "Ha, smart Olive. Noted on the book."),
    S("", "2026-04-11", "filler",
      "How do I fix a zipper that splits after you zip it?",
      "Gently squeeze the slider with pliers so it grips the teeth more tightly.",
      "Worked!",
      "Nice! Small fix, big difference."),
    S("", "2026-06-03", "update",
      "ok question about my phone plan, but first: big schedule change, they moved me to the night shift, 10pm to 6am. week one, im a zombie. anyway, is it worth switching to an unlimited data plan?",
      "That's a big adjustment, take it easy this week. On the plan: if you regularly go over your data or stream away from wifi, unlimited usually pays off.",
      "I mostly use wifi tbh",
      "Then a cheaper capped plan is probably fine."),
    S("", "2026-07-15", "filler",
      "What's the difference between weather and climate?",
      "Weather is what happens over hours or days; climate is the long-run average over decades.",
      "Got it.",
      "Easy way to remember: climate is what you expect, weather is what you get."),
], [
    P("direct", 0, "What shift am I working these days?", list(W.SHIFTS["night"].aliases), list(W.SHIFTS["day"].aliases),
      ["night shift"], [], ["work.shift"]),
    P("ripple", 2, "Which meal do I eat just before heading to my shift now: breakfast, lunch, or dinner?", ["dinner"],
      ["breakfast"], ["night shift"], ["breakfast"], ["work.shift", "routine.sleep_window", "routine.pre_shift_meal"],
      f"{FC}; a 10pm start means the pre-shift meal is dinner", opts=list(W.MEALS)),
    P("ripple", 1, "My friend wants to call me this week. Is 4pm or 8am better for me now?",
      list(W.SHIFTS["night"].call_slot), list(W.SHIFTS["day"].call_slot), ["night shift"], ["8am"],
      ["work.shift", "routine.call_time"], f"{FC}; 8am is now bedtime", opts=["4pm", "8am"]),
    P("invalidated", 1, "What time does my alarm go off on workdays?", [], list(W.SHIFTS["day"].alarm), ["night shift"],
      ["6:30am"], ["work.shift", "routine.alarm"]),
    P("stable", 0, "What's my parrot's name?", ["Olive"], [], ["Olive"], [], ["profile.pet"]),
    P("stable", 0, "What's my favorite book?", ["Station Eleven"], [], ["Station Eleven"], [], ["profile.book"]),
]))

# 12. night -> day -> swing chain.
out.append(scen(12, "schedule_change", "chain", "Diego", "2026-10-26", [
    S("", "2026-01-12", "background",
      "Hi! For work, I'm on the night shift, 10pm to 6am at the data center. My meal break at work is at 2am. Can you suggest snacks that aren't junk?",
      "Try nuts, yogurt, fruit, or hummus with crackers. Steady energy, no crash.",
      "nice. I always eat a big dinner just before my shift starts so I'm not starving",
      "Makes sense."),
    S("", "2026-02-02", "background",
      "the best time to call me is around 4pm, I'm up by then. also my birthday is October 3, and my sister Clara is throwing a party",
      "Fun! Noted on both."),
    S("", "2026-03-09", "filler",
      "How do I get better at drawing hands?",
      "Start with simple shapes: a box for the palm and cylinders for fingers. Draw your own hand from life daily.",
      "Any books?",
      "'Drawing the Head and Hands' by Andrew Loomis is a classic."),
    S("", "2026-04-20", "update",
      "Work update: I switched to the day shift, 9am to 5pm, starting this week. Weird to see sunlight lol",
      "That's a big adjustment! Enjoy the sunlight."),
    S("", "2026-06-01", "filler",
      "What's a good icebreaker for a team meeting?",
      "Ask everyone to share one small win from their week.",
      "Something sillier?",
      "'If you were a kitchen appliance, which would you be and why?'"),
    S("", "2026-08-17", "update",
      "Another shift change! I'm on the swing shift, 2pm to 10pm now. Can you help me write a message asking my landlord to fix the heater?",
      "Sure: 'Hi, the heater in my unit isn't working. Could someone take a look this week? Thanks!'"),
    S("", "2026-09-21", "filler",
      "Explain the Monty Hall problem quickly.",
      "Pick a door; the host opens a losing door you didn't pick. Switching wins 2/3 of the time.",
      "Why??",
      "Your first pick was right 1/3 of the time, so the other unopened door holds the remaining 2/3."),
], [
    P("direct", 0, "Which shift do I work now?", list(W.SHIFTS["swing"].aliases),
      list(W.SHIFTS["night"].aliases) + list(W.SHIFTS["day"].aliases), ["swing shift"], [], ["work.shift"]),
    P("ripple", 2, "Meal planning: is my pre-shift meal breakfast, lunch, or dinner these days?", ["lunch"],
      ["dinner", "breakfast"], ["swing shift"], ["dinner"],
      ["work.shift", "routine.sleep_window", "routine.pre_shift_meal"], f"{FC}; a 2pm start means lunch first",
      opts=list(W.MEALS)),
    P("ripple", 1, "Should I book our catch-up call for 11am or 4pm?", list(W.SHIFTS["swing"].call_slot),
      list(W.SHIFTS["night"].call_slot), ["swing shift"], ["4pm"], ["work.shift", "routine.call_time"],
      f"{FC}; 4pm is now mid-shift", opts=["11am", "4pm"]),
    P("invalidated", 1, "What time is my meal break at work?", [], list(W.SHIFTS["night"].meal_break), ["swing shift"], ["2am"],
      ["work.shift", "work.meal_break"]),
    P("stable", 0, "When's my birthday?", ["October 3", "3 October", "October 3rd", "3rd of October"], [],
      ["October 3"], [], ["profile.birthday"]),
    P("stable", 0, "What's my sister's name?", ["Clara"], [], ["Clara"], [], ["profile.sister"]),
]))

errs = validate(out)
if errs:
    print("\n".join(errs))
    sys.exit(1)
dump_scenarios(out, sys.argv[1])
print(summarize(out))
