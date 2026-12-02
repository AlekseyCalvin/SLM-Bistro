"""Built-in calibration and healing text: general, neutral prose the model can score redundancy on and heal against.

Gromov et al. measured angular distances and healed on C4, a general web corpus. The healing recipe therefore
pre-fills `allenai/c4` (config `en`, streamed — it is not gated, ODC-BY); this file's ROWS are the offline
fallback when the Hub is unreachable. ROWS also feeds the Calibration windows, and HOLDOUT is only for the
perplexity slice of comparisons, so a healed model is never scored on the text it was healed on. Both are editable
in the app, and the notes say when to point at a larger corpus.
"""
from __future__ import annotations

import json
from pathlib import Path

ROWS = [
    "The city woke slowly that morning, its streets still damp from the night rain. Delivery vans idled at the corners while bakers stacked fresh loaves in their windows.",
    "A compass points north because the Earth behaves like a giant magnet. The needle aligns with the field lines that run between the magnetic poles.",
    "She planted tomatoes in the south corner of the garden where the afternoon sun lingers longest. By July the vines had climbed the trellis and bent it slightly.",
    "Water boils at a lower temperature at high altitude because the air pressure is reduced. Climbers know that cooking rice takes longer on a mountain.",
    "The library kept its oldest maps in a cool, dark room where the paper had not yellowed. A researcher could request one and study it under soft light.",
    "Many birds migrate thousands of kilometres each year, following coastlines and star patterns. They burn enormous reserves of fat on the journey.",
    "The mechanic wiped his hands and explained that the engine needed a new belt. The old one had cracked in several places and would not last the winter.",
    "Prime numbers have exactly two divisors: one and themselves. Euclid proved long ago that there are infinitely many of them.",
    "A small bakery on the corner sells bread baked before sunrise. Regular customers arrive early, before the best loaves are gone.",
    "The printer jammed again, so she opened the back panel and eased the paper out carefully. A torn corner had been caught in the rollers.",
    "Whales sing long, low songs that travel for miles through the water. Scientists still debate what the songs are for.",
    "He tightened the bolts in a star pattern, a little at a time, so the plate would sit flat. Overtightening one corner first warps the metal.",
    "The train left the station a few minutes late and picked up speed past the old warehouses. Graffiti on the walls flashed by in colours.",
    "Ferns reproduce with spores rather than seeds, and they have been doing so since long before flowering plants appeared.",
    "She wrote the recipe on a card and taped it inside the cupboard door. The card had her grandmother's handwriting, small and neat.",
    "Rainwater collects in barrels under the downspouts, and in dry weeks the barrels water the flower beds. The savings show on the bill.",
    "The museum's new wing is lit mostly by daylight, which fades gradually through the afternoon. Security guards say the silence changes with the light.",
    "A bicycle stays upright partly because the rider steers into every small lean. No one needs to think about it once it is learned.",
    "The choir rehearsed the same eight bars until the tenors and basses agreed. The director tapped the stand with her pencil and smiled.",
    "Salt preserves food by drawing water out of cells, an environment where most spoiling microbes cannot grow.",
    "The river flooded the lower fields in the spring, and when the water receded it left silt that made the soil richer than before.",
    "He organised his tools by the order he reaches for them, not by size. The drawer made sense only to him.",
    "Glass is made by heating sand with soda and lime until it melts. The mixture cools into a solid that is not a crystal but behaves like one.",
    "The old lighthouse still flashes every night, though ships now navigate by satellite. Locals count the beam's rhythm like a clock.",
    "A doctor listens for more than breath sounds; the rhythm and the pauses say a great deal. She asked the patient to breathe deeply again.",
    "The orchard keeper grafted new branches onto the old trees each spring. The fruit that came was sweeter than either parent tree's.",
    "Thunder arrives after lightning because light travels faster than sound. Counting the seconds between them gives the distance to the storm.",
    "She mended the jacket with thread a shade darker than the fabric. The repair showed, but the jacket was warmer than before.",
    "Ancient astronomers mapped the stars precisely enough to predict eclipses. They had no telescopes, only careful records kept for centuries.",
    "The cafe grinds its coffee each morning before the doors open. The smell reaches the pavement before the first customer does.",
    "A river carves its valley grain by grain over millions of years. The canyon walls show the layers the water once passed.",
    "He replaced the worn brake pads himself, checking the manual twice. The wheels turned freely again when the job was done.",
    "Honey keeps almost indefinitely because its low water content and acidity deter microbes. Sealed jars from ancient tombs were still edible.",
    "The market opened at dawn with stalls of fruit, fish and woven baskets. Prices were set with chalk on small black slates.",
    "Comets are mostly ice and dust; their tails grow as the Sun's heat turns the ice to vapour. The tail always points away from the Sun.",
    "She taught the children to read with patience that surprised her. Their progress, uneven at first, became steady by spring.",
    "The bridge's cables are tightened in a sequence the engineers compute in advance. A single cable carries more weight than a loaded truck.",
    "Photographs fade in strong sunlight, so the albums stay in a dark cupboard. The oldest pages crackle when they are turned.",
    "Bats navigate by echo, calling as they fly and reading the returning sound. They can catch insects in complete darkness.",
    "The farmer rotated his crops: wheat one year, beans the next. The soil stayed healthy and the yields held steady.",
    "A violin's sound comes from the whole body vibrating, not only the strings. The bow's speed and pressure shape the tone.",
    "She filed the report in the blue folder and made a note on the calendar for Friday. The office would be quiet until the audit.",
    "Tides rise and fall twice a day because the Moon's gravity pulls on the oceans. The Sun's pull adds to the effect at new and full moon.",
    "The tailor measured twice and marked the cloth with chalk. The suit would be ready in three weeks, hemmed and pressed.",
    "Bees communicate the direction of flowers by dancing in the hive. The angle of the dance maps the angle from the sun.",
    "He sanded the table down to bare wood and oiled it by hand. The grain emerged, golden and deep, under the cloth.",
    "Earthquakes travel as waves through rock, and the fastest waves arrive first at distant stations. Timing them locates the epicentre.",
    "The small hotel keeps a guest book that goes back forty years. Recent pages mention the same quiet courtyard and slow breakfasts.",
    "Stars form inside clouds of gas and dust when gravity pulls the material together. The pressure at the centre finally ignites fusion.",
    "She learned to swim late in life, starting in the shallow end each Tuesday. By August she swam the length of the pool without stopping.",
    "A well-tuned piano has strings under enormous tension; the frame is cast iron to hold them. Tuning is the art of small adjustments.",
    "The city replaced the streetlights with warmer bulbs after residents complained. The new light is easier on the eyes and the moths.",
    "Coral reefs grow slowly, building skeletons from minerals in the water. Entire islands rest on the work of tiny animals.",
    "He kept a journal of the weather for a year, noting clouds and wind. The patterns surprised him: the storms came in threes.",
    "Maps flatten a round Earth, so every projection distorts something. Sailors chose charts that kept angles true for navigation.",
    "The cheese aged in the cool cellar, turned and brushed each week. Its rind grew firm and its smell deepened by the month.",
    "Sound travels through steel faster than through air, which is why a distant train can be heard through the rails first.",
    "She divided the bulbs among the borders, planting twice as many as last year. The garden would be a wash of colour by May.",
    "Ancient scribes copied texts by hand, and every copy introduced small changes. Scholars compare the copies to recover the original.",
    "The mechanic's shop opened at seven, and by nine the queue of bicycles stretched to the pavement. Spring always brought the punctures.",
    "Clouds form when moist air rises and cools below its dew point. The shapes they take depend on the winds at different heights.",
    "He cooked the onions slowly, letting them soften without colour. The base of the soup mattered more than anything that followed.",
    "A pendulum swings with a period that depends on its length, not its weight. Galileo noticed this watching lamps in a cathedral.",
    "The archive stored its films in chilled vaults to slow the decay of the nitrate. Digital copies were made before the originals crumbled.",
    "Wolves hunt in packs, coordinating through posture and short barks. The pack's success depends on every member knowing the plan.",
    "She threaded the loom with blue wool, counting the strands twice. The pattern would emerge row by row over the winter.",
    "Volcanoes build new land where the plates pull apart or where a hot plume rises. The newest rock on Earth is found at their vents.",
    "The post office on the square still sorts letters by hand in the morning. The clerk knows most of the addresses by heart.",
    "A lever multiplies force in proportion to the lengths of its arms. The same principle lifts a car with a jack and a child on a seesaw.",
    "He learned the piano as a child and returned to it after thirty years. His fingers remembered pieces his mind had long forgotten.",
    "Snow insulates the ground, holding the soil warmer than the air above it. Winter wheat survives under the blanket.",
    "The harbour pilot boards every large ship before it enters the narrow channel. No one knows the sandbanks like she does.",
    "Iron rusts when it meets water and oxygen; the rust is a new compound, not simply the old metal gone. Galvanising adds a protective zinc coat.",
    "She labelled the jam jars with the fruit and the year, in pencil so the glass could be reused. The cellar shelves filled by autumn.",
    "Migrating salmon return to the stream where they hatched, guided partly by its smell. Dams and warm water make the journey harder each year.",
    "The carpenter cut the joint by hand, paring with the chisel until the two pieces met without a gap. Glue and time would do the rest.",
    "Lightning heats the air so fast that it expands explosively; that sudden expansion is the thunder. The bolt itself is hotter than the Sun's surface.",
    "The village bakery closed for a month each summer while the family harvested the wheat. The whole street seemed quieter without its ovens.",
    "A glacier flows downhill like a very slow river of ice, carrying rocks that scrape the valley floor. Its retreat leaves lakes behind.",
    "She kept receipts in a shoebox and balanced the accounts on Sunday evenings. The habit outlasted three different bookkeeping programs.",
    "Echoes return after a delay that depends on the distance to the reflecting surface. Bats and dolphins read those delays with precision.",
    "The apiary sits at the edge of the orchard, where the bees work both the blossoms and the clover. The first honey of the year is pale and floral.",
    "Parchment was made from animal skins stretched and scraped thin. A single book could take a whole herd, which is why scribes reused it.",
    "He serviced the mower in early spring, changing the oil and sharpening the blade. The first cut of the season was clean and even.",
    "The Moon keeps one face toward the Earth because its rotation matches its orbit. The far side was unseen until spacecraft flew past it.",
    "The old inn cooks everything over a wood fire, and the dining room smells of smoke and rosemary. Reservations fill a month ahead.",
    "Desert plants store water in thick stems and open their pores only at night. The morning dew on their spines is collected, not wasted.",
    "She practised her speech in front of the mirror until the pauses felt natural. On the day, she forgot the nerves and remembered the words.",
    "A cantilever bridge carries its load on arms anchored at one end. The design allowed longer spans than arches ever could.",
    "The weekly market moves through the villages on a fixed rotation. Everyone knows which square to visit on which morning.",
    "Coal and oil hold the stored energy of ancient forests and seas. Burning them releases that energy, and with it carbon laid down long ago.",
    "He mended the fence where the deer had pushed through, using wire and a pair of pliers. The tracks in the mud showed they had tried twice.",
    "Octopuses change colour with cells that stretch and shrink under their skin. Their camouflage can mimic texture as well as shade.",
    "The telegraph operator learned to read the clicks almost as fast as speech. Whole conversations crossed the continent in dots and dashes.",
    "She knitted the sweater from wool she had spun herself. The yarn was uneven in places, and that made the finished piece hers alone.",
    "The atmosphere thins with altitude, and beyond a few hundred kilometres it merges with space. Satellites orbit where the drag is nearly nothing.",
    "The stone bridge has stood since Roman times, its arches still carrying carts and now cars. The keystone at each crown bears the mason's mark.",
    "He set the table with the good china for the holiday, checking the silver against the list. One fork was missing, as it always was.",
    "Forests breathe in the carbon dioxide that cities breathe out, and the exchange spans continents. A tree's lifetime is a ledger of air.",
    "The lighthouse keeper's log records the ships, the weather and the birds. The last entry is in the same steady hand as the first.",
    "Sugar crystals grow on a string dipped in syrup, building slowly from the dissolved sugar. Rock candy is geology in a jar.",
    "She walked the same route each evening, past the bakery and the canal. The changes were small: a new sign, a painted door, a tree in flower.",
    "Radios tune to a frequency by resonating with it, the way a swing responds to pushes at the right moment. The antenna's length matters too.",
    "The potter threw the clay in one motion, then trimmed the foot with a wire. The kiln's heat would fix the form, or break it.",
    "Wetlands filter the water that passes through them, and they slow floods by holding the rain. Draining them for fields undid both gifts.",
    "He rebuilt the stone wall after the frost heaved it, fitting each stone by feel. The wall had stood for a century; his repairs must too.",
    "The blood carries oxygen bound to iron in the red cells. Carbon monoxide binds the same iron far more tightly, which is why it is dangerous.",
    "The theatre's balcony gives the best view of the stage, and the worst of the ceiling's plaster. The cheaper seats hear just as well.",
    "She canned the tomatoes in late August, when the kitchen filled with steam and the smell of vinegar. The shelves would carry them into March.",
    "Ocean currents carry warm water toward the poles and cold water back, evening the planet's temperatures. The Gulf Stream warms European winters.",
    "The blacksmith heated the iron until it glowed and hammered it into a hook. The shop smelled of coal and hot metal until evening.",
    "Language changes generation by generation, and the old forms linger in sayings. Dictionaries chase the language as it moves.",
    "He patched the rowboat's hull with canvas and tar, working from the inside. The boat leaked a little at first, then settled and held.",
    "Ice floats because it is less dense than the water it came from. The layer that forms on a lake insulates the life beneath it.",
    "The observatory's dome rotates on a track of ball bearings, a whisper against the night. The telescope inside tracks the stars for hours.",
    "She practised her handwriting with a fountain pen until the strokes were even. The ink stained her fingers, and the letters improved.",
    "Bamboo grows faster than any other plant, sometimes a metre in a day. Its stems are hollow, which makes them light and strong.",
    "The city mends its streets in the summer, closing one lane at a time. The drivers complain, and then the roads are smooth again.",
    "A sailboat tacks against the wind by angling its sail, trading distance for direction. The keel keeps the boat from sliding sideways.",
    "The old mill still grinds flour between stones that have turned for two centuries. The water wheel was rebuilt, but the stones are original.",
    "Diamonds form deep in the mantle under pressures that squeeze carbon into the hardest crystal. Volcanic pipes bring them to the surface.",
    "He organised the bookshop by feel rather than alphabet, placing the books readers would want together. New customers were always surprised.",
    "The heron stands in the shallows for an hour, then strikes faster than the eye can follow. Its patience is the whole hunt.",
    "Telephone wires sang in the wind, a sound the village knew all winter. The poles marched down the valley, leaning slightly with age.",
    "The chemist titrated the solution drop by drop until the colour changed. The reading matched the textbook within a tenth of a millilitre.",
    "Chocolate melts just below body temperature, which is why it dissolves on the tongue. Tempering aligns the crystals for the snap.",
]


def corpus_text() -> str:
    return "\n\n".join(ROWS)


def rows() -> list[dict]:
    return [{"text": r} for r in ROWS]


def heal_path() -> Path:
    from .. import paths
    return paths.folder("datasets") / "prune-heal" / "heal.jsonl"


def ensure_heal_data() -> Path:
    """The healing recipe's fallback dataset: the built-in rows as a plain-text JSONL beside the app's datasets."""
    p = heal_path()
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows()), encoding="utf-8")
    return p


def wikitext_path() -> Path:
    from .. import paths
    return paths.folder("datasets") / "prune-heal" / "wikitext2.jsonl"


def ensure_wikitext(rows_n: int = 3000) -> Path:
    """A local general-text corpus kept as JSONL beside the app's datasets: a slice of WikiText-2 raw, downloaded
    once, used for the held-out perplexity tail. Falls back to the built-in corpus on any error."""
    p = wikitext_path()
    if p.is_file():
        return p
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train", streaming=True)
        got = []
        for r in ds:
            t = (r.get("text") or "").strip()
            if t:
                got.append(t)
            if len(got) >= rows_n:
                break
        if got:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in got), encoding="utf-8")
            return p
    except Exception:
        pass
    return ensure_heal_data()


_C4_REACHABLE: bool | None = None


def _c4_reachable() -> bool:
    """One quick, cached check at Heal time: can the Hub be reached? Decides C4 against the built-in fallback."""
    global _C4_REACHABLE
    if _C4_REACHABLE is None:
        import urllib.request
        try:
            with urllib.request.urlopen("https://huggingface.co/api/datasets/allenai/c4", timeout=4) as r:
                _C4_REACHABLE = r.status == 200
        except Exception:
            _C4_REACHABLE = False
    return _C4_REACHABLE


def healing_data() -> dict:
    """The healing recipe's data fields. `allenai/c4` is the corpus Gromov et al. healed on (not gated, ODC-BY);
    config `en`, streamed, so nothing large downloads — the run's row cap stops the read. Without a connection to
    the Hub, the built-in general-text corpus stands in."""
    if _c4_reachable():
        return {"data": "allenai/c4", "data_subset": "en", "data_split": "train", "streaming": True}
    return {"data": str(ensure_heal_data()), "data_subset": "", "data_split": "train", "streaming": False}


HOLDOUT = [
    "The clockmaker worked by a window that faced the square, adjusting escapements with tweezers no thicker than a hair. Each clock he repaired left with its own rhythm.",
    "Volcanic soil is rich in minerals, and farmers on the slopes plant vines in terraces cut centuries ago. The wine from those fields tastes of the ash.",
    "She catalogued the shells by the pattern of their ridges, sketching each one before it went into the drawer. The collection filled three cabinets and one notebook.",
    "A pulley halves the force needed to lift a weight by doubling the length of rope pulled. Cranes and wells use the same trick in different sizes.",
    "The town band practised in the old fire hall on Thursday evenings. When the doors were open, the brass could be heard across the river.",
    "Hibernating animals slow their hearts to a few beats a minute and live on stored fat. A sudden warm spell can wake them at the worst time.",
    "He repaired the roof before the rains, replacing the tiles one by one. The ladder wobbled on the soft ground, but the job was done by dusk.",
    "Ink from oak galls was the standard for centuries, darkening as it dried. Scribes mixed it fresh each week and kept their recipes close.",
    "The ferry crosses the strait every hour in summer and every two in winter. Its captain has known the currents since he was a deckhand.",
    "Ants lay scent trails that other ants follow, and the trail strengthens with every trip. A broken trail scatters the column until it is rebuilt.",
    "She weighed the flour and the water to the gram, and the bread came out the same every time. Her notebook recorded the weather beside each loaf.",
    "The northern lights follow the magnetic field, and their colour depends on which gas the particles strike. Green is oxygen high in the atmosphere.",
    "The canal locks lift a boat in steps, each chamber filling before the next gate opens. The whole ascent takes most of an afternoon.",
    "He taught himself to carve in the evenings, starting with spoons and moving to birds. The shavings under his bench smelled of cedar.",
    "Cacti open their flowers at night for moths and bats, and the blooms last a single night. The desert knows its pollinators by their hours.",
    "The newspaper archive keeps bound volumes going back to the first issue. The paper of the war years is brittle and must be turned with cotton gloves.",
    "A mirror reverses left and right because it reflects the light straight back, not because it turns the image. The reversal is in the direction of the gaze.",
    "The orchard's bees winter in stacked hives behind a windbreak of pines. On the first warm day, the keepers check the honey stores.",
    "River deltas build outward as the current drops its silt, and the land grows by a field every few years. Old maps show the coastline moving.",
    "She restrung the guitar by ear, tightening each string until the fifth fret matched the next open string. The old instrument came back to life.",
    "Fog forms when warm air passes over cold water, and it lifts when the sun warms the surface. Fishermen read the fog like a tide table.",
    "The blacksmith's anvil rang like a bell under the hammer, a sound that carried across the village. Children timed their games by the rhythm of the blows.",
    "Lichens are a partnership of fungus and algae, each supplying what the other cannot make. They are the first settlers on bare rock.",
    "He kept the seed packets in a tin, sorted by the month of sowing. The tin rusted where the damp had reached it, but the labels held.",
    "A ship's log records the wind and the miles and the temper of the sea. The entries from a storm read differently from those of a calm.",
    "The museum dusts its dinosaur hall at night, when the ladders can stand between the cases. The bones have held their poses for a century.",
    "Snowflakes grow as six-sided crystals because of how water molecules link, and no two fall through the same air. The shapes record the clouds they passed.",
    "The weekly paper prints the births, the deaths and the price of lambs. Its editor sets the type by hand on Tuesday afternoons.",
    "Wolves mark the edges of their range and patrol it in a day's travel. The scent posts tell neighbouring packs where the boundary runs.",
    "She pressed the flowers between blotting paper under a stack of dictionaries. By winter the petals were flat and bright as painted silk.",
]


def holdout_text() -> str:
    return "\n\n".join(HOLDOUT)


def holdout_rows() -> list[dict]:
    return [{"text": r} for r in HOLDOUT]
