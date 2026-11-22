"""Well-known lines of verse with their meter and number of strong beats, to check the scansion in `meter.py`.

`python -m bistro_local.evals scan --canon` prints the confusion table. The expected labels follow standard
scansion; where critics read a line two ways the line is still listed, so misses show up honestly.
"""
from __future__ import annotations

CANON = [
    ("This is the forest primeval, the murmuring pines and the hemlocks", "dactylic", 6),
    ("Take her up tenderly, lift her with care", "dactylic", 4),
    ("Half a league, half a league, half a league onward", "dactylic", 4),
    ("Cannon to right of them, cannon to left of them", "dactylic", 4),
    ("Just for a handful of silver he left us", "dactylic", 4),
    ("There was an Old Man with a beard", "amphibrachic", 3),
    ("There was a Young Lady whose chin", "amphibrachic", 3),
    ("The Assyrian came down like the wolf on the fold", "anapestic", 4),
    ("And the sheen of their spears was like stars on the sea", "anapestic", 4),
    ("'Twas the night before Christmas, when all through the house", "anapestic", 4),
    ("There was once a young lady of Niger", "anapestic", 3),
    ("Shall I compare thee to a summer's day", "iambic", 5),
    ("The curfew tolls the knell of parting day", "iambic", 5),
    ("Whose woods these are I think I know", "iambic", 4),
    ("Two roads diverged in a yellow wood", "iambic", 4),
    ("By the shores of Gitche Gumee", "trochaic", 4),
    ("Tell me not in mournful numbers", "trochaic", 4),
    ("Double, double toil and trouble", "trochaic", 4),
    ("Tyger Tyger, burning bright", "trochaic", 4),
]

# Written after the scansion rules were fixed and never used to tune them.
HELD_OUT = [
    ("Once upon a midnight dreary, while I pondered, weak and weary", "trochaic", 8),
    ("Twinkle, twinkle, little star", "trochaic", 4),
    ("Mary had a little lamb", "trochaic", 4),
    ("I wandered lonely as a cloud", "iambic", 4),
    ("'Twas brillig, and the slithy toves", "iambic", 4),
    ("Come live with me and be my love", "iambic", 4),
    ("When I consider how my light is spent", "iambic", 5),
    ("She walks in beauty, like the night", "iambic", 4),
    ("Hickory, dickory, dock", "dactylic", 3),
    ("More rapid than eagles his coursers they came", "anapestic", 4),
]


def confusion(lines=CANON) -> dict:
    """Scan each line on its own: rows, the meter confusion table (expected → found) and the counts right."""
    from .meter import scan_texts
    rows, table = [], {}
    for (text, meter, feet), got in zip(lines, scan_texts([ln[0] for ln in lines])):
        r = got[0] if got else {"meter": None, "feet": 0, "fit": 0.0, "syllables": 0, "stress": "", "engine": ""}
        ok = (r["meter"], r["feet"]) == (meter, feet)
        rows.append({"line": text, "expected": f"{meter} {feet}", "found": f"{r['meter']} {r['feet']}", "fit": r["fit"],
                     "syllables": r["syllables"], "meter_ok": r["meter"] == meter, "exact_ok": ok, "stress": r["stress"]})
        table.setdefault(meter, {}).setdefault(r["meter"] or "none", 0)
        table[meter][r["meter"] or "none"] += 1
    return {"rows": rows, "table": table, "n": len(rows), "meter_right": sum(r["meter_ok"] for r in rows),
            "meter_and_feet_right": sum(r["exact_ok"] for r in rows), "engine": (got[0]["engine"] if got else "")}
