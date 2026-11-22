"""English scansion: the meter and number of feet of each line of verse.

The scanner is Calliope-ts (phonological scansion with stanza context), run through the JavaScript toolbox
(`bistro_local/js.py`, bridge `calliope.mjs`). `scan_text` and `share` use it; `engine()` names what answered. Where no
JavaScript runtime exists, the dictionary scanner below answers instead and results say so:


Pronunciations come from the CMU Pronouncing Dictionary (`cmudict.dict`, downloaded on first use into the datasets
folder); a rule-of-thumb counter covers words it lacks. Each syllable has a class (primary stress in a longer word,
unstressed, secondary stress, content monosyllable, function monosyllable) and a cost for sitting on a strong or weak
beat. A line is aligned to every meter template of every foot count, with the variations real verse uses (a headless
first foot, an added opening syllable, a dropped or extra final syllable, each with a small penalty), and the cheapest
alignment wins. `fit` is 1 minus the cost per syllable. A foot is counted as one strong beat. Stdlib only.
"""
from __future__ import annotations

import re
import urllib.request
from functools import lru_cache
from pathlib import Path

CMU_URL = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"
UNITS = {"iambic": "US", "trochaic": "SU", "dactylic": "SUU", "amphibrachic": "USU", "anapestic": "UUS"}
TERNARY = ("dactylic", "amphibrachic", "anapestic")
MAX_FEET = 10
MIN_FIT = 0.78      # a line counts as matching an asked meter at or above this fit ...
TIE = 0.02          # ... and no other meter or foot count reads the line cheaper (a sweep over 0 to 0.35 on 29 lines)
# cost of a syllable class on a strong (S) or weak (U) beat
COST = {"P": (0.0, 0.9), "W": (0.7, 0.0), "X": (0.1, 0.1), "M": (0.0, 0.35), "F": (0.35, 0.0)}
FUNCTION = frozenset("""a an the and or but nor so yet for of in on at to from with by as into onto upon over than
is are was were be been am it its i you he she we they me him her us them my your his our their this that these those
there if not can could will would shall should may might must do does did has have had who whom whose which what when
where how thy thee thou thine ye o oh up out off all some any no too very just then yes about""".split())
_STATE = {"dict": None, "source": "", "note": ""}


# ── pronunciations ─────────────────────────────────────────────────────────────────────────────────────────────────
def _dict_path() -> Path:
    from .. import paths
    return paths.folder("datasets") / "cmudict.dict"


def load_dict(download: bool = True) -> dict[str, list[str]]:
    """word → stress strings ("1 0" as "10"), one per listed pronunciation; {} when the file cannot be had."""
    if _STATE["dict"] is not None:
        return _STATE["dict"]
    p = _dict_path()
    if not p.exists() and download:
        try:
            req = urllib.request.Request(CMU_URL, headers={"User-Agent": "slm-bistro"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(p)
        except Exception as e:
            _STATE["note"] = f"CMU dictionary unavailable ({type(e).__name__}); counting syllables by rule"
    d: dict[str, list[str]] = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.split(" #")[0].strip()
            if not line:
                continue
            w, _, ph = line.partition(" ")
            w = re.sub(r"\(\d+\)$", "", w)
            st = "".join(c[-1] for c in ph.split() if c[-1].isdigit())
            if st and st not in d.setdefault(w, []):
                d[w].append(st)
        _STATE["source"] = "cmudict"
    _STATE["dict"] = d
    return d


def status() -> dict:
    """What scans verse here. Reading this never downloads anything."""
    name = engine(install=False)
    return {"engine": name, "source": name if name != "built-in" else (_STATE["source"] or "CMU dictionary, on first use"),
            "words": len(_STATE["dict"] or {}), "note": _STATE["note"]}


# ── Calliope ──────────────────────────────────────────────────────────────────────────────────────────────────────────
CALLIOPE = "calliope-ts"
BRIDGE = Path(__file__).with_name("calliope.mjs")
_ENGINE: dict = {}


def engine(install: bool = True) -> str:
    """"calliope-ts <version>", installing it into the JavaScript toolbox on first use; "built-in" without a runtime."""
    if _ENGINE.get("name", "built-in") != "built-in" or (_ENGINE and not install):
        return _ENGINE["name"]
    from .. import js
    v = js.installed(CALLIOPE) if js.runtime()["path"] else None
    if not v and install and js.runtime()["installer"]:
        try:
            v = js.add(CALLIOPE)
        except Exception as e:   # offline, or the registry refused: the dictionary scanner still answers
            _STATE["note"] = f"Calliope-ts could not be installed ({e})"
    _ENGINE["name"] = f"{CALLIOPE} {v}" if v else "built-in"
    return _ENGINE["name"]


def _poem(text: str) -> tuple[str, list[str]]:
    """The verse of a generated text with its stanza breaks: (text for the scanner, its lines)."""
    out, lines = [], []
    for raw in text.replace("\\n", "\n").splitlines():
        if not raw.strip():
            if out and out[-1]:
                out.append("")
            continue
        got = verse_lines(raw)
        if got:
            out.append(got[0])
            lines.append(got[0])
    return "\n".join(out).strip(), lines


def _row(line: str, d: dict, name: str) -> dict:
    stress = str(d.get("scansion") or "")
    return {"line": line, "meter": d.get("family") or None, "name": d.get("meter") or "", "feet": int(d.get("feet") or 0),
            "fit": round(float(d.get("certainty") or 0) / 100, 3), "stress": stress,
            "syllables": sum(c.isalpha() for c in stress), "note": d.get("note") or "", "engine": name}


def scan_texts(texts: list[str]) -> list[list[dict]]:
    """Each text read line by line: line, meter, feet, fit in [0, 1], stress, syllables, engine."""
    name = engine()
    poems = [_poem(t) for t in texts]
    if name == "built-in":
        return [[dict(scan(ln), engine=name) for ln in lines] for _, lines in poems]
    from .. import js
    got = js.run(BRIDGE, {"texts": [p[0] for p in poems]})["poems"]
    out = []
    for (_, lines), rows in zip(poems, got):
        if len(rows) != len(lines):   # the scanner split lines differently: keep its own count
            lines = [r.get("text") or f"line {i + 1}" for i, r in enumerate(rows)]
        out.append([_row(ln, r, name) for ln, r in zip(lines, rows)])
    return out


def scan_text(text: str, meter: str | None = None, feet: int | None = None, lines: int = 0) -> dict:
    """The lines of `text` scanned; with `meter` and `feet`, each line's `matches` and the `share` that match."""
    rows = scan_texts([text])[0]
    res = {"lines": rows, "engine": engine()}
    if meter and feet:
        for r in rows:
            r["matches"] = (fits(r["line"], str(meter), int(feet)) if r["engine"] == "built-in"
                            else r["meter"] == str(meter) and r["feet"] == int(feet))
        res["share"] = sum(r["matches"] for r in rows) / max(len(rows), lines or 0) if rows else 0.0
    return res


_VOW = re.compile(r"[aeiouy]+", re.I)
_PREFIX = ("a", "ab", "ad", "be", "com", "con", "de", "dis", "em", "en", "ex", "im", "in", "pre", "pro", "re", "sub", "un")
_LATE = ("ation", "ition", "ution", "ious", "eous", "ity", "ical", "ic", "ial", "ian", "ive", "ify", "ium")


def syllable_count(w: str) -> int:
    w = w.lower()
    n = len(_VOW.findall(w))
    if w.endswith("e") and not w.endswith(("le", "ee", "ie", "ye")) and n > 1:
        n -= 1
    elif w.endswith("es") and not w.endswith(("ses", "zes", "ces", "ges", "xes", "ches", "shes")) and n > 1:
        n -= 1
    elif w.endswith("ed") and not w.endswith(("ted", "ded")) and n > 1:
        n -= 1
    return max(1, n)


def _guess(w: str) -> list[str]:
    n = syllable_count(w)
    if n == 1:
        return ["1"]
    if n == 2:
        return ["10", "01"] if w.lower().startswith(_PREFIX) else ["10"]
    low = w.lower()
    for suf in _LATE:
        if low.endswith(suf) and n >= 3:
            k = n - (3 if suf in ("ation", "ition", "ution") else 2)
            return ["".join("1" if i == k else "2" if i == 0 and k else "0" for i in range(n))]
    v = ["1"] + ["0"] * (n - 1)
    if n >= 4:
        v[2] = "2"
    return ["".join(v)]


def _sib(w: str) -> bool:
    return w.lower().endswith(("s", "z", "x", "sh", "ch", "ge", "ce"))


def variants(word: str) -> tuple[list[str], str]:
    """(stress strings, where they came from: cmu | derived | rule)."""
    d = load_dict()
    w = word.lower().replace("’", "'")
    for cand in (w, "'" + w):
        if cand in d:
            return d[cand], "cmu"
    for suf, extra in (("'s", None), ("'d", ""), ("'ll", ""), ("'re", ""), ("'ve", ""), ("n't", "")):
        if w.endswith(suf) and len(w) > len(suf):
            base = w[:-len(suf)] + ("" if suf == "n't" else "")
            if suf == "n't":
                base = w[:-3]
                if base + "n" in d:
                    base = base + "n"
            if base in d:
                add = ("0" if _sib(base) else "") if extra is None else extra
                return [v + add for v in d[base]], "derived"
    if "'" in w and w.replace("'", "") in d:
        return d[w.replace("'", "")], "derived"
    return _guess(w.replace("'", "")), "rule"


@lru_cache(maxsize=8192)
def classes(word: str) -> tuple[tuple[str, ...], ...]:
    out: list[tuple[str, ...]] = []
    for v in variants(word)[0]:
        if len(v) == 1:
            c = ("F",) if (v == "0" or word.lower() in FUNCTION) else ("M",)
        else:
            c = tuple({"1": "P", "2": "X", "0": "W"}[ch] for ch in v)
        if c not in out:
            out.append(c)
    return tuple(out)


WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|\d+")
_EARLY = {"twas", "tis", "twere", "twill", "twixt", "neath", "til"}


def words(line: str) -> list[str]:
    out = []
    for m in WORD.finditer(line):
        w = m.group(0)
        out.append(w)
    return out


# ── templates and alignment ────────────────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def templates(meter: str, feet: int) -> tuple[tuple[str, float, str], ...]:
    """(beat pattern, penalty, variation name) for a meter with `feet` strong beats."""
    unit = UNITS[meter]
    base = unit * feet
    heads = {"": (base, 0.0, [])}
    if meter == "iambic":
        heads["headless"] = (base[1:], 0.2, ["headless"])
    elif meter == "anapestic":
        heads["headless"] = (base[1:], 0.15, ["headless"])
        heads["headless2"] = (base[2:], 0.3, ["headless"])
    elif meter == "amphibrachic":
        heads["headless"] = (base[1:], 0.2, ["headless"])
    elif meter in ("trochaic", "dactylic"):
        heads["anacrusis"] = ("U" + base, 0.3, ["extra opening syllable"])
    tails = [("", 0.0, [])]
    if meter == "trochaic":
        tails += [("-1", 0.1, ["catalectic"])]
    elif meter == "dactylic":
        tails += [("-1", 0.1, ["catalectic"]), ("-2", 0.2, ["catalectic"])]
    elif meter == "amphibrachic":
        tails += [("-1", 0.1, ["catalectic"])]
    elif meter in ("iambic", "anapestic"):
        tails += [("+1", 0.15, ["feminine ending"])]
        if meter == "anapestic":
            tails += [("+2", 0.3, ["feminine ending"])]
    if meter == "iambic" and feet > 1:
        heads["inversion"] = ("SU" + base[2:], 0.25, ["inverted first foot"])
    for k in range(feet) if meter == "iambic" and feet > 1 else ():   # an anapest among iambs: US → UUS
        heads[f"sub{k}"] = (base[:2 * k] + "U" + base[2 * k:], 0.3, ["anapestic substitution"])
    out: dict[str, tuple[float, str]] = {}
    for (t0, p0, n0) in heads.values():
        for tail, p1, n1 in tails:
            t = t0
            if tail.startswith("-"):
                t = t[:-int(tail[1:])]
            elif tail.startswith("+"):
                t = t + "U" * int(tail[1:])
            if len(t) < 2 or t.count("S") < 1:
                continue
            pen, nm = p0 + p1, ", ".join(n0 + n1)
            if t not in out or pen < out[t][0]:
                out[t] = (pen, nm)
    return tuple((t, p, n) for t, (p, n) in out.items())


def _align(ws: tuple[tuple[tuple[str, ...], ...], ...], t: str):
    """Cheapest way to lay the words' syllables on the beat pattern: (cost, class string) or None."""
    n = len(t)
    memo: dict = {}

    def f(i: int, pos: int):
        if i == len(ws):
            return (0.0, "") if pos == n else None
        key = (i, pos)
        if key in memo:
            return memo[key]
        best = None
        for var in ws[i]:
            end = pos + len(var)
            if end > n:
                continue
            c = sum(COST[k][0 if t[pos + j] == "S" else 1] for j, k in enumerate(var))
            rest = f(i + 1, end)
            if rest is None:
                continue
            tot = c + rest[0]
            if best is None or tot < best[0]:
                best = (tot, "".join(var) + rest[1])
        memo[key] = best
        return best
    return f(0, 0)


def _lengths(ws) -> set[int]:
    sets = {0}
    for w in ws:
        ls = {len(v) for v in w}
        sets = {a + b for a in sets for b in ls}
    return sets


_MARK = {"P": "1", "X": "2", "W": "0", "M": "1", "F": "0"}


@lru_cache(maxsize=4096)
def _scan(ws: tuple) -> list[tuple[float, str, int, str, str, str]]:
    """All (cost, meter, feet, template, class string, variation) the line can take, cheapest first."""
    lens = _lengths(ws)
    out = []
    for m in UNITS:
        for feet in range(1, MAX_FEET + 1):
            for t, pen, nm in templates(m, feet):
                if len(t) not in lens:
                    continue
                a = _align(ws, t)
                if a:
                    out.append((a[0] + pen, m, t.count("S"), t, a[1], nm))
    out.sort(key=lambda r: (r[0], len(r[5])))
    return out


def scan(line: str) -> dict:
    """Syllable count, best meter and feet, fit in [0, 1], the beat template and the stress reading used."""
    ws_raw = words(line)
    unknown = [w for w in ws_raw if variants(w)[1] == "rule"]
    ws = tuple(classes(w) for w in ws_raw)
    res = {"line": line.strip(), "words": len(ws_raw), "unknown": unknown, "syllables": 0, "meter": None, "feet": 0,
           "fit": 0.0, "template": "", "stress": "", "variation": "", "alternatives": []}
    if not ws:
        return res
    cands = _scan(ws)
    if not cands:
        res["syllables"] = min(_lengths(ws))
        return res
    cost, m, feet, t, cls, nm = cands[0]
    n = len(t)
    res.update(syllables=n, meter=m, feet=feet, fit=round(max(0.0, 1 - cost / n), 3), template=t,
               stress="".join(_MARK[c] for c in cls), variation=nm)
    seen = {(m, feet)}
    for c in cands:
        if (c[1], c[2]) not in seen:
            seen.add((c[1], c[2]))
            res["alternatives"].append({"meter": c[1], "feet": c[2], "fit": round(max(0.0, 1 - c[0] / len(c[3])), 3)})
        if len(res["alternatives"]) >= 3:
            break
    return res


def fits(line: str, meter: str, feet: int) -> bool:
    """Whether the line scans as `meter` with `feet` beats: a good enough fit that no other meter beats by much."""
    ws = tuple(classes(w) for w in words(line))
    if not ws:
        return False
    cands = _scan(ws)
    mine = [c for c in cands if c[1] == meter and c[2] == feet]
    if not mine:
        return False
    best = cands[0]
    c = mine[0]
    return max(0.0, 1 - c[0] / len(c[3])) >= MIN_FIT and c[0] <= best[0] + TIE


_BULLET = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s*")


def verse_lines(text: str) -> list[str]:
    """The lines of a generated text that can be verse: bullets and numbering stripped, preambles and blanks dropped."""
    out = []
    for raw in text.replace("\\n", "\n").splitlines():
        s = _BULLET.sub("", raw).strip().strip("*_ \"“”")
        if len(words(s)) < 2 or s.endswith(":") or s.lower().startswith(("here", "sure", "certainly", "note")):
            continue
        out.append(s)
    return out


def share(text: str, meter: str, feet: int, lines: int = 0) -> float:
    """The share of lines in `text` that match the meter and foot count; with `lines`, divided by at least that many."""
    return float(scan_text(text, meter, feet, lines).get("share", 0.0))
