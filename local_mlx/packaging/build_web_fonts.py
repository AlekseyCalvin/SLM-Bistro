"""Build the lean interface's ornamental fonts: subsets of the repository's `fonts/` folder as WOFF2.

Only glyphs the page uses are kept, so the faces together stay small. The output goes to
`bistro_local/web/fonts/` (local edition only; `assets/` ships to the Space and stays as it is).

    ~/miniconda3/bin/python3 local_mlx/packaging/build_web_fonts.py

Needs fontTools with Brotli, plus uharfbuzz for the faces in STATIC (build time only; the app reads the finished
files).
"""
from __future__ import annotations

import re
import string
import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "fonts"
OUT = Path(__file__).resolve().parents[1] / "bistro_local" / "web" / "fonts"

LATIN = string.ascii_letters + string.digits + string.punctuation + " ’‘“”–—…·×°§¶"
# Keep ornament subsets synchronized with the semantic assignments in instruments.js.
INSTRUMENTS = (OUT.parent / "js" / "instruments.js").read_text(encoding="utf-8")
def ornament_chars(family: str) -> str:
    return "".join(re.findall(r"\['" + re.escape(family) + r"', '([^']+)'\]", INSTRUMENTS))

EVERY = None   # keep every mapped glyph (the glyph fonts are tiny already)
# running prose: Latin with its extensions, Greek (the notes' μ, τ, η), punctuation, arrows and mathematical operators
PROSE = "".join(chr(u) for a, b in ((0x20, 0x24F), (0x370, 0x3FF), (0x2000, 0x206F), (0x2070, 0x209F), (0x2100, 0x214F),
                                    (0x2190, 0x21FF), (0x2200, 0x22FF)) for u in range(a, b + 1))

# name → (source file, characters kept)
FACES = {
    "krong-regular": ("krong-regular.ttf", EVERY),
    "krong-bold": ("krong-bold.ttf", EVERY),
    "krong-extrabold": ("krong-extrabold.ttf", EVERY),
    "sinkin-600": ("SinkinSans-600SemiBold.otf", EVERY),
    "sinkin-800": ("SinkinSans-800Black.otf", EVERY),
    "averia-regular": ("averiaserif-regular.ttf", EVERY),
    "averia-italic": ("averiaserif-italic.ttf", EVERY),
    "averia-bold": ("averiaserif-bold.ttf", EVERY),
    "neueral-medium": ("neueral-medium.ttf", EVERY),
    "neueral-black": ("neueral-black.ttf", EVERY),
    "lovemarks": ("lovemarks.ttf", ornament_chars("Lovemarks")),
    "fantasy": ("Fantasy Clipart.ttf", ornament_chars("Fantasy Clipart")),
    "butterflies": ("butterflies.ttf", "A"),  # one completion ornament, never a repeating texture
    "nepos-neflo": ("nepos-b-neflo.ttf", string.ascii_letters),
    "nepos-neflool40": ("nepos-b-neflool40.ttf", string.ascii_letters),
    "nepos-poflo": ("nepos-b-poflo.ttf", string.ascii_letters),
    # sigils: planets, elements, zodiac (fine line)
    "hermetic": ("HermeticRegular.ttf", EVERY),
    # alchemical operations and vessels (fine line)
    "alchemy": ("alchemy-symbols.ttf", EVERY),
    # bold woodcut sigils: SAE rail, agent marks, splash
    "spellbook": ("hermeticspellbook.otf", "0muH67zn" "qFr9XCRkfeg" "SBcGsy"),   # SAE rail · agent marks · splash
    # constructivist condensed capitals: wordmark, page numerals
    "vivela": ("VivelaRivoluzione.ttf", string.ascii_uppercase + string.digits + " ·-—.,:/IVX"),
    # editorial serif for headings inside messages
    "deliria": ("deliria-sobria.ttf", LATIN),
    # keycaps for shortcut hints
    "keys": ("type_keys.ttf", string.ascii_letters + string.digits),
    # the SLM / BISTRO title: Nepos's floral initials under its Antiplex tiles (one grid, same advances), swash capitals
    "nepos-initials": ("nepos-i-ini-flo.ttf", "SLM"),
    "nepos-antiplex": ("nepos-t-ant.ttf", "SLM"),
    "kirimomi": ("KirimomiSwash-webfont.ttf", "BISTRO"),
    # accents cast 2026-11-19 (WORKSPACE.md 2.9): a calligraphic italic for recipe names; dooType's Jakob, its thin
    # inline capitals (see STATIC), for group heads and the launch deck's stations
    "roman-antique": ("Roman Antique Italic.ttf", LATIN),
    "dtjakob": ("dtjakobvariableconceptgx.ttf", LATIN),
    # the notes' face (owner, 2026-11-21: "an elegant variable sans, fairly simple but sophisticated, with a mild air of
    # futurism and ultimately book-like", justified and hyphenated, from fonts2/); Georama's width axis lets a note fit
    "georama": ("../fonts2/Georama-master/fonts/variable/Georama[wdth,wght].ttf", PROSE),
    "georama-italic": ("../fonts2/Georama-master/fonts/variable/Georama-Italic[wdth,wght].ttf", PROSE),
    "junicode-italic": ("../fonts2/Junicode/VAR/JunicodeVF-Italic.ttf", LATIN + "".join(chr(u) for u in range(0xA0, 0x250))),   # starter titles (owner, 2026-11-21)
}

# name → axis ranges kept in a variable face (the rest of its design space is cut away)
AXES = {
    "georama": {"wdth": (75, 100), "wght": (300, 700)},
    "georama-italic": {"wdth": (75, 100), "wght": (300, 700)},
    "junicode-italic": {"wdth": 100, "wght": 400, "ENLA": 0},
}

# name → axis location. These faces ship as one static instance with their default features baked into the cmap.
# dT Jakob Variable Concept draws heavy letters with an inline cut as its base glyphs, and its default liga/calt swap in
# the thin inline alternates. CoreText and HarfBuzz apply them; Chromium drops optional ligatures whenever
# letter-spacing is set, so the same CSS showed the heavy letters there. Baked in, every engine draws the thin cut the
# owner chose (wght 30, 2026-11-19) at any letter-spacing.
STATIC = {
    "dtjakob": {"wght": 30},
}


def bake_defaults(font: TTFont, path: Path, location: dict[str, float], keep: list[int]) -> None:
    """Pin `font` to `location` and map each kept character to the glyph default shaping gives it."""
    import uharfbuzz as hb
    from fontTools.varLib.instancer import instantiateVariableFont

    hbfont = hb.Font(hb.Face(hb.Blob.from_file_path(str(path))))
    hbfont.set_variations(location)
    order = font.getGlyphOrder()
    chosen = {}
    for u in keep:
        buf = hb.Buffer()
        buf.add_str(chr(u))
        buf.guess_segment_properties()
        hb.shape(hbfont, buf)
        if len(buf.glyph_infos) == 1:
            chosen[u] = order[buf.glyph_infos[0].codepoint]
    instantiateVariableFont(font, location, inplace=True)
    for table in font["cmap"].tables:
        if table.isUnicode():
            for u, glyph in chosen.items():
                if u in table.cmap:
                    table.cmap[u] = glyph


# faces that keep only their everyday features: Junicode's scholarly alternates would triple its size
FEATURES = {"junicode-italic": ["kern", "liga", "clig", "calt", "mark", "mkmk"]}


def build(name: str, src: str, chars: str | None) -> Path:
    font = TTFont(SRC / src, recalcTimestamp=False)
    cmap = font.getBestCmap() or {}
    keep = sorted(cmap) if chars is None else sorted({ord(c) for c in chars} & set(cmap))
    opts = subset.Options()
    opts.flavor = "woff2"
    opts.layout_features = FEATURES.get(name, ["*"])
    if name in STATIC:
        bake_defaults(font, SRC / src, STATIC[name], keep)
        opts.layout_features = ["kern", "mark", "mkmk"]
        opts.drop_tables += ["GSUB"]   # the substitutions are in the cmap now; left in, they would apply twice
    opts.name_IDs = ["*"]          # keep the copyright and licence records
    opts.notdef_outline = True
    opts.hinting = False
    sub = subset.Subsetter(opts)
    sub.populate(unicodes=keep)
    sub.subset(font)
    if name in AXES:   # after the subset: cutting the axes first leaves gvar records the subsetter cannot read
        from fontTools.varLib.instancer import instantiateVariableFont
        instantiateVariableFont(font, AXES[name], inplace=True)
    out = OUT / f"{name}.woff2"
    font.flavor = "woff2"
    font.save(out)
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    only = set(sys.argv[1:])   # optional: build just these faces
    for name, (src, chars) in FACES.items():
        if only and name not in only:
            continue
        p = build(name, src, chars)
        total += p.stat().st_size
        print(f"{p.name:18} {p.stat().st_size / 1024:6.1f} KB  ← {src}")
    print(f"{'total':18} {total / 1024:6.1f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
