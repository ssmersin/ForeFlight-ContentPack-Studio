from __future__ import annotations

import re
import sys
from pathlib import Path

import pymupdf

# ---------------------------------------------------------------------------
# FLIP PDF metin cozucu -- TEK KAYNAK
#
# Sorun: FLIP PDF'lerinde yazi tipleri (Gen_Century-Gothic ...) ToUnicode tablosuz gomulur; PyMuPDF bu
# durumda karakterleri ham glyph KODU olarak verir ("28-00" -> '!3700'). Dogru metin, fontun kendi
# /Encoding /Differences tablosundaki glyph adlarindan (MTnn = cp1252 kodu, uniXXXX, AGL adlari) elde edilir.
#
# Bu cozum YAZI TIPINE OZGU DEGILDIR (font havuzu yoktur): her fontun kendi tablosu okunur.
# Kural: font ToUnicode'suz ise HER ZAMAN, ToUnicode'lu ise yalniz kontrol karakteri gorulurse cozulur.
#
# Tick/grid/GeoPDF modulleri bu dosyayi dogrudan kullanir; orientation_turn.py'deki surume BAGIMLI DEGILDIR.
# Teshis: python flip_text.py sayfa.pdf   (font tablolari + kenar metinlerinin cozulmus hali)
# ---------------------------------------------------------------------------

_NAME_CHARS = {
    "space": " ", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "hyphen": "-", "minus": "-", "endash": "\u2013", "emdash": "\u2014",
    "period": ".", "comma": ",", "colon": ":", "semicolon": ";", "slash": "/", "degree": "\u00b0",
    "quotesingle": "'", "quotedbl": '"', "quoteright": "\u2019", "quoteleft": "\u2018",
    "quotedblright": "\u201d", "quotedblleft": "\u201c", "parenleft": "(", "parenright": ")",
    "percent": "%", "plus": "+", "equal": "=", "asterisk": "*", "ampersand": "&", "bullet": "\u2022",
    "periodcentered": "\u00b7", "underscore": "_", "exclam": "!", "question": "?",
    "Gbreve": "\u011e", "gbreve": "\u011f", "Scedilla": "\u015e", "scedilla": "\u015f",
    "Idotaccent": "\u0130", "dotlessi": "\u0131", "Odieresis": "\u00d6", "odieresis": "\u00f6",
    "Udieresis": "\u00dc", "udieresis": "\u00fc", "Ccedilla": "\u00c7", "ccedilla": "\u00e7",
}


def _glyph_name_to_char(name: str) -> str:
    """Glyph adi -> karakter. MTnn (cp1252), uniXXXX/uXXXX, tek harf, yaygin AGL adlari; en son fontTools.agl."""
    if name in _NAME_CHARS:
        return _NAME_CHARS[name]
    m = re.fullmatch(r"MT(\d{1,3})", name)
    if m and int(m.group(1)) < 256:
        try:
            return bytes([int(m.group(1))]).decode("cp1252")
        except Exception:
            return ""
    m = re.fullmatch(r"uni([0-9A-Fa-f]{4})", name) or re.fullmatch(r"u([0-9A-Fa-f]{4,6})", name)
    if m:
        try:
            return chr(int(m.group(1), 16))
        except Exception:
            return ""
    if len(name) == 1 and name.isalpha():
        return name
    try:
        from fontTools.agl import toUnicode  # istege bagli
        return toUnicode(name) or ""
    except Exception:
        return ""


def differences_map(doc: pymupdf.Document, font_xref: int) -> dict[int, str]:
    """Font /Encoding /Differences -> {kod: karakter}."""
    try:
        kind, val = doc.xref_get_key(font_xref, "Encoding")
        if kind == "xref":
            val = doc.xref_object(int(val.split()[0]))
        elif kind != "dict":
            return {}
        m = re.search(r"/Differences\s*\[(.*?)\]", val, re.S)
        if not m:
            return {}
        out: dict[int, str] = {}
        code = 0
        for tok in re.findall(r"/[^\s/\[\]]+|\d+", m.group(1)):
            if tok.startswith("/"):
                ch = _glyph_name_to_char(tok[1:])
                if ch:
                    out[code] = ch
                code += 1
            else:
                code = int(tok)
        return out
    except Exception:
        return {}


def font_decoders(page: pymupdf.Page) -> dict[str, dict]:
    """Yazi tipi adi -> {"map": {kod: karakter}, "always": bool}. (Onbellek YOK: doc id'si yeniden kullanilabilir.)"""
    doc = page.parent
    dec: dict[str, dict] = {}
    for f in page.get_fonts(full=True):
        name = str(f[3]).split("+")[-1]
        mp = differences_map(doc, f[0])
        if not mp:
            continue
        try:
            no_unicode_map = doc.xref_get_key(f[0], "ToUnicode")[0] in ("null", "")
        except Exception:
            no_unicode_map = False
        entry = dec.setdefault(name, {"map": {}, "always": False})
        entry["map"].update(mp)
        entry["always"] = entry["always"] or no_unicode_map
    return dec


def span_text(span: dict, decoders: dict[str, dict]) -> str:
    chars = [c["c"] for c in span.get("chars", [])]
    entry = decoders.get(str(span.get("font", "")).split("+")[-1])
    if entry and (entry["always"] or any(ord(c) < 32 for c in chars)):
        mp = entry["map"]
        return "".join(mp.get(ord(c), c) for c in chars)
    return "".join(chars)


def _vec_through(m: pymupdf.Matrix, dx: float, dy: float) -> tuple[float, float]:
    return m.a * dx + m.c * dy, m.b * dx + m.d * dy


def collect_text_lines(page: pymupdf.Page, roi_rect: pymupdf.Rect) -> list[dict]:
    """Metin satirlari (gorunen sayfa uzayi): rect, text (cozulmus), nchars, dir, up."""
    rm = page.rotation_matrix
    decoders = font_decoders(page)
    out: list[dict] = []
    for block in page.get_text("rawdict").get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            text = "".join(span_text(s, decoders) for s in line.get("spans", [])).strip()
            if not text:
                continue
            rect = pymupdf.Rect(line["bbox"]) * rm
            rect.normalize()
            c = pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
            if not roi_rect.contains(c):
                continue
            dx, dy = line.get("dir", (1.0, 0.0))
            dx, dy = _vec_through(rm, float(dx), float(dy))
            out.append({
                "rect": rect,
                "text": " ".join(text.split()),
                "nchars": len("".join(text.split())),
                "dir": (dx, dy),
                "up": (dy, -dx),   # yazinin "yukari" vektoru (okuma yonunun 90° CCW'si)
            })
    return out


def collect_text_words(page: pymupdf.Page, area: pymupdf.Rect) -> list[dict]:
    """KELIME duzeyinde metin: her kelimenin cozulmus metni, ham kodu ve GERCEK konumu (karakter kutularindan).

    Bir PDF satirinda birden fazla etiket veya etiket + baska metin ayni 'satir' olarak gelebilir
    ("27-30     27-40   27-50 R-316 ..."). Satir ortasina gore oranla konum tahmin etmek bu durumda yanlis yer verir;
    kelime konumu karakter kutularindan hesaplandigi icin dogrudur."""
    rm = page.rotation_matrix
    decoders = font_decoders(page)
    words: list[dict] = []
    for block in page.get_text("rawdict").get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            dx, dy = line.get("dir", (1.0, 0.0))
            dx, dy = _vec_through(rm, float(dx), float(dy))
            chars = []   # (cozulmus, ham, gorunen kutu, boyut)
            for span in line.get("spans", []):
                entry = decoders.get(str(span.get("font", "")).split("+")[-1])
                raw_chars = [c["c"] for c in span.get("chars", [])]
                use_map = bool(entry) and (entry["always"] or any(ord(c) < 32 for c in raw_chars))
                for ch in span.get("chars", []):
                    raw = ch["c"]
                    decoded = entry["map"].get(ord(raw), raw) if use_map else raw
                    box = pymupdf.Rect(ch["bbox"]) * rm
                    box.normalize()
                    chars.append((decoded, raw, box, float(span.get("size", 8.0))))
            current: list = []

            def flush():
                if not current:
                    return
                rect = pymupdf.Rect(current[0][2])
                for item in current[1:]:
                    rect |= item[2]
                if area.contains(pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)):
                    words.append({"text": "".join(i[0] for i in current), "raw": "".join(i[1] for i in current),
                                  "rect": rect, "dir": (dx, dy), "up": (dy, -dx), "size": current[0][3]})
                current.clear()

            prev = None
            for decoded, raw, box, size in chars:
                if decoded.isspace():
                    flush()
                    prev = None
                    continue
                if prev is not None:   # bosluk karakteri olmasa da buyuk aralik kelimeyi boler
                    def along(b):
                        return (b.x0 + b.x1) / 2 * dx + (b.y0 + b.y1) / 2 * dy, 0.5 * (abs(dx) * b.width + abs(dy) * b.height)
                    s0, h0 = along(prev)
                    s1, h1 = along(box)
                    if (s1 - h1) - (s0 + h0) > 0.9 * size:
                        flush()
                current.append((decoded, raw, box, size))
                prev = box
            flush()
    return words


# ------------------------------------------------------------------ teshis
def font_report(page: pymupdf.Page) -> list[dict]:
    """Her font icin: ToUnicode var mi, Differences kac kod cozdu. 'risk' = ToUnicode'suz ve tablosu bos/yetersiz."""
    doc = page.parent
    rows, seen = [], set()
    for f in page.get_fonts(full=True):
        if f[0] in seen:
            continue
        seen.add(f[0])
        try:
            has_unicode = doc.xref_get_key(f[0], "ToUnicode")[0] not in ("null", "")
        except Exception:
            has_unicode = False
        mapped = len(differences_map(doc, f[0]))
        rows.append({"font": str(f[3]).split("+")[-1], "xref": f[0], "to_unicode": has_unicode,
                     "decoded_codes": mapped, "risk": (not has_unicode) and mapped == 0 and f[2] not in ("TrueType",)})
    return rows


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("kullanim: python flip_text.py sayfa.pdf")
        return 2
    doc = pymupdf.open(Path(argv[1]))
    page = doc[0]
    print(f"{argv[1]}  sayfa {page.rect.width:.0f}x{page.rect.height:.0f}  /Rotate={page.rotation}")
    for row in font_report(page):
        print(f"  font {row['font']:<32} ToUnicode={'var' if row['to_unicode'] else 'YOK'}  "
              f"cozulen kod={row['decoded_codes']:<3} {'<-- RISK' if row['risk'] else ''}")
    print("  --- metin (cozulmus), kenara yakin satirlar ---")
    for line in collect_text_lines(page, page.rect):
        r = line["rect"]
        near_edge = min(r.x0, r.y0, page.rect.width - r.x1, page.rect.height - r.y1) < 60
        if near_edge and len(line["text"]) <= 14:
            print(f"    {line['text']!r:<16} x={r.x0:.0f} y={r.y0:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))