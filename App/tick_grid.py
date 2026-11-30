from __future__ import annotations

import math
import re

import pymupdf

from aerodrome_grid_diagnostic import _calculated_complement, _format_coordinate
from orientation_turn import _collect_text_lines

# ---------------------------------------------------------------------------
# Tick tabanli grid tespiti (Approach / Radar Minimum Altitudes)
#
# Bu chartlarda grid CIZGISI yoktur; ROI (cerceve) kenarlarinda kisa tick isaretleri ve
# enlem/boylam degerleri vardir. Yontem:
#   1. ROI kenarlarina dik, kisa, tek parcali cizgileri (tick) topla.
#   2. Koordinat etiketlerini oku ve ROI'nin en yakin kenarina gore eksene ayir
#      (sol/sag kenar -> LAT, ust/alt kenar -> LONG; harf yalniz ipucu).
#   3. Her etiketi kendi kenarindaki (veya karsi kenardaki) tick'e bagla; iki kenarda da tick
#      varsa cizgi iki tick'ten gecer (egimli meridyenler dahil), tek kenarda varsa egim 0 alinir.
#   4. Sonuc, aerodrome grid ile AYNI veri yapisinda dondurulur: sonraki asamalar
#      (hesaplanan cizgiler, afin uydurma, GeoPDF yazimi) degismeden calisir.
# ---------------------------------------------------------------------------

_LABEL_RE = re.compile(
    r"(?<![\d.,])(\d{1,3})\s*[°º˚]\s*"
    r"(?:(\d{1,2}(?:[.,]\d+)?)\s*['′’]\s*"
    r"(?:(\d{1,2}(?:[.,]\d+)?)\s*(?:[\"″”]|['′’]{2}))?)?"
    r"\s*([NSEW])\b",
    re.IGNORECASE,
)

_TICK_MIN, _TICK_MAX = 3.0, 18.0
_EDGE_TOL = 2.5          # tick ucu ile ROI kenari arasi
_LABEL_EDGE_MAX = 45.0   # etiket merkezi en fazla bu kadar uzak olabilir
_OWN_TICK_TOL = 16.0     # etiket ile kendi kenarindaki tick arasi (kenar boyunca)
_MAX_TILT = math.tan(math.radians(6.0))


def _collect_ticks(page: pymupdf.Page, roi: pymupdf.Rect) -> dict[str, list[float]]:
    """{'L','R','T','B'} -> kenar boyunca tick konumlari (gorunen sayfa uzayi)."""
    rm = page.rotation_matrix
    raw = {"L": [], "R": [], "T": [], "B": []}
    for drawing in page.get_drawings():
        items = drawing.get("items", ())
        if len(items) != 1 or items[0][0] != "l":
            continue
        a, b = items[0][1] * rm, items[0][2] * rm
        length = math.hypot(a.x - b.x, a.y - b.y)
        if not (_TICK_MIN <= length <= _TICK_MAX):
            continue
        if abs(a.y - b.y) <= 0.6:  # yatay tick -> sol/sag kenar
            y = (a.y + b.y) / 2
            if roi.y0 - 2 <= y <= roi.y1 + 2:
                xs = (min(a.x, b.x), max(a.x, b.x))
                if min(abs(v - roi.x0) for v in xs) <= _EDGE_TOL:
                    raw["L"].append(y)
                if min(abs(v - roi.x1) for v in xs) <= _EDGE_TOL:
                    raw["R"].append(y)
        elif abs(a.x - b.x) <= 0.6:  # dikey tick -> ust/alt kenar
            x = (a.x + b.x) / 2
            if roi.x0 - 2 <= x <= roi.x1 + 2:
                ys = (min(a.y, b.y), max(a.y, b.y))
                if min(abs(v - roi.y0) for v in ys) <= _EDGE_TOL:
                    raw["T"].append(x)
                if min(abs(v - roi.y1) for v in ys) <= _EDGE_TOL:
                    raw["B"].append(x)
    ticks = {}
    for edge, values in raw.items():
        unique: list[float] = []
        for v in sorted(values):
            if not unique or v - unique[-1] > 0.5:
                unique.append(v)
        ticks[edge] = unique
    return ticks


def _parse_labels(page: pymupdf.Page, roi: pymupdf.Rect) -> list[dict]:
    margin = _LABEL_EDGE_MAX + 5.0
    area = pymupdf.Rect(roi.x0 - margin, roi.y0 - margin, roi.x1 + margin, roi.y1 + margin) & page.rect
    labels = []
    for line in _collect_text_lines(page, area):
        found = list(_LABEL_RE.finditer(line["text"]))
        if len(found) != 1:  # "37° 53.89' N - 040° 12.50' E" (ARP) gibi cok koordinatli satirlar grid degildir
            continue
        m = found[0]
        if len(line["text"]) - (m.end() - m.start()) > 3:  # etiket satirinin tamamidir; baska metin karisiksa atla
            continue
        value = float(m.group(1)) + float((m.group(2) or "0").replace(",", ".")) / 60.0 \
            + float((m.group(3) or "0").replace(",", ".")) / 3600.0
        hemisphere = m.group(4).upper()
        if value > (90.0 if hemisphere in "NS" else 180.0):
            continue
        if hemisphere in "SW":
            value = -value
        rect = line["rect"]
        labels.append({
            "text": m.group(0).strip(), "hemisphere": hemisphere, "value": value,
            "letter_axis": "LAT" if hemisphere in "NS" else "LONG",
            "x": (rect.x0 + rect.x1) / 2, "y": (rect.y0 + rect.y1) / 2,
        })
    return labels


def _nearest(values: list[float], target: float, tolerance: float):
    best = None
    for v in values:
        d = abs(v - target)
        if d <= tolerance and (best is None or d < best[0]):
            best = (d, v)
    return best  # (mesafe, deger) | None


def detect_tick_grid_candidates(page: pymupdf.Page, roi: pymupdf.Rect) -> dict:
    ticks = _collect_ticks(page, roi)
    labels = _parse_labels(page, roi)
    center_x, center_y = (roi.x0 + roi.x1) / 2, (roi.y0 + roi.y1) / 2

    lines = {"LAT": {}, "LONG": {}}   # kilit: (kullanilan tick pozisyonu) -> (offset, satir)
    used_points: list[tuple[float, float]] = []
    for lab in labels:
        distances = {"L": abs(lab["x"] - roi.x0), "R": abs(lab["x"] - roi.x1),
                     "T": abs(lab["y"] - roi.y0), "B": abs(lab["y"] - roi.y1)}
        edge = min(distances, key=distances.get)
        if distances[edge] > _LABEL_EDGE_MAX:
            continue
        axis = "LAT" if edge in ("L", "R") else "LONG"
        horizontal = axis == "LAT"
        opposite = {"L": "R", "R": "L", "T": "B", "B": "T"}[edge]
        along = lab["y"] if horizontal else lab["x"]
        line_length = (roi.x1 - roi.x0) if horizontal else (roi.y1 - roi.y0)  # cizgi boyu

        own = _nearest(ticks[edge], along, _OWN_TICK_TOL)
        anchor = own[1] if own else along
        opp = _nearest(ticks[opposite], anchor, line_length * _MAX_TILT + (0.0 if own else 10.0))
        if own is None and opp is None:
            continue

        def edge_coord(e):
            return {"L": roi.x0, "R": roi.x1, "T": roi.y0, "B": roi.y1}[e]

        slope = 0.0
        if own and opp:
            p1, p2 = (edge_coord(edge), own[1]), (edge_coord(opposite), opp[1])
            t1, v1 = p1  # (kenar koordinati, tick konumu): LAT -> (x, y); LONG -> (y, x)
            t2, v2 = p2
            slope = (v2 - v1) / (t2 - t1) if t2 != t1 else 0.0
            if abs(slope) > _MAX_TILT:
                opp, slope = None, 0.0
        # cizgi: yatay icin y = a + slope*(x-c), dikey icin x = a + slope*(y-c)
        if own:
            t_ref, v_ref = edge_coord(edge), own[1]
            points = [(edge_coord(edge), own[1])] + ([(edge_coord(opposite), opp[1])] if opp else [])
        else:
            t_ref, v_ref = edge_coord(opposite), opp[1]
            points = [(edge_coord(opposite), opp[1])]
        center = center_x if horizontal else center_y
        a = v_ref + slope * (center - t_ref)
        offset = (own[0] if own else opp[0])
        hemisphere = lab["hemisphere"]
        expected = ("N", "S") if axis == "LAT" else ("E", "W")
        if hemisphere not in expected:  # harfi ters basilmis chart
            hemisphere = expected[0] if lab["value"] >= 0 else expected[1]
        caption = _format_coordinate(lab["value"], axis, hemisphere)
        start, end = ((roi.x0, roi.x1) if horizontal else (roi.y0, roi.y1))
        item = (a, start, end, caption, lab["value"], hemisphere, slope, center)
        key = round(lab["value"], 6)
        old = lines[axis].get(key)
        if old is None or offset < old[0]:
            lines[axis][key] = (offset, item, points, "two-edge" if (own and opp) else "single-edge")

    lat = sorted((v[1] for v in lines["LAT"].values()), key=lambda it: it[0])
    lon = sorted((v[1] for v in lines["LONG"].values()), key=lambda it: it[0])
    for axis in ("LAT", "LONG"):
        for _off, _item, pts, _mode in lines[axis].values():
            used_points.extend((p[0], p[1]) if axis == "LAT" else (p[1], p[0]) for p in pts)

    calculated, calculation = _calculated_complement(
        {"LAT": lat, "LONG": lon}, float(page.rect.width), float(page.rect.height), roi, labels)
    modes = {m for ax in ("LAT", "LONG") for _o, _i, _p, m in lines[ax].values()}
    return {
        "LAT": lat, "LONG": lon, "CALCULATED": calculated, "labels": labels,
        "calculation": calculation, "roi": roi,
        "method": "ticks", "tick_points": used_points,
        "tick_mode": "two-edge" if modes == {"two-edge"} else ("/".join(sorted(modes)) if modes else ""),
        "ticks_found": {k: len(v) for k, v in ticks.items()},
    }
