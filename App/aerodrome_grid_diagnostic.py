from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Iterable

import pymupdf

# Reuse the FLIP custom-font decoder already used by the orientation stage.
from flip_text import collect_text_lines as _collect_text_lines  # tek kaynak: orientation_turn'e bagimli degil


# Supports both decimal minutes (40° 19.09' N) and DMS
# (40°19'00'' N), including the FLIP font-decoded quote variants.
_COORD_RE = re.compile(
    r"(?<!\d)(\d{1,3})\s*[°º˚]\s*(\d{1,2}(?:[.,]\d+)?)"
    r"(?:\s*['′’]\s*(\d{1,2}(?:[.,]\d+)?)\s*(?:[\"″”]{1,2}|['′’]{1,2})?)?"
    r"\s*['′’]?\s*([NSEW])\b",
    re.IGNORECASE,
)


def _expanded_roi(roi: pymupdf.Rect, page: pymupdf.Page) -> pymupdf.Rect:
    """Include the chart-edge coordinate labels just outside the neatline."""
    margin_x = page.rect.width * 0.045
    margin_y = page.rect.height * 0.045
    return pymupdf.Rect(
        max(page.rect.x0, roi.x0 - margin_x),
        max(page.rect.y0, roi.y0 - margin_y),
        min(page.rect.x1, roi.x1 + margin_x),
        min(page.rect.y1, roi.y1 + margin_y),
    )


LINE_OPACITY = 0.45   # teshis cizgileri yari saydam (alttaki gercek cizgi/tick gorunsun)
CAPTION_OPACITY = 1.0
CAPTION_SIZE = 7.0    # cizgi/ARP basliklari: kucuk
NOTE_SIZE = 9.0       # ust/alt NOTLAR: buyuk, beyaz dolgulu kutu icinde, cizgilerin onunde
_MAX_TILT = math.tan(math.radians(5.0))  # izgara cizgileri sayfaya gore hafif egik olabilir (yakinsama / 90°'ye yuvarlama)


def _visible_segments(page: pymupdf.Page, horizontal: bool, roi: pymupdf.Rect):
    """ROI ile kesisen, eksene ±5° icinde duz cizgi parcalari (gorunen sayfa uzayinda).
    Dondurur: (x0, y0, x1, y1) -- yatayda x0<x1, dikeyde y0<y1."""
    matrix = page.rotation_matrix
    found = []
    for drawing in page.get_drawings():
        for item in drawing.get("items", ()):
            if not item or item[0] != "l":
                continue
            p1, p2 = item[1] * matrix, item[2] * matrix
            dx, dy = p2.x - p1.x, p2.y - p1.y
            if horizontal:
                if abs(dx) < 6.0 or abs(dy) > abs(dx) * _MAX_TILT + 1.0:
                    continue
                a, b = (p1, p2) if p1.x <= p2.x else (p2, p1)
            else:
                if abs(dy) < 6.0 or abs(dx) > abs(dy) * _MAX_TILT + 1.0:
                    continue
                a, b = (p1, p2) if p1.y <= p2.y else (p2, p1)
            seg = (a.x, a.y, b.x, b.y)
            xs, ys = (a.x, b.x), (a.y, b.y)
            if max(xs) >= roi.x0 and min(xs) <= roi.x1 and max(ys) >= roi.y0 and min(ys) <= roi.y1:
                found.append(seg)
    return found


def _line_at(line, t):
    """Cizgi (a, b, c): yatay icin y = a + b*(x-c), dikey icin x = a + b*(y-c)."""
    return line[0] + line[1] * (t - line[2])


def _merge_segments(segments, horizontal: bool, roi: pymupdf.Rect, tolerance=2.2, max_gap=24.0):
    """Kolineer ve komsu parcalari birlestirir; her kume icin (en kucuk kareler) dogru uydurur.
    Dondurur: [(a, b, c, start, end)] -- a: merkez konumundaki sabit koordinat, b: egim."""
    center = (roi.x0 + roi.x1) / 2 if horizontal else (roi.y0 + roi.y1) / 2
    clusters = []  # her biri: {"pts": [(t, v), ...], "start", "end", "a", "b"}
    items = sorted(segments, key=lambda sg: (sg[0] if horizontal else sg[1]))
    for sg in items:
        if horizontal:
            pts = [(sg[0], sg[1]), (sg[2], sg[3])]
        else:
            pts = [(sg[1], sg[0]), (sg[3], sg[2])]
        (t0, v0), (t1, v1) = pts
        slope = (v1 - v0) / (t1 - t0) if t1 != t0 else 0.0
        mid_t, mid_v = (t0 + t1) / 2, (v0 + v1) / 2
        length = abs(t1 - t0)
        match = None
        for cl in reversed(clusters):
            pred = cl["a"] + cl["b"] * (mid_t - center)
            if abs(pred - mid_v) > tolerance:
                continue
            if length >= 30.0 and len(cl["pts"]) >= 4 and abs(slope - cl["b"]) > 0.03:
                continue
            if t0 <= cl["end"] + max_gap and t1 >= cl["start"] - max_gap:
                match = cl
                break
        if match is None:
            clusters.append({"pts": list(pts), "start": min(t0, t1), "end": max(t0, t1),
                             "a": mid_v - slope * (mid_t - center), "b": slope})
        else:
            match["pts"].extend(pts)
            match["start"] = min(match["start"], t0, t1)
            match["end"] = max(match["end"], t0, t1)
            if len(match["pts"]) >= 4 and match["end"] - match["start"] >= 30.0:
                ts = [p[0] - center for p in match["pts"]]
                vs = [p[1] for p in match["pts"]]
                n = len(ts)
                mt, mv = sum(ts) / n, sum(vs) / n
                den = sum((t - mt) ** 2 for t in ts)
                b = sum((t - mt) * (v - mv) for t, v in zip(ts, vs)) / den if den > 1e-9 else 0.0
                if abs(b) <= _MAX_TILT:
                    match["b"], match["a"] = b, mv - b * mt
    return [(c["a"], c["b"], center, max(c["start"], (roi.x0 if horizontal else roi.y0)),
             min(c["end"], (roi.x1 if horizontal else roi.y1))) for c in clusters]


def _coordinate_labels(page: pymupdf.Page, roi: pymupdf.Rect):
    """Decode coordinate labels only in/along the chart ROI.

    * Ayni satirda 2+ koordinat varsa ("37° 32.99' N - 044° 14.26' E") bu ARP/yukseklik kutusudur,
      grid etiketi degildir -> atlanir.
    * Eksen (LAT/LONG) burada KESINLESTIRILMEZ: bazi chartlarda harfler ters basilmis
      (yatay paralele "37°34'00\"E", dikey meridyene "44°14'00'' N" yazilmis). Eksen, etiketin
      baglandigi cizginin yonunden verilir (_match_grid_lines); `letter_axis` yalnizca ipucu.
    """
    labels = []
    for line in _collect_text_lines(page, roi):
        matches = list(_COORD_RE.finditer(line["text"]))
        if len(matches) != 1:
            continue
        match = matches[0]
        degrees = float(match.group(1))
        minutes = float(match.group(2).replace(",", "."))
        seconds = float((match.group(3) or "0").replace(",", "."))
        value = degrees + minutes / 60.0 + seconds / 3600.0
        hemisphere = match.group(4).upper()
        if hemisphere in ("S", "W"):
            value = -value
        rect = line["rect"]
        labels.append({
            "text": match.group(0).strip(),
            "letter_axis": "LAT" if hemisphere in ("N", "S") else "LONG",
            "hemisphere": hemisphere,
            "value": value,
            # yazi yonu: yatay yazi yatay cizgiye, dikey yazi dikey cizgiye baglanir (kesisim bolgesinde de)
            "text_horizontal": abs(line["dir"][0]) >= abs(line["dir"][1]),
            "x": (rect.x0 + rect.x1) / 2,
            "y": (rect.y0 + rect.y1) / 2,
        })
    unique = {}
    for label in labels:
        key = (round(label["value"], 7), round(label["x"], 1), round(label["y"], 1))
        unique[key] = label
    return list(unique.values())


def _format_coordinate(value: float, axis: str, hemisphere_hint: str = "") -> str:
    hemisphere = hemisphere_hint or (
        ("N" if value >= 0 else "S") if axis == "LAT"
        else ("E" if value >= 0 else "W")
    )
    absolute = abs(value)
    degrees = int(absolute)
    minutes_float = (absolute - degrees) * 60.0
    minutes = int(minutes_float)
    seconds = int(round((minutes_float - minutes) * 60.0))
    if seconds >= 60:
        seconds = 0
        minutes += 1
    if minutes >= 60:
        minutes = 0
        degrees += 1
    return f"{degrees:02d} {minutes:02d} {seconds:02d} {hemisphere}"


def _match_grid_lines(h_lines, v_lines, labels, roi):
    """Her etiketi en yakin UZUN cizgiye baglar; eksen cizgi yonunden gelir (yatay=LAT, dikey=LONG).
    Harf (N/E) yalnizca esitlik durumunda ipucudur."""
    min_h = roi.width * 0.42
    min_v = roi.height * 0.42
    max_dist_h = max(22.0, roi.height * 0.035)
    max_dist_v = max(22.0, roi.width * 0.035)
    long_h = [ln for ln in h_lines if ln[4] - ln[3] >= min_h]
    long_v = [ln for ln in v_lines if ln[4] - ln[3] >= min_v]

    per_line = {"LAT": {}, "LONG": {}}
    for label in labels:
        best = None
        for axis, lines, maxd, horizontal in (("LAT", long_h, max_dist_h, True), ("LONG", long_v, max_dist_v, False)):
            along = label["x"] if horizontal else label["y"]
            cross = label["y"] if horizontal else label["x"]
            for ln in lines:
                if not (ln[3] - 28.0 <= along <= ln[4] + 28.0):
                    continue
                dist = abs(cross - _line_at(ln, along))
                if dist > maxd:
                    continue
                bias = 0.0 if label["letter_axis"] == axis else 0.5  # esitlikte harf ipucu
                # Etiketin yazi yonu cizgiye paralel olmali. Ust/alt kenardaki boylam etiketi yatay bir
                # enlem cizgisinin hemen ustunde durabilir (mesafe ~0) -> paralel olmayana buyuk ceza.
                parallel = label["text_horizontal"] == horizontal
                score = dist + bias + (0.0 if parallel else 15.0)
                if best is None or score < best[0]:
                    best = (score, dist, axis, ln)
        if best is None:
            continue
        _score, dist, axis, ln = best
        key = (round(ln[0], 1), round(ln[1], 4))
        old = per_line[axis].get(key)
        if old is None or dist < old[0]:
            per_line[axis][key] = (dist, ln, label)

    result = {}
    for axis in ("LAT", "LONG"):
        rows = []
        for _dist, ln, label in per_line[axis].values():
            hemisphere = label["hemisphere"]
            expected = ("N", "S") if axis == "LAT" else ("E", "W")
            if hemisphere not in expected:  # harfi ters basilmis chart -> eksene uygun harf
                hemisphere = expected[0] if label["value"] >= 0 else expected[1]
            caption = (label["text"] if label["letter_axis"] == axis else _format_coordinate(label["value"], axis, hemisphere))
            caption = caption.translate({0x2019: "'", 0x2032: "'", 0x201D: '"', 0x2033: '"'})  # Helvetica'da yok -> ASCII
            rows.append((ln[0], ln[3], ln[4], caption, label["value"], hemisphere, ln[1], ln[2]))
        rows.sort(key=lambda item: item[0])
        # ayni degerli (cakisan) cizgileri ele
        dedup = []
        for r in rows:
            if dedup and abs(dedup[-1][0] - r[0]) <= 2.5:
                continue
            dedup.append(r)
        result[axis] = dedup
    return result["LAT"], result["LONG"]


def _median(values):
    values = sorted(values)
    if not values:
        return None
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2.0


def _calculated_complement(candidates, width, height, roi, labels):
    """Fill a single-line axis using the confirmed spacing of the other axis.
    Yalnizca SAYFAYA SIGAN cizgiler uretilir; sigmayanlar `calculation["outside"]` icinde raporlanir."""
    lat, lon = candidates["LAT"], candidates["LONG"]
    missing_axis = "LAT" if len(lat) == 1 and len(lon) >= 2 else (
        "LONG" if len(lon) == 1 and len(lat) >= 2 else None
    )
    if missing_axis is None:
        return [], None

    known = lon if missing_axis == "LAT" else lat
    positions = [item[0] for item in known]
    pixel_intervals = [abs(positions[i + 1] - positions[i]) for i in range(len(positions) - 1)]
    pixel_step = _median(pixel_intervals)
    if not pixel_step or pixel_step <= 0:
        return [], None

    value_intervals = [
        abs(known[i + 1][4] - known[i][4])
        for i in range(len(known) - 1)
        if known[i][4] is not None and known[i + 1][4] is not None
    ]
    angular_step = _median(value_intervals)
    if not angular_step or angular_step <= 0:
        angular_step = 1.0 / 60.0  # standard chart graticule interval fallback: one minute

    lat_values = [item[4] for item in lat]
    mean_lat = abs(sum(lat_values) / len(lat_values)) if lat_values else 0.0
    cosine = max(0.15, math.cos(math.radians(mean_lat)))

    # At equal angular intervals, longitude spacing contracts by cos(latitude).
    if missing_axis == "LAT":
        spacing, anchor, fixed_max = pixel_step / cosine, lat[0], height
    else:
        spacing, anchor, fixed_max = pixel_step * cosine, lon[0], width
    if spacing <= 0:
        return [], None

    anchor_value, hemisphere, slope, center = anchor[4], anchor[5], anchor[6], anchor[7]
    start, end = (0.0, width) if missing_axis == "LAT" else (0.0, height)
    calculated, outside = [], []
    for direction in (-1, 1):
        step = 1
        while step <= 6:  # en fazla +-6 aralik (sayfa disina cikinca dururuz)
            position = anchor[0] + direction * step * spacing
            # LAT: yukari (kucuk y) = kuzey (+); LONG: sola (kucuk x) = bati (-)
            sign = -direction if missing_axis == "LAT" else direction
            value = anchor_value + sign * step * angular_step
            caption = _format_coordinate(value, missing_axis, hemisphere)
            if 0.0 < position < fixed_max:
                calculated.append((position, start, end, caption, value, hemisphere, slope, center))
            else:
                outside.append((round(position, 1), caption))
                break
            step += 1
    step_kind = "full"
    if not calculated:
        # Tam aralikli hicbir cizgi sayfaya sigmiyor -> YARIM aralikli (ör. 39 01 00 -> 39 00 30 / 39 01 30)
        # cizgiler uretilir; ileride tutarli georef icin ikinci bir referans cizgisi saglar.
        step_kind = "half"
        for direction in (-1, 1):
            position = anchor[0] + direction * 0.5 * spacing
            sign = -direction if missing_axis == "LAT" else direction
            value = anchor_value + sign * 0.5 * angular_step
            if 0.0 < position < fixed_max:
                calculated.append((position, start, end, _format_coordinate(value, missing_axis, hemisphere),
                                   value, hemisphere, slope, center))
    calculated.sort(key=lambda item: item[0])
    return calculated, {
        "step": step_kind,
        "axis": missing_axis,
        "spacing_pt": spacing,
        "angular_step_deg": angular_step,
        "latitude_used": mean_lat,
        "derived_from": "LONG" if missing_axis == "LAT" else "LAT",
        "outside": outside,
    }


def detect_page_grid_candidates(page: pymupdf.Page, roi: pymupdf.Rect):
    """Stage 02: ROI-anchored LAT/LONG detection; never classify arbitrary page lines."""
    expanded = _expanded_roi(roi, page)
    labels = _coordinate_labels(page, expanded)
    horizontal = _merge_segments(
        _visible_segments(page, True, roi), True, roi,
        max_gap=max(18.0, roi.width * 0.07),
    )
    vertical = _merge_segments(
        _visible_segments(page, False, roi), False, roi,
        max_gap=max(18.0, roi.height * 0.07),
    )
    lat, lon = _match_grid_lines(horizontal, vertical, labels, roi)
    calculated, calculation = _calculated_complement(
        {"LAT": lat, "LONG": lon}, float(page.rect.width), float(page.rect.height), roi, labels
    )
    return {
        "LAT": lat,
        "LONG": lon,
        "CALCULATED": calculated,
        "labels": labels,
        "calculation": calculation,
        "roi": roi,
    }


def save_grid_diagnostic(source_pdf: Path, output_image: Path, roi_data: dict, annotate=None, detector=None):
    doc = pymupdf.open(source_pdf)
    try:
        page = doc[0]
        roi = pymupdf.Rect(
            float(roi_data["x0"]), float(roi_data["y0"]),
            float(roi_data["x1"]), float(roi_data["y1"]),
        )
        candidates = (detector or detect_page_grid_candidates)(page, roi)
        width, height = float(page.rect.width), float(page.rect.height)
        derotation = page.derotation_matrix

        def raw_point(x, y):
            return pymupdf.Point(x, y) * derotation

        def draw_line(p1, p2, **kwargs):
            # yari saydam: alttaki gercek cizgi/tick gorunsun diye
            kwargs.setdefault("stroke_opacity", LINE_OPACITY)
            page.draw_line(raw_point(*p1), raw_point(*p2), **kwargs)

        def insert_text(point, text, **kwargs):
            page.insert_text(raw_point(*point), text, **kwargs)

        def extend(item, axis):
            """Cizgiyi sayfa kenarlarina kadar uzat (egim dahil)."""
            fixed, _s, _e, _label, _v, _h, slope, center = item[:8]
            if axis == "LAT":  # y = fixed + slope*(x-center)
                return (0.0, fixed + slope * (0.0 - center)), (width, fixed + slope * (width - center))
            return (fixed + slope * (0.0 - center), 0.0), (fixed + slope * (height - center), height)

        def caption_at(item, axis, k=0):
            p1, p2 = extend(item, axis)
            # boylam basliklari birbirine yakinsa iki sira halinde (k cift/tek) dizilir
            return (5.0, max(10.0, p1[1] - 4.0))

        pending: list[dict] = []

        def upright_text(point, text, color, size=CAPTION_SIZE, boxed=False, frame=None):
            """Yatay yazi. boxed=True: beyaz dolgulu (istege bagli cerceveli) kutu icinde, cizgilerin onunde."""
            pending.append({"kind": "h", "point": point, "text": text, "color": color,
                            "size": size, "boxed": boxed, "frame": frame})

        def vertical_text(point, text, color, size=CAPTION_SIZE):
            """Dikey (alttan uste okunan) yazi: LONG cizgisine paralel; nokta = yazinin baslangic (alt) noktasi."""
            pending.append({"kind": "v", "point": point, "text": text, "color": color, "size": size})

        def flush_texts():
            def wrap(text, size, limit):
                words, lines_, cur = text.split(" "), [], ""
                for w in words:
                    trial = (cur + " " + w).strip()
                    if cur and pymupdf.get_text_length(trial, fontname="helv", fontsize=size) > limit:
                        lines_.append(cur)
                        cur = w
                    else:
                        cur = trial
                if cur:
                    lines_.append(cur)
                return lines_

            for item in pending:
                (x, y), text, color, size = item["point"], item["text"], item["color"], item["size"]
                if item["kind"] == "v":
                    page.insert_text(raw_point(x, y), text, fontsize=size, color=color,
                                     rotate=(page.rotation + 90) % 360, overlay=True, fill_opacity=CAPTION_OPACITY)
                    continue
                if not item["boxed"]:
                    page.insert_text(raw_point(x, y), text, fontsize=size, color=color,
                                     rotate=(page.rotation % 360), overlay=True, fill_opacity=CAPTION_OPACITY)
                    continue
                rows = wrap(text, size, width - 10.0)
                step = size + 3.0
                bottom_up = y > height * 0.5
                for k, row in enumerate(rows):
                    # alt notlarda satirlar yukari, ust notlarda asagi dizilir
                    ry = y - (len(rows) - 1 - k) * step if bottom_up else y + k * step
                    tw = pymupdf.get_text_length(row, fontname="helv", fontsize=size)
                    rx = min(max(x, 3.0), max(3.0, width - tw - 3.0))
                    box = pymupdf.Rect(raw_point(rx - 2.0, ry - 0.85 * size - 1.0), raw_point(rx + tw + 2.0, ry + 0.28 * size + 1.0))
                    box.normalize()
                    page.draw_rect(box, color=item["frame"], fill=(1, 1, 1), width=1.0, fill_opacity=0.92, overlay=True)
                    page.insert_text(raw_point(rx, ry), row, fontsize=size, color=color,
                                     rotate=(page.rotation % 360), overlay=True, fill_opacity=1.0)

        def long_caption(item, color):
            """LONG basligi: cizgiye paralel (dikey), sayfa ustunde cizginin soluna yazilir."""
            p1, p2 = extend(item, "LONG")
            y0 = 42.0
            x_at = p1[0] + (p2[0] - p1[0]) * (y0 / height)
            vertical_text((x_at - 2.0, y0), item[3], color)

        # Confirmed grid lines: red LAT, blue LONG. Each is extended to page edges.
        for axis, color in (("LAT", (1, 0, 0)), ("LONG", (0, 0.25, 1))):
            for k, item in enumerate(candidates[axis]):
                p1, p2 = extend(item, axis)
                draw_line(p1, p2, color=color, width=1.0, overlay=True)
                if axis == "LAT":
                    upright_text(caption_at(item, axis, k), item[3], color)
                else:
                    long_caption(item, color)

        # Calculated grid lines: green, with extrapolated DMS coordinate values.
        green = (0.1, 0.65, 0.1)
        for k, item in enumerate(candidates["CALCULATED"]):
            axis = candidates["calculation"]["axis"]
            p1, p2 = extend(item, axis)
            half = candidates["calculation"].get("step") == "half"
            draw_line(p1, p2, color=green, width=1.1, overlay=True, dashes="[5 3] 0" if half else None)
            if axis == "LAT":
                upright_text(caption_at(item, axis, k), item[3], green)
            else:
                long_caption(item, green)

        calc = candidates["calculation"]
        if calc is None:
            note = f"GRID LAT={len(candidates['LAT'])} LONG={len(candidates['LONG'])} | CALC: not needed/not possible"
        elif candidates["CALCULATED"]:
            kind = "half-step " if calc.get("step") == "half" else ""
            note = (f"GRID LAT={len(candidates['LAT'])} LONG={len(candidates['LONG'])} | "
                    f"CALC {calc['axis']}: {len(candidates['CALCULATED'])} {kind}line(s)")
        else:
            out = ", ".join(f"{pos:+.0f}pt" for pos, _cap in calc["outside"])
            note = (f"GRID LAT={len(candidates['LAT'])} LONG={len(candidates['LONG'])} | CALC {calc['axis']}: "
                    f"none fits the page (next lines at {out})")
        upright_text((6.0, 12.0), note, (0.55, 0.0, 0.55), size=NOTE_SIZE, boxed=True)   # ust not: buyuk, beyaz kutulu

        if annotate is not None:  # ek isaretler (ör. GeoPDF'de ARP noktasi); gorunen sayfa uzayinda cagrilir
            annotate(page, raw_point, draw_line, upright_text)
        flush_texts()

        output_image.parent.mkdir(parents=True, exist_ok=True)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
        pix.save(output_image)
        return {
            "LAT": len(candidates["LAT"]),
            "LONG": len(candidates["LONG"]),
            "CALCULATED": len(candidates["CALCULATED"]),
            "labels": len(candidates["labels"]),
            "calculation": candidates["calculation"],
            "lat_lines": [(round(i[0], 1), i[3]) for i in candidates["LAT"]],
            "long_lines": [(round(i[0], 1), i[3]) for i in candidates["LONG"]],
            "calculated_lines": [(round(i[0], 1), i[3]) for i in candidates["CALCULATED"]],
        }
    finally:
        doc.close()


def run_aerodrome_grid_diagnostics(input_dir: Path, output_dir: Path,
                                   charts: Iterable[object]):
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = input_dir / "roi_manifest.json"
    if not manifest_path.is_file():
        return []
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = []
    for chart in charts:
        if str(getattr(chart, "procedure", "")).strip().upper() != "AERODROME DIAGRAM":
            continue
        filename = str(getattr(chart, "filename", ""))
        source = input_dir / filename
        record = records.get(filename)
        roi_data = (record or {}).get("roi")
        if not source.is_file() or not roi_data:
            continue
        target = output_dir / f"{source.stem}_grid-diagnostic.png"
        counts = save_grid_diagnostic(source, target, roi_data)
        results.append((source.name, counts))
    return results