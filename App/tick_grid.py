from __future__ import annotations

import math
import re

import pymupdf

from aerodrome_grid_diagnostic import _calculated_complement, _format_coordinate
from flip_text import collect_text_lines as _collect_text_lines  # tek kaynak: orientation_turn'e bagimli degil
from flip_text import collect_text_words, font_report

# ---------------------------------------------------------------------------
# Tick tabanli grid tespiti (Approach / Radar Minimum Altitudes)
#
# Bu chartlarda grid CIZGISI yoktur; ROI (cerceve) kenarlarinda kisa tick isaretleri ve
# enlem/boylam degerleri vardir. Donme bir onceki adimda tamamlandigi icin sayfa kuzey-yukaridir:
#   * YATAY tick  -> LAT (enlem)   (sol/sag kenar)
#   * DIKEY tick  -> LONG (boylam) (ust/alt kenar)
# Yontem:
#   1. ROI kenarlarindaki kisa, tek parcali, kenara dik tum cizgiler "aday tick" olarak toplanir.
#   2. Koordinat etiketleri okunur. Desteklenen bicimler:
#        39° N | 40° 30' N | 40°16'00" N      (harfli)
#        40-20 | 32-30 | 35-10-30              (DD-MM[-SS], harfsiz; yarim kure N/E varsayilir,
#                                               sayfadaki ARP satirinda S/W varsa o kullanilir)
#   3. TICK IMZASI (cizgi kalinligi + boy) her yonelim icin (yatay / dikey) AYRI ve ETIKETLERE gore secilir:
#      etiketlerin yanina en cok etiketi dusuren, karsi kenarda esi olan grup gercek tick'tir.
#      (Tablo ayiricilari, profil cizgileri gibi diger kisa cizgiler boylece elenir; sayica cok olsalar da.)
#   4. Etiket <-> tick eslestirmesi mesafeye gore kucukten buyuge, her tick ve etiket tek kullanimliktir.
#   5. Tick'in karsi kenarinda da tick varsa cizgi iki tick'ten gecer (egimli meridyenler dahil),
#      yoksa egim 0 alinir.
#   6. Sonuc aerodrome grid ile AYNI veri yapisindadir; ek olarak teshis icin eslesmeyen etiketler
#      ve kullanilmayan tick'ler dondurulur.
# ---------------------------------------------------------------------------

_DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u00ad"   # tire cesitleri (font/kodlama farklari)
_DASH = f"[{re.escape(_DASHES)}]"

# Harfli bicimler:  39° N | 40° 30' N | 40°16'00" N
_HEM_RE = re.compile(
    r"(?<![\d.,])(\d{1,3})\s*[°º˚]\s*"
    r"(?:(\d{1,2}(?:[.,]\d+)?)\s*['′’]\s*"
    r"(?:(\d{1,2}(?:[.,]\d+)?)\s*(?:[\"″”]|['′’]{2}))?)?"
    r"\s*([NSEW])\b",
    re.IGNORECASE,
)
# Harfsiz tire bicimi: 40-20 | 32-30 | 35-10-30  (bir satirda birden fazla olabilir: "32-20 32-30")
_DASH_TOKEN_RE = re.compile(rf"(?<![\d{re.escape(_DASHES)}])(\d{{1,3}})\s*{_DASH}\s*(\d{{2}})(?:\s*{_DASH}\s*(\d{{2}}))?(?![\d{re.escape(_DASHES)}])")
# ARP satiri (yalniz yarim kure harfleri icin): 39° 56.99' N - 032° 41.78' E
_ARP_HEM_RE = re.compile(r"\d{1,2}\s*[°º˚]\s*\d{1,2}(?:[.,]\d+)?\s*['′’]?\s*([NS])\s*[-–]\s*"
                         r"\d{1,3}\s*[°º˚]\s*\d{1,2}(?:[.,]\d+)?\s*['′’]?\s*([EW])", re.IGNORECASE)

_TICK_MIN, _TICK_MAX = 3.0, 18.0
_EDGE_TOL = 2.5          # tick kenara dokunur/keser toleransi
_LABEL_EDGE_MAX = 45.0   # etiket merkezi ROI kenarina en fazla bu kadar uzak olabilir
_LABEL_TICK_TOL = 16.0   # etiket ile tick arasi (kenar boyunca)
_WIDTH_GAP = 0.06        # ayni imza: cizgi kalinligi farki
_MAX_TILT = math.tan(math.radians(6.0))


# ------------------------------------------------------------------ aday tick'ler
def _collect_tick_candidates(page: pymupdf.Page, roi: pymupdf.Rect) -> list[tuple[str, float, float, float]]:
    """[(kenar, kenar boyunca konum, boy, cizgi kalinligi)] -- imza filtresi YOK."""
    rm = page.rotation_matrix
    cand = []
    for drawing in page.get_drawings():
        items = drawing.get("items", ())
        if len(items) != 1 or items[0][0] != "l":
            continue
        a, b = items[0][1] * rm, items[0][2] * rm
        length = math.hypot(a.x - b.x, a.y - b.y)
        if not (_TICK_MIN <= length <= _TICK_MAX):
            continue
        width = float(drawing.get("width") or 0.0)
        if abs(a.y - b.y) <= 0.6:  # yatay -> sol/sag kenar
            y = (a.y + b.y) / 2
            if roi.y0 - 2 <= y <= roi.y1 + 2:
                lo, hi = min(a.x, b.x), max(a.x, b.x)
                if lo - _EDGE_TOL <= roi.x0 <= hi + _EDGE_TOL:   # tick kenara dokunur veya kenari keser
                    cand.append(("L", y, length, width))
                if lo - _EDGE_TOL <= roi.x1 <= hi + _EDGE_TOL:
                    cand.append(("R", y, length, width))
        elif abs(a.x - b.x) <= 0.6:  # dikey -> ust/alt kenar
            x = (a.x + b.x) / 2
            if roi.x0 - 2 <= x <= roi.x1 + 2:
                lo, hi = min(a.y, b.y), max(a.y, b.y)
                if lo - _EDGE_TOL <= roi.y0 <= hi + _EDGE_TOL:
                    cand.append(("T", x, length, width))
                if lo - _EDGE_TOL <= roi.y1 <= hi + _EDGE_TOL:
                    cand.append(("B", x, length, width))
    return cand


def _signature_groups(cands: list) -> list[list]:
    """Aday tick'leri imzaya (cizgi kalinligi ~ boy) gore gruplar. Yuvarlama yerine kalinlikta 'komsu fark' kullanilir."""
    groups: list[list] = []
    by_width = sorted(cands, key=lambda c: c[3])
    current: list = []
    for c in by_width:
        if current and c[3] - current[-1][3] > _WIDTH_GAP:
            groups.append(current)
            current = []
        current.append(c)
    if current:
        groups.append(current)
    out: list[list] = []
    for g in groups:  # ayni kalinlikta farkli boylar (kisa tick / uzun ayirici) ayrilir
        g = sorted(g, key=lambda c: c[2])
        cur: list = []
        for c in g:
            if cur and c[2] > 1.6 * cur[0][2]:
                out.append(cur)
                cur = []
            cur.append(c)
        if cur:
            out.append(cur)
    return out


def _select_ticks(cands: list, labels: list[dict], roi: pymupdf.Rect) -> dict[str, list[float]]:
    """Yatay ve dikey tick'ler icin imzayi ETIKETLERE gore sec (sayica cogunluk degil)."""
    opposite = {"L": "R", "R": "L", "T": "B", "B": "T"}
    edge_pos = {"L": roi.x0, "R": roi.x1, "T": roi.y0, "B": roi.y1}
    kept: list = []
    for edges, axis in ((("L", "R"), "LAT"), (("T", "B"), "LONG")):
        group_cands = [c for c in cands if c[0] in edges]
        if not group_cands:
            continue
        line_length = (roi.x1 - roi.x0) if axis == "LAT" else (roi.y1 - roi.y0)
        best = None
        for group in _signature_groups(group_cands):
            matched, gaps = set(), 0.0
            for i, lab in enumerate(labels):
                for edge in edges:
                    dist = abs((lab["x"] if axis == "LAT" else lab["y"]) - edge_pos[edge])
                    if dist > _LABEL_EDGE_MAX:
                        continue
                    along = lab["y"] if axis == "LAT" else lab["x"]
                    gap = min((abs(c[1] - along) for c in group if c[0] == edge), default=None)
                    if gap is not None and gap <= _LABEL_TICK_TOL:
                        matched.add(i)
                        gaps += gap
                        break
            partners = 0
            for c in group:
                if any(o[0] == opposite[c[0]] and abs(o[1] - c[1]) <= line_length * _MAX_TILT for o in group):
                    partners += 1
            score = (len(matched), partners, -gaps)
            if best is None or score > best[0]:
                best = (score, group)
        kept.extend(best[1] if best and best[0][0] > 0 else group_cands)
    raw = {"L": [], "R": [], "T": [], "B": []}
    for edge, pos, _length, _width in kept:
        raw[edge].append(pos)
    ticks = {}
    for edge, values in raw.items():
        unique: list[float] = []
        for v in sorted(values):
            if not unique or v - unique[-1] > 0.5:
                unique.append(v)
        ticks[edge] = unique
    return ticks


# ------------------------------------------------------------------ etiketler
def _page_hemispheres(page: pymupdf.Page) -> tuple[str, str]:
    """Harfsiz etiketler icin yarim kure: ARP satirindan (N/S, E/W); yoksa N ve E."""
    for line in _collect_text_lines(page, page.rect):
        m = _ARP_HEM_RE.search(line["text"])
        if m:
            return m.group(1).upper(), m.group(2).upper()
    return "N", "E"


def _label_entry(text, degrees, minutes, seconds, hemisphere, x, y):
    minutes_f = float((minutes or "0").replace(",", "."))
    seconds_f = float((seconds or "0").replace(",", "."))
    if minutes_f >= 60 or seconds_f >= 60:
        return None
    value = float(degrees) + minutes_f / 60.0 + seconds_f / 3600.0
    if value > 180.0 or (hemisphere in ("N", "S") and value > 90.0):
        return None
    return {"text": text, "hemisphere": hemisphere, "abs_value": value,
            "letter_axis": None if hemisphere is None else ("LAT" if hemisphere in "NS" else "LONG"),
            "x": x, "y": y}


def _parse_labels(page: pymupdf.Page, roi: pymupdf.Rect) -> list[dict]:
    margin = _LABEL_EDGE_MAX + 5.0
    area = pymupdf.Rect(roi.x0 - margin, roi.y0 - margin, roi.x1 + margin, roi.y1 + margin) & page.rect
    labels = []
    for line in _collect_text_lines(page, area):
        text = line["text"].strip()
        rect, (dx, dy) = line["rect"], line["dir"]
        cx, cy = (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2
        found = list(_HEM_RE.finditer(text))
        if len(found) == 1 and len(text) - (found[0].end() - found[0].start()) <= 3:
            m = found[0]
            entry = _label_entry(text, m.group(1), m.group(2), m.group(3), m.group(4).upper(), cx, cy)
            if entry:
                labels.append(entry)
            continue
        if found:
            continue
    # harfsiz tire bicimi (40-20, 32-30): KELIME duzeyinde, gercek konumla (birlesik satirlar ve etiket+baska metin dahil)
    for w in collect_text_words(page, area):
        m = _DASH_TOKEN_RE.fullmatch(w["text"])
        if not m:
            continue
        r = w["rect"]
        entry = _label_entry(w["text"], m.group(1), m.group(2), m.group(3), None, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
        if entry:
            labels.append(entry)
    return _filter_label_candidates(labels, roi)


def _filter_label_candidates(labels: list[dict], roi: pymupdf.Rect) -> list[dict]:
    """Koordinat olmayan 'DD-MM' benzeri metinleri (chart numarasi: 16-12, 6-16...) ele.
      1) Sayfada harfli etiketler (39° N, 38° E) varsa tire bicimi koordinat sayilmaz.
      2) Tire bicimi etiketler kenara yapisiktir (<= 30 pt); chart numarasi ROI'den uzakta durur.
      3) Ayni metin sayfanin iki ucunda (ust+alt) tekrar ediyorsa chart numarasidir."""
    def edge_distance(l):
        return min(abs(l["x"] - roi.x0), abs(l["x"] - roi.x1), abs(l["y"] - roi.y0), abs(l["y"] - roi.y1))
    # Bicim baskinligi YALNIZ kenara yakin etiketlerle olculur: IAF kutusu gibi ic bolgedeki harfli koordinatlar
    # (ör. "37° 33.59' N") tire bicimli gercek etiketleri silmemeli.
    hem_near = sum(1 for l in labels if l["hemisphere"] and edge_distance(l) <= _LABEL_EDGE_MAX)
    dash_near = sum(1 for l in labels if not l["hemisphere"] and edge_distance(l) <= 30.0)
    if hem_near >= 2 and hem_near >= dash_near:
        labels = [l for l in labels if l["hemisphere"]]
    labels = [l for l in labels if edge_distance(l) <= _LABEL_EDGE_MAX and (l["hemisphere"] or edge_distance(l) <= 30.0)]
    # Ayni sayisal etiket LAT ve LONG eksenlerinde birlikte bulunabilir.
    # Tekrar kontrolunu tum sayfa genelinde yapmak iki farkli eksenin etiketlerini
    # birbirine karistirip ikisini de siliyordu (or. 16-7 chart'indaki 38-30).
    # Once her etiketi geometrik konumuna gore eksenine ata; kose etiketlerinde
    # mevcut coklu-kanit tercihini kullan. Eksen belirsizse guvenli tarafta kal
    # ve etiketi tekrar filtresiyle silme.
    axis_preferences = _axis_preferences(labels, roi)
    by_text_axis: dict[tuple[str, str], list[dict]] = {}
    for index, label in enumerate(labels):
        axis = label.get("letter_axis")
        if axis not in ("LAT", "LONG"):
            feasible = set()
            if min(abs(label["x"] - roi.x0), abs(label["x"] - roi.x1)) <= _LABEL_EDGE_MAX:
                feasible.add("LAT")
            if min(abs(label["y"] - roi.y0), abs(label["y"] - roi.y1)) <= _LABEL_EDGE_MAX:
                feasible.add("LONG")
            if len(feasible) == 1:
                axis = next(iter(feasible))
            elif len(feasible) > 1:
                axis = axis_preferences.get(index)
        if axis in ("LAT", "LONG"):
            by_text_axis.setdefault((label["text"], axis), []).append(label)

    drop = set()
    for (_text, _axis), items in by_text_axis.items():
        if len(items) >= 2 and max(
            math.hypot(a["x"] - b["x"], a["y"] - b["y"])
            for a in items for b in items
        ) > 200.0:
            drop.update(id(item) for item in items)
    return [label for label in labels if id(label) not in drop]


def _axis_preferences(labels: list[dict], roi: pymupdf.Rect) -> dict[int, str]:
    """Koseye yakin (hem LAT hem LONG olabilecek) etiketlerin eksenini COKLU KANITLA coz:
      1) DEGER AILESI: konumu tek anlamli etiketlerden her eksenin medyan degerini bul; koseli etiket hangi
         eksenin degerine <= 1 derece yakin ve digerine uzaksa o eksendendir (32-00, 37-xx / 38-xx etiketleri arasinda).
      2) HIZALAMA: LONG etiketleri ayni satirda, LAT etiketleri ayni sutundadir (+-3.5 pt)."""
    def feasible(l):
        out = set()
        if min(abs(l["x"] - roi.x0), abs(l["x"] - roi.x1)) <= _LABEL_EDGE_MAX:
            out.add("LAT")
        if min(abs(l["y"] - roi.y0), abs(l["y"] - roi.y1)) <= _LABEL_EDGE_MAX:
            out.add("LONG")
        return out
    sure = {"LAT": [], "LONG": []}
    for l in labels:
        f = feasible(l)
        if len(f) == 1:
            sure[next(iter(f))].append(l)
    def median(vals):
        vals = sorted(vals)
        return vals[len(vals) // 2] if vals else None
    med_val = {ax: median([l["abs_value"] for l in sure[ax]]) for ax in sure}
    row_y = median([l["y"] for l in sure["LONG"]])
    col_x = median([l["x"] for l in sure["LAT"]])
    prefs: dict[int, str] = {}
    for i, l in enumerate(labels):
        if feasible(l) != {"LAT", "LONG"}:
            continue
        pick = None
        dist = {ax: (abs(l["abs_value"] - med_val[ax]) if med_val[ax] is not None else None) for ax in sure}
        near = [ax for ax in sure if dist[ax] is not None and dist[ax] <= 1.0]
        if len(near) == 1:
            pick = near[0]
        if pick is None and row_y is not None and col_x is not None:
            on_row, on_col = abs(l["y"] - row_y) <= 3.5, abs(l["x"] - col_x) <= 3.5
            if on_row and not on_col:
                pick = "LONG"
            elif on_col and not on_row:
                pick = "LAT"
        if pick:
            prefs[i] = pick
    return prefs


def _unparsed_near_ticks(page: pymupdf.Page, roi: pymupdf.Rect, ticks: dict[str, list[float]], labels: list[dict]) -> list[str]:
    """Tick'e en yakin, rakam iceren ama koordinat etiketi olarak OKUNAMAYAN kisa kelimeler (yakindan uzaga).
    Ham kodu cozulmus metinden farkliysa 'metin[ham=...]' yazilir (bozuk font cozumunun belirtisi: '!3700').
    Basarisizlik mesajina ve CSV'ye yazilir; boylece sorunun nedeni tek bakista gorulur."""
    margin = _LABEL_EDGE_MAX + 5.0
    area = pymupdf.Rect(roi.x0 - margin, roi.y0 - margin, roi.x1 + margin, roi.y1 + margin) & page.rect
    edge_pos = {"L": roi.x0, "R": roi.x1, "T": roi.y0, "B": roi.y1}
    parsed = {(l["text"], round(l["x"]), round(l["y"])) for l in labels}
    scored: list[tuple[float, str]] = []
    for w in collect_text_words(page, area):
        text, r = w["text"], w["rect"]
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if len(text) > 10 or not any(ch.isdigit() for ch in text) and not any(ord(ch) < 32 for ch in w["raw"]):
            continue
        if (text, round(cx), round(cy)) in parsed:
            continue
        best = None
        for e, tick_list in ticks.items():
            if abs((cx if e in ("L", "R") else cy) - edge_pos[e]) > _LABEL_EDGE_MAX:
                continue
            for tick in tick_list:
                gap = abs(tick - (cy if e in ("L", "R") else cx))
                if gap <= _LABEL_TICK_TOL and (best is None or gap < best):
                    best = gap
        if best is not None:
            shown = text if text == w["raw"] else f"{text}[ham={w['raw']!r}]"
            scored.append((best, shown))
    scored.sort()
    return [s for _g, s in scored[:10]]


def _nearest(values: list[float], target: float, tolerance: float):
    best = None
    for v in values:
        d = abs(v - target)
        if d <= tolerance and (best is None or d < best[0]):
            best = (d, v)
    return best  # (mesafe, deger) | None


# ------------------------------------------------------------------ ana islev
def _reconcile_values(rows: list[dict], axis: str) -> list[str]:
    """Esit aralikli tick dizisinde (grid araliklari esittir) etiket degerleri de aritmetik dizi olmalidir.
    Bir etiket (ör. 37-30 yerine 37-40 yazilmis) dizinin cogunluguyla celisiyorsa beklenen degerle duzeltilir.
    Aralik esit degilse veya cogunluk yoksa DOKUNULMAZ (sonradan artik/RMS kontrolu kontrole dusurur)."""
    n = len(rows)
    if n < 3:
        return []
    pos = [r["item"][0] for r in rows]
    gaps = [pos[i + 1] - pos[i] for i in range(n - 1)]
    median_gap = sorted(gaps)[len(gaps) // 2]
    if median_gap <= 0 or any(abs(g - median_gap) > 0.10 * median_gap for g in gaps):
        return []
    sign = -1.0 if axis == "LAT" else 1.0       # LAT: asagi inildikce azalir; LONG: saga gidildikce artar
    vals = [r["item"][4] for r in rows]
    steps = [round(sign * (vals[i + 1] - vals[i]), 6) for i in range(n - 1)]
    good = [s for s in steps if s > 1e-6]
    if not good:
        return []
    step = max(set(good), key=lambda s: (good.count(s), -s))
    best = None
    for j in range(n):
        agree = sum(1 for i in range(n) if abs(vals[i] - (vals[j] + sign * (i - j) * step)) < 1e-4)
        if best is None or agree > best[0]:
            best = (agree, j)
    agree, j = best
    wrong = n - agree
    if agree < max(2, n // 2 + 1) or wrong == 0 or wrong > max(1, n // 3):
        return []
    notes = []
    for i, r in enumerate(rows):
        expected = vals[j] + sign * (i - j) * step
        if abs(vals[i] - expected) < 1e-4:
            continue
        a, start, end, caption, value, hem, slope, center = r["item"]
        new_caption = _format_coordinate(expected, axis, hem)
        r["item"] = (a, start, end, new_caption, expected, hem, slope, center)
        label = r.get("label") or {}
        r["correction"] = {
            "axis": axis, "old_text": caption, "new_text": new_caption,
            "x": label.get("x"), "y": label.get("y"),
            "old_value": vals[i], "new_value": expected,
        }
        notes.append(f"{axis} etiketi duzeltildi: {caption} -> {new_caption} (tick araliklari esit, dizi {step * 60:.0f}' adimli)")
    return notes


def detect_tick_grid_candidates(page: pymupdf.Page, roi: pymupdf.Rect) -> dict:
    labels = _parse_labels(page, roi)
    cands = _collect_tick_candidates(page, roi)
    ticks = _select_ticks(cands, labels, roi)
    lat_hem, lon_hem = _page_hemispheres(page)
    center_x, center_y = (roi.x0 + roi.x1) / 2, (roi.y0 + roi.y1) / 2
    edge_pos = {"L": roi.x0, "R": roi.x1, "T": roi.y0, "B": roi.y1}
    opposite = {"L": "R", "R": "L", "T": "B", "B": "T"}

    prefs = _axis_preferences(labels, roi)

    # --- aday uret: (maliyet, etiket, eksen, kenar, tick) ---
    candidates = []
    for i, lab in enumerate(labels):
        edge_dist = {"L": abs(lab["x"] - roi.x0), "R": abs(lab["x"] - roi.x1),
                     "T": abs(lab["y"] - roi.y0), "B": abs(lab["y"] - roi.y1)}
        for edge, dist in edge_dist.items():
            if dist > _LABEL_EDGE_MAX:
                continue
            axis = "LAT" if edge in ("L", "R") else "LONG"
            along = lab["y"] if axis == "LAT" else lab["x"]
            # harfli etiket harfi ile celisen eksende (ters basilmis chart) hafif ceza ile yine aday olur;
            # yatay tick = LAT, dikey tick = LONG kurali konuma gore belirler
            penalty = 5.0 if (lab["letter_axis"] and lab["letter_axis"] != axis) else 0.0
            if prefs.get(i) and prefs[i] != axis:
                penalty += 20.0   # koseli etiketin ailesi/hizasi bu ekseni gostermiyor
            line_length = (roi.x1 - roi.x0) if axis == "LAT" else (roi.y1 - roi.y0)
            for tick in ticks[edge]:
                gap = abs(tick - along)
                if gap <= _LABEL_TICK_TOL:
                    # iki kenarli chartta gercek tick'in karsi kenarda da es tick'i vardir; esi olmayan adaylar cezalandirilir
                    lonely = bool(ticks[opposite[edge]]) and not _nearest(ticks[opposite[edge]], tick, line_length * _MAX_TILT)
                    candidates.append((gap + 0.02 * dist + penalty + (4.0 if lonely else 0.0), i, axis, edge, tick))

    # --- acgozlu atama: en kucuk maliyet once; etiket ve tick tek kullanimlik ---
    used_labels: set[int] = set()
    used_ticks: set[tuple[str, float]] = set()
    assigned = []
    for cost, i, axis, edge, tick in sorted(candidates):
        if i in used_labels or (edge, tick) in used_ticks:
            continue
        used_labels.add(i)
        used_ticks.add((edge, tick))
        assigned.append((cost, i, axis, edge, tick))

    raw_lines: dict[str, list[dict]] = {"LAT": [], "LONG": []}
    lines = {"LAT": {}, "LONG": {}}
    tick_points: list[tuple[float, float]] = []
    # karsi kenar tick'i yalniz BIR cizgiye ait olabilir: en yakin olan kazanir
    opp_claim: dict[tuple[str, float], tuple[float, int]] = {}
    for cost, i, axis, edge, tick in assigned:
        line_length = (roi.x1 - roi.x0) if axis == "LAT" else (roi.y1 - roi.y0)
        found = _nearest(ticks[opposite[edge]], tick, line_length * _MAX_TILT)
        if found:
            key = (opposite[edge], found[1])
            if key not in opp_claim or found[0] < opp_claim[key][0]:
                opp_claim[key] = (found[0], i)
    for cost, i, axis, edge, tick in assigned:
        lab = labels[i]
        horizontal = axis == "LAT"
        opp_edge = opposite[edge]
        line_length = (roi.x1 - roi.x0) if horizontal else (roi.y1 - roi.y0)
        opp = _nearest(ticks[opp_edge], tick, line_length * _MAX_TILT)
        if opp and opp_claim.get((opp_edge, opp[1]), (0, i))[1] != i:
            opp = None  # bu karsi tick baska bir cizgiye daha yakin -> bu cizgi tek kenarli kalir
        slope = 0.0
        points = [(edge_pos[edge], tick)]
        if opp:
            t1, v1 = edge_pos[edge], tick
            t2, v2 = edge_pos[opp_edge], opp[1]
            slope = (v2 - v1) / (t2 - t1) if t2 != t1 else 0.0
            if abs(slope) > _MAX_TILT:
                opp, slope = None, 0.0
            else:
                points.append((edge_pos[opp_edge], opp[1]))
        center = center_x if horizontal else center_y
        a = tick + slope * (center - edge_pos[edge])
        hem = lab["hemisphere"]
        expected = ("N", "S") if axis == "LAT" else ("E", "W")
        if hem not in expected:  # harfsiz etiket veya ters basilmis harf
            hem = lat_hem if axis == "LAT" else lon_hem
            if hem not in expected:
                hem = expected[0]
        value = lab["abs_value"] if hem in ("N", "E") else -lab["abs_value"]
        caption = _format_coordinate(value, axis, hem)
        start, end = ((roi.x0, roi.x1) if horizontal else (roi.y0, roi.y1))
        item = (a, start, end, caption, value, hem, slope, center)
        raw_lines[axis].append({"cost": cost, "item": item, "points": points, "label": lab,
                                "mode": "two-edge" if opp else "single-edge"})

    corrections: list[str] = []
    correction_details: list[dict] = []
    for axis in ("LAT", "LONG"):
        rows = sorted(raw_lines[axis], key=lambda r: r["item"][0])
        corrections.extend(_reconcile_values(rows, axis))
        correction_details.extend(r["correction"] for r in rows if r.get("correction"))
        for r in rows:  # ayni degerli (duzeltme sonrasi hala cakisan) satirlardan en dusuk maliyetli kalir
            key = round(r["item"][4], 6)
            old = lines[axis].get(key)
            if old is None or r["cost"] < old[0]:
                lines[axis][key] = (r["cost"], r["item"], r["points"], r["mode"])

    lat = sorted((v[1] for v in lines["LAT"].values()), key=lambda it: it[0])
    lon = sorted((v[1] for v in lines["LONG"].values()), key=lambda it: it[0])
    for axis in ("LAT", "LONG"):
        for _c, _item, pts, _mode in lines[axis].values():
            tick_points.extend((p[0], p[1]) if axis == "LAT" else (p[1], p[0]) for p in pts)

    # teshis: kullanilmayan tick'ler ve eslesmeyen etiketler
    unused_ticks = []
    for edge, values in ticks.items():
        for v in values:
            if (edge, v) in used_ticks:
                continue
            claimed = any(k == (edge, v) for k in opp_claim)
            if not claimed:
                unused_ticks.append((edge_pos[edge], v) if edge in ("L", "R") else (v, edge_pos[edge]))
    unmatched_labels = [(lab["text"], lab["x"], lab["y"]) for i, lab in enumerate(labels)
                        if i not in used_labels
                        and min(abs(lab["x"] - roi.x0), abs(lab["x"] - roi.x1),
                                abs(lab["y"] - roi.y0), abs(lab["y"] - roi.y1)) <= 24.0]  # gercek etiketler kenara yakindir (chart no gibi metinler hesaba katilmaz)

    calculated, calculation = _calculated_complement(
        {"LAT": lat, "LONG": lon}, float(page.rect.width), float(page.rect.height), roi, labels)
    modes = {m for ax in ("LAT", "LONG") for _c, _i, _p, m in lines[ax].values()}
    return {
        "LAT": lat, "LONG": lon, "CALCULATED": calculated, "labels": labels,
        "calculation": calculation, "roi": roi,
        "method": "ticks", "tick_points": tick_points,
        "unused_ticks": unused_ticks, "unmatched_labels": unmatched_labels, "label_corrections": corrections,
        "label_corrections_detail": correction_details,
        "unparsed_near_ticks": _unparsed_near_ticks(page, roi, ticks, labels),
        "font_risks": [r["font"] for r in font_report(page) if r["risk"]],
        "tick_mode": "two-edge" if modes == {"two-edge"} else ("/".join(sorted(modes)) if modes else ""),
        "ticks_found": {k: len(v) for k, v in ticks.items()},
    }