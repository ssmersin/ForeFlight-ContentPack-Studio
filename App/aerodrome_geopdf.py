from __future__ import annotations

import csv
import json
import math
import re
import shutil
from pathlib import Path
from typing import Iterable

import numpy as np
import pymupdf

# Grid tespiti / hesaplanan (calculated) cizgiler ayni modulden gelir.
from aerodrome_grid_diagnostic import detect_page_grid_candidates, save_grid_diagnostic
from tick_grid import detect_tick_grid_candidates
from flip_text import collect_text_lines as _collect_text_lines  # tek kaynak: orientation_turn'e bagimli degil

# ---------------------------------------------------------------------------
# Aerodrome Diagram -> GeoPDF (ISO 32000 /VP + /Measure /GEO, WGS84)
#
#   1. Stage-2 ciktisindaki sayfada LAT/LONG grid cizgileri bulunur
#      (bulunanlar + hesaplanan tam/yarim aralikli cizgiler).
#   2. Her LAT x LONG kesisimi bir kontrol noktasidir: sayfa (x, y) -> (lon, lat).
#   3. En kucuk kareler ile afin donusum uydurulur; artiklar metre cinsinden raporlanir.
#   4. Sayfanin 4 kosesinin (tum sayfa) enlem/boylami hesaplanir ve GeoPDF olarak yazilir.
#
# Sayfada /Rotate varsa icerik, gorunen yonu bozulmadan yeni bir 0° sayfaya islenir
# (vektor + metin korunur): boylece georef BBox'i ile gorunum arasinda donus belirsizligi kalmaz.
# ---------------------------------------------------------------------------

WGS84_WKT = (
    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,'
    'AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],'
    'PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
    'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]]'
)

_M_PER_DEG_LAT = 111_132.92
MAX_RMS_PT = 3.0  # afin uydurma artigi bundan buyukse sayfa kontrol klasorune gider


class GeoreferenceError(RuntimeError):
    pass


# ------------------------------------------------------------------ hesap
def _intersection(lat_line, lon_line):
    """Yatay-benzeri LAT cizgisi (y = a + b(x-c)) ile dikey-benzeri LONG cizgisi (x = a + b(y-c)) kesisimi."""
    aL, bL, cL = lat_line[0], lat_line[6], lat_line[7]
    aM, bM, cM = lon_line[0], lon_line[6], lon_line[7]
    den = 1.0 - bL * bM
    if abs(den) < 1e-9:
        return None
    y = (aL + bL * (aM - bM * cM - cL)) / den
    x = aM + bM * (y - cM)
    return x, y


def collect_control_points(candidates: dict):
    """Bulunan + hesaplanan cizgilerden LAT x LONG kesisim noktalari: [(x, y, lat, lon), ...]."""
    lat_lines = list(candidates["LAT"])
    lon_lines = list(candidates["LONG"])
    calc = candidates.get("calculation")
    if calc and candidates["CALCULATED"]:
        (lat_lines if calc["axis"] == "LAT" else lon_lines).extend(candidates["CALCULATED"])
    points = []
    for lat in lat_lines:
        for lon in lon_lines:
            xy = _intersection(lat, lon)
            if xy is not None:
                points.append((xy[0], xy[1], float(lat[4]), float(lon[4])))
    return points, len(lat_lines), len(lon_lines)


def fit_affine(points):
    """(x, y) -> (lon, lat) afin uydurma. Dondurur: katsayilar + artik istatistikleri (metre)."""
    if len(points) < 3:
        raise GeoreferenceError(f"kontrol noktasi yetersiz ({len(points)})")
    pts = np.asarray(points, dtype=float)
    A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
    if np.linalg.matrix_rank(A) < 3:
        raise GeoreferenceError("kontrol noktalari dogrusal (tek eksenli cizgi)")
    lat, lon = pts[:, 2], pts[:, 3]
    lon_coef, *_ = np.linalg.lstsq(A, lon, rcond=None)
    lat_coef, *_ = np.linalg.lstsq(A, lat, rcond=None)
    # Yon kontrolu: boylam saga dogru artar, enlem yukari (kucuk y) dogru artar.
    # (Egik gridlerde bile bu iki isaret korunur.)
    if lon_coef[0] <= 0 or lat_coef[1] >= 0:
        raise GeoreferenceError("grid yonu tutarsiz (sayfa kuzey-yukari degil veya etiket hatali)")
    dlon = A @ lon_coef - lon
    dlat = A @ lat_coef - lat
    cos_lat = math.cos(math.radians(float(np.mean(lat))))
    err_m = np.hypot(dlat * _M_PER_DEG_LAT, dlon * _M_PER_DEG_LAT * cos_lat)
    # olcek: bir sayfa noktasi kac metre
    m_per_pt_x = math.hypot(lon_coef[0] * _M_PER_DEG_LAT * cos_lat, lat_coef[0] * _M_PER_DEG_LAT)
    m_per_pt_y = math.hypot(lon_coef[1] * _M_PER_DEG_LAT * cos_lat, lat_coef[1] * _M_PER_DEG_LAT)
    mean_scale = (m_per_pt_x + m_per_pt_y) / 2.0
    bilinear_rms_pt = None
    if len(points) >= 5:  # yelpaze (yakinsayan meridyen) tipi grid: cift dogrusal model afin degilligi gosterir
        B = np.column_stack([np.ones(len(pts)), pts[:, 0], pts[:, 1], pts[:, 0] * pts[:, 1]])
        bl, *_ = np.linalg.lstsq(B, lat, rcond=None)
        bo, *_ = np.linalg.lstsq(B, lon, rcond=None)
        e = np.hypot((B @ bl - lat) * _M_PER_DEG_LAT, (B @ bo - lon) * _M_PER_DEG_LAT * cos_lat)
        bilinear_rms_pt = float(np.sqrt(np.mean(e ** 2))) / mean_scale
    return {
        "bilinear_rms_pt": bilinear_rms_pt,
        "lon_coef": lon_coef, "lat_coef": lat_coef,
        "rms_m": float(np.sqrt(np.mean(err_m ** 2))), "max_m": float(err_m.max()),
        "rms_pt": float(np.sqrt(np.mean(err_m ** 2))) / mean_scale, "max_pt": float(err_m.max()) / mean_scale,
        "n_points": len(points), "m_per_pt_x": m_per_pt_x, "m_per_pt_y": m_per_pt_y,
    }


def _xy_to_lonlat(fit, x: float, y: float):
    lon = fit["lon_coef"][0] * x + fit["lon_coef"][1] * y + fit["lon_coef"][2]
    lat = fit["lat_coef"][0] * x + fit["lat_coef"][1] * y + fit["lat_coef"][2]
    return lon, lat


# ------------------------------------------------------------------ ARP dogrulamasi
_ARP_RE = re.compile(
    r"(\d{1,2})\s*[°º˚]\s*(\d{1,2}(?:[.,]\d+)?)\s*['′’]?\s*([NS])\s*[-–]\s*"
    r"(\d{1,3})\s*[°º˚]\s*(\d{1,2}(?:[.,]\d+)?)\s*['′’]?\s*([EW])", re.I)


def _lonlat_to_xy(fit, lon: float, lat: float):
    """Afin donusumun tersi: (lon, lat) -> sayfa (x, y)."""
    m = np.array([[fit["lon_coef"][0], fit["lon_coef"][1]], [fit["lat_coef"][0], fit["lat_coef"][1]]])
    rhs = np.array([lon - fit["lon_coef"][2], lat - fit["lat_coef"][2]])
    x, y = np.linalg.solve(m, rhs)
    return float(x), float(y)


ARP_WARN_KM = 25.0  # ARP, grid'e gore ROI'den bundan uzaktaysa UYARI (georef yine uretilir)


def _small_symbol_candidates(page: pymupdf.Page, roi: pymupdf.Rect) -> list[tuple[float, float]]:
    """Aerodrome Diagram icin koordinattan bagimsiz kucuk vektor sembol adaylari."""
    found = []
    matrix = page.rotation_matrix
    for drawing in page.get_drawings():
        rect = pymupdf.Rect(drawing["rect"]) * matrix
        rect.normalize()
        if not (5.0 <= rect.width <= 18.0 and 5.0 <= rect.height <= 18.0):
            continue
        if abs(rect.width - rect.height) > 4.0 or len(drawing.get("items", ())) < 2:
            continue
        center = ((rect.x0 + rect.x1) / 2.0, (rect.y0 + rect.y1) / 2.0)
        if roi.contains(pymupdf.Point(*center)):
            if not any(math.hypot(center[0]-p[0], center[1]-p[1]) < 2.0 for p in found):
                found.append(center)
    return found


def _rma_ring_center(page: pymupdf.Page, roi: pymupdf.Rect) -> dict:
    """RMA mesafe halkalarinin ortak geometrik merkezini arar; tek daireyi merkez kaniti saymaz."""
    groups: list[dict] = []
    matrix = page.rotation_matrix
    for drawing in page.get_drawings():
        rect = pymupdf.Rect(drawing["rect"]) * matrix
        rect.normalize()
        if rect.width < 20.0 or rect.height < 20.0 or rect.width > roi.width * 0.9 or rect.height > roi.height * 0.9:
            continue
        if abs(rect.width - rect.height) > max(2.5, max(rect.width, rect.height) * 0.025):
            continue
        cx, cy = (rect.x0 + rect.x1) / 2.0, (rect.y0 + rect.y1) / 2.0
        if not roi.contains(pymupdf.Point(cx, cy)):
            continue
        radius = (rect.width + rect.height) / 4.0
        group = next((g for g in groups if math.hypot(cx-g["x"], cy-g["y"]) <= 2.5), None)
        if group is None:
            groups.append({"x": cx, "y": cy, "radii": [radius]})
        else:
            group["radii"].append(radius)
    valid = [g for g in groups if len({round(r, 1) for r in g["radii"]}) >= 2]
    if len(valid) == 1:
        g = valid[0]
        return {"status": "FOUND", "xy": (g["x"], g["y"]), "ring_count": len(g["radii"]), "candidates": valid}
    return {"status": "AMBIGUOUS" if valid else "NOT_FOUND", "xy": None,
            "ring_count": 0, "candidates": valid}


def arp_check(page: pymupdf.Page, fit: dict, roi: pymupdf.Rect, symbol: bool = True) -> dict | None:
    """Aerodrome Diagram ARP koordinatini, simgeden BAGIMSIZ olarak karsilastirir."""
    parsed = None
    for line in _collect_text_lines(page, page.rect):
        m = _ARP_RE.search(line["text"])
        if not m:
            continue
        lat = float(m.group(1)) + float(m.group(2).replace(",", ".")) / 60.0
        lon = float(m.group(4)) + float(m.group(5).replace(",", ".")) / 60.0
        if m.group(3).upper() == "S": lat = -lat
        if m.group(6).upper() == "W": lon = -lon
        px, py = _lonlat_to_xy(fit, lon, lat)
        mean_scale = (fit["m_per_pt_x"] + fit["m_per_pt_y"]) / 2.0
        dx = max(roi.x0-px, 0.0, px-roi.x1)
        dy = max(roi.y0-py, 0.0, py-roi.y1)
        outside_km = math.hypot(dx, dy) * mean_scale / 1000.0
        parsed = {"arp_text": m.group(0).strip(), "arp_xy": (px, py), "outside_km": outside_km,
                  "in_roi": outside_km == 0.0, "offset_pt": None, "offset_m": None,
                  "symbol_xy": None, "symbol_candidates": [], "note": ""}
        break
    if not symbol:
        return parsed
    candidates = _small_symbol_candidates(page, roi)
    if parsed is None:
        parsed = {"arp_text": "", "arp_xy": None, "outside_km": None, "in_roi": None,
                  "offset_pt": None, "offset_m": None, "symbol_xy": None, "note": ""}
    parsed["symbol_candidates"] = candidates
    if len(candidates) == 1:
        parsed["symbol_xy"] = candidates[0]
        if parsed["arp_xy"] is not None:
            parsed["offset_pt"] = math.hypot(candidates[0][0]-parsed["arp_xy"][0],
                                             candidates[0][1]-parsed["arp_xy"][1])
            parsed["offset_m"] = parsed["offset_pt"] * (fit["m_per_pt_x"]+fit["m_per_pt_y"])/2.0
        parsed["note"] = "Tek ARP simge adayi bulundu"
    elif not candidates:
        parsed["note"] = "ARP simgesi bulunamadi"
    else:
        parsed["note"] = f"ARP simgesi belirsiz: {len(candidates)} aday"
    return parsed

# ------------------------------------------------------------------ PDF yazimi
def _fmt(value: float) -> str:
    return f"{value:.10f}".rstrip("0").rstrip(".") or "0"


def _bake_rotation(src_doc: pymupdf.Document) -> pymupdf.Document:
    """/Rotate'i icerige isler: gorunum ayni, sayfa 0°.
    show_pdf_page kaynak /Rotate'ini uygulamaz; bu yuzden kaynak sayfa bellekte 0°'ye alinip
    icerik -R° (saat yonunun tersi) dondurulerek gorunen boyutlu yeni sayfaya yerlestirilir."""
    src_page = src_doc[0]
    rotation = src_page.rotation % 360
    width, height = float(src_page.rect.width), float(src_page.rect.height)  # gorunen boyut
    src_page.set_rotation(0)  # yalniz bellekte; kaynak dosya degismez
    out = pymupdf.open()
    page = out.new_page(width=width, height=height)
    page.show_pdf_page(page.rect, src_doc, 0, rotate=-rotation)
    return out


def _draw_geopdf_correction_notes(page: pymupdf.Page, source_page: pymupdf.Page,
                                   roi: pymupdf.Rect, fit: dict, arp: dict | None,
                                   candidates: dict, method: str, reference: dict | None = None) -> dict:
    """Write verified corrections on the deliverable GeoPDF only; diagnostics remain untouched."""
    ink = (0.55, 0.0, 0.65)
    written = {"arp_correction": None, "tick_corrections": 0}
    page_rect = page.rect

    def note_box(text: str, anchor: tuple[float, float], preferred: tuple[float, float]):
        # Small white-backed note with a leader; keep the original chart text unobscured.
        size = 6.2
        width = min(max(pymupdf.get_text_length(text, fontname="helv", fontsize=size) + 7.0, 72.0),
                    max(72.0, page_rect.width * 0.34))
        height = 17.0
        x = min(max(preferred[0], 3.0), max(3.0, page_rect.width - width - 3.0))
        y = min(max(preferred[1], 3.0), max(3.0, page_rect.height - height - 3.0))
        box = pymupdf.Rect(x, y, x + width, y + height)
        # Move away from the source label if the preferred box would cover it.
        for _ in range(5):
            if not box.contains(pymupdf.Point(*anchor)):
                break
            y = min(page_rect.height - height - 3.0, y + height + 3.0)
            box = pymupdf.Rect(x, y, x + width, y + height)
        page.draw_line(anchor, (box.x0 if anchor[0] < box.x0 else box.x1,
                                min(max(anchor[1], box.y0), box.y1)),
                       color=ink, width=0.55, overlay=True)
        # Transparent annotation: never mask the chart's original coordinate text.
        page.draw_rect(box, color=ink, fill=None, width=0.45, overlay=True)
        page.insert_text((box.x0 + 3.0, box.y0 + 11.5), text, fontsize=size, fontname="helv",
                         color=ink, overlay=True)

    # ARP/reference note is written only when an independent chart symbol was located.
    if method == "lines" and arp and arp.get("symbol_xy") and (arp.get("offset_pt") or 0.0) > 10.0:
        sx, sy = arp["symbol_xy"]
        corrected_lon, corrected_lat = _xy_to_lonlat(fit, sx, sy)
        original = arp.get("arp_text", "")
        if abs(corrected_lat) <= 90 and abs(corrected_lon) <= 180:
            lines = _collect_text_lines(source_page, source_page.rect)
            match = next((ln for ln in lines if original and original in ln["text"]), None)
            if match:
                r = match["rect"]
                anchor = ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
                # Aerodrome Diagram ARP field is in the upper chart band; place note immediately
                # beside/below that field, not beside the plotted symbol.
                note_box(f"ARP DUZELTME: {_format_geo_coordinate(corrected_lat, corrected_lon)}",
                         anchor, (r.x1 + 5.0, r.y0 + 2.0))
                written["arp_correction"] = _format_geo_coordinate(corrected_lat, corrected_lon)

    # RMA: compare the printed center coordinate with the independently detected ring center.
    if method == "ticks" and reference and reference.get("status") == "FOUND" and reference.get("xy") and arp and arp.get("arp_xy"):
        sx, sy = reference["xy"]
        px, py = arp["arp_xy"]
        offset = math.hypot(sx-px, sy-py)
        if offset > 10.0:
            corrected_lon, corrected_lat = _xy_to_lonlat(fit, sx, sy)
            original = arp.get("arp_text", "")
            lines = _collect_text_lines(source_page, source_page.rect)
            match = next((ln for ln in lines if original and original in ln["text"]), None)
            if match and abs(corrected_lat) <= 90 and abs(corrected_lon) <= 180:
                r = match["rect"]
                anchor = ((r.x0+r.x1)/2, (r.y0+r.y1)/2)
                corrected = _format_geo_coordinate(corrected_lat, corrected_lon)
                note_box(f"RMA MERKEZ DUZELTME: {corrected}", anchor, (r.x1+5.0, r.y0+2.0))
                written["arp_correction"] = corrected

    # Tick labels: retain the original printed value and put the corrected value beside it.
    for item in candidates.get("label_corrections_detail", ()):
        x, y = item.get("x"), item.get("y")
        if x is None or y is None:
            continue
        axis = item.get("axis", "")
        text = f"{axis} DUZELTME: {item['new_text']}"
        # Use the nearest page margin, with a leader back to the printed label.
        if x < page_rect.width * 0.5:
            preferred = (max(3.0, x + 12.0), max(3.0, y - 9.0))
        elif x > page_rect.width * 0.5:
            preferred = (max(3.0, x - 105.0), max(3.0, y - 9.0))
        elif y < page_rect.height * 0.5:
            preferred = (x + 8.0, y + 8.0)
        else:
            preferred = (x + 8.0, y - 22.0)
        note_box(text, (x, y), preferred)
        written["tick_corrections"] += 1
    return written


def _format_geo_coordinate(lat: float, lon: float) -> str:
    def one(value: float, positive: str, negative: str) -> str:
        absolute = abs(value)
        degrees = int(absolute)
        minutes = (absolute - degrees) * 60.0
        return f"{degrees:02d} {minutes:05.2f}' {positive if value >= 0 else negative}"
    return f"{one(lat, 'N', 'S')} / {one(lon, 'E', 'W')}"


def write_geopdf(src_pdf: Path, dst_pdf: Path, fit: dict,
                 annotation_data: dict | None = None) -> dict:
    src = pymupdf.open(src_pdf)
    try:
        page0 = src[0]
        doc = src
        if page0.rotation % 360 != 0 or tuple(page0.mediabox) != tuple(page0.cropbox):
            doc = _bake_rotation(src)
        page = doc[0]
        width, height = float(page.rect.width), float(page.rect.height)

        # PDF kullanici uzayi: orijin sol-alt, y yukari. Gorunen (x, y_asagi) = (px, height - py).
        corners_pdf = [(0.0, 0.0), (0.0, height), (width, height), (width, 0.0)]  # LL, UL, UR, LR
        gpts, lpts = [], []
        corner_lonlat = []
        for px, py in corners_pdf:
            lon, lat = _xy_to_lonlat(fit, px, height - py)
            gpts.extend((lat, lon))  # ISO 32000: enlem, boylam sirasi
            lpts.extend((px / width, py / height))
            corner_lonlat.append((lat, lon))

        measure = doc.get_new_xref()
        doc.update_object(
            measure,
            "<< /Type /Measure /Subtype /GEO "
            f"/Bounds [0 0 0 1 1 1 1 0] "
            f"/GPTS [{' '.join(_fmt(v) for v in gpts)}] "
            f"/LPTS [{' '.join(_fmt(v) for v in lpts)}] "
            f"/GCS << /Type /GEOGCS /WKT ({WGS84_WKT}) /EPSG 4326 >> "
            f"/DCS << /Type /GEOGCS /WKT ({WGS84_WKT}) /EPSG 4326 >> >>",
        )
        viewport = doc.get_new_xref()
        doc.update_object(
            viewport,
            f"<< /Type /Viewport /BBox [0 0 {_fmt(width)} {_fmt(height)}] /Name (Map) /Measure {measure} 0 R >>",
        )
        doc.xref_set_key(page.xref, "VP", f"[{viewport} 0 R]")

        dst_pdf.parent.mkdir(parents=True, exist_ok=True)
        annotation_result = {"arp_correction_notes": "", "tick_corrections_written": 0}
        if annotation_data:
            annotation_result = _draw_geopdf_correction_notes(
                page, annotation_data["source_page"], annotation_data["roi"], fit,
                annotation_data.get("arp"), annotation_data.get("candidates", {}),
                annotation_data.get("method", ""), annotation_data.get("reference"),
            )
        doc.save(str(dst_pdf), garbage=4, deflate=True, clean=True)
        return {"corners_lat_lon": corner_lonlat, "page_w": width, "page_h": height,
                "arp_correction_notes": annotation_result.get("arp_correction") or "",
                "tick_corrections_written": annotation_result.get("tick_corrections", 0)}
    finally:
        if "doc" in locals() and doc is not src:
            doc.close()
        src.close()


# ------------------------------------------------------------------ tek sayfa
def georeference_aerodrome_page(source_pdf: Path, roi_data: dict, output_pdf: Path,
                                diagnostic_path: Path | None = None, method: str = "lines",
                                chart_type: str = "") -> dict:
    """method: "lines" (aerodrome: cizili grid) | "ticks" (Approach / Radar Minimum Altitudes: kenar tick'leri).
    Hata durumunda da (mumkunse) teshis gorseli yazilir; sonra GeoreferenceError firlatilir."""
    detector = detect_page_grid_candidates if method == "lines" else detect_tick_grid_candidates
    doc = pymupdf.open(source_pdf)
    fit = arp = reference = None
    failure: Exception | None = None
    report: dict = {"method": method}
    try:
        page = doc[0]
        roi = pymupdf.Rect(float(roi_data["x0"]), float(roi_data["y0"]),
                           float(roi_data["x1"]), float(roi_data["y1"]))
        candidates = detector(page, roi)
        points, n_lat, n_lon = collect_control_points(candidates)
        calc = candidates.get("calculation") or {}
        report.update({
            "lat_lines": n_lat, "long_lines": n_lon,
            "calculated": len(candidates["CALCULATED"]), "calc_step": calc.get("step", ""),
            "control_points": len(points),
        })
        try:
            fit = fit_affine(points)
            if fit["rms_pt"] > MAX_RMS_PT:
                hint = ""
                if fit.get("bilinear_rms_pt") is not None and fit["bilinear_rms_pt"] <= 0.25 * fit["rms_pt"]:
                    hint = (f"; cift dogrusal model {fit['bilinear_rms_pt']:.2f} pt -> grid yelpaze/egrisel, "
                            f"afin degil (projeksiyon duyarli model gerekir)")
                raise GeoreferenceError(
                    f"uydurma artigi yuksek: RMS {fit['rms_pt']:.1f} pt ({fit['rms_m']:.0f} m) > {MAX_RMS_PT} pt{hint}")
            chart_kind = chart_type.strip().upper()
            arp = arp_check(page, fit, roi, symbol=True) if chart_kind == "AERODROME DIAGRAM" else None
            reference = _rma_ring_center(page, roi) if chart_kind == "RADAR MINIMUM ALTITUDES" else None
            if chart_kind == "RADAR MINIMUM ALTITUDES":
                arp = arp_check(page, fit, roi, symbol=False)
            if chart_kind == "APPROACH":
                reference = arp_check(page, fit, roi, symbol=False)
                if reference:
                    reference["kind"] = "APPROACH_COORD_TEXT"
        except GeoreferenceError as exc:
            detail = f"LAT={n_lat} LONG={n_lon}, etiket={len(candidates['labels'])}"
            if method == "ticks":
                detail += f", tick L/R/T/B={'/'.join(str(candidates['ticks_found'][k]) for k in 'LRTB')}"
                if candidates.get("unparsed_near_ticks"):
                    detail += f", tick yaninda OKUNAMAYAN metin={candidates['unparsed_near_ticks']} (font cozumu? python flip_text.py <pdf>)"
                if candidates.get("font_risks"):
                    detail += f", ToUnicode'suz+tablosuz font={candidates['font_risks']}"
            failure = GeoreferenceError(f"{exc} [{detail}]")
    finally:
        doc.close()

    def tick_marks(page, raw_point, draw_line, upright_text):
        """Bos (ici gorunur) yari saydam isaretler: turuncu = kullanilan tick, gri = kullanilmayan tick,
        kirmizi daire = eslesmeyen etiket. Alttaki gercek tick isaretin icinden gorunur."""
        orange, grey, red = (1.0, 0.55, 0.0), (0.45, 0.45, 0.45), (0.9, 0.0, 0.0)
        for x, y in candidates.get("tick_points", ()):
            page.draw_rect(pymupdf.Rect(raw_point(x - 3.5, y - 3.5), raw_point(x + 3.5, y + 3.5)),
                           color=orange, fill=None, width=0.9, stroke_opacity=0.85, overlay=True)
        for x, y in candidates.get("unused_ticks", ()):
            page.draw_rect(pymupdf.Rect(raw_point(x - 3.5, y - 3.5), raw_point(x + 3.5, y + 3.5)),
                           color=grey, fill=None, width=0.9, stroke_opacity=0.85, overlay=True)
        for text, x, y in candidates.get("unmatched_labels", ()):
            page.draw_circle(raw_point(x, y), 11, color=red, fill=None, width=1.0, stroke_opacity=0.85, overlay=True)
            upright_text((x + 12, y + 3), f"? {text}", red, size=7.0)

    def make_annotate():
        magenta = (0.75, 0.0, 0.75)

        def annotate(page, raw_point, draw_line, upright_text):
            if method == "ticks":
                tick_marks(page, raw_point, draw_line, upright_text)
            arp_text = ""
            if fit is not None and failure is None and arp:
                if arp.get("arp_xy"):
                    ax, ay = arp["arp_xy"]
                    if 0 <= ax <= page.rect.width and 0 <= ay <= page.rect.height:
                        draw_line((ax - 9, ay), (ax + 9, ay), color=magenta, width=1.2, overlay=True)
                        draw_line((ax, ay - 9), (ax, ay + 9), color=magenta, width=1.2, overlay=True)
                        page.draw_circle(raw_point(ax, ay), 7, color=magenta, width=1.2, overlay=True)
                        upright_text((ax + 10, ay - 8), f"ARP: {arp['arp_text']}", magenta, size=7.0, boxed=True, frame=magenta)
                    if arp.get("outside_km") is not None and arp["outside_km"] > 0:
                        arp_text = f" | ARP ROI DISINDA {arp['outside_km']:.0f} km (referans)"
                    elif arp.get("offset_m") is not None:
                        arp_text = f" | ARP simge farki {arp['offset_m']:.0f} m (referans)"
                    else:
                        arp_text = " | ARP koordinati ROI icinde (referans)"
                for index, (sx, sy) in enumerate(arp.get("symbol_candidates", ())):
                    page.draw_circle(raw_point(sx, sy), 9, color=(1.0, 0.0, 0.8), width=1.4, overlay=True)
                    upright_text((sx + 10, sy - 8), f"ARP ADAYI {index+1}", (1.0, 0.0, 0.8), size=7.0)
            if reference and reference.get("kind") == "APPROACH_COORD_TEXT" and reference.get("arp_xy"):
                rx, ry = reference["arp_xy"]
                page.draw_circle(raw_point(rx, ry), 8, color=(0.0, 0.65, 0.2), width=1.3, overlay=True)
                upright_text((rx + 10, ry - 8), "KOORDINAT METNI (bagimsiz referans degil)",
                             (0.0, 0.55, 0.15), size=7.0)
            if reference and reference.get("status") in ("FOUND", "AMBIGUOUS"):
                for index, candidate in enumerate(reference.get("candidates", ())):
                    rx, ry = candidate["x"], candidate["y"]
                    page.draw_circle(raw_point(rx, ry), 11, color=(0.0, 0.65, 0.2), width=1.5, overlay=True)
                    upright_text((rx + 12, ry - 8), f"RMA HALKA MERKEZI {index+1}",
                                 (0.0, 0.55, 0.15), size=7.0)
                if reference.get("xy"):
                    rx, ry = reference["xy"]
                    page.draw_line(raw_point(rx-12, ry), raw_point(rx+12, ry), color=(0.0,0.65,0.2), width=1.5, overlay=True)
                    page.draw_line(raw_point(rx, ry-12), raw_point(rx, ry+12), color=(0.0,0.65,0.2), width=1.5, overlay=True)
            if fit is not None and failure is None:
                text = (f"GEOPDF[{method}] pts={len(points)} RMS={fit['rms_m']:.0f} m ({fit['rms_pt']:.2f} pt) "
                        f"MAX={fit['max_m']:.0f} m | {fit['m_per_pt_x']:.1f}/{fit['m_per_pt_y']:.1f} m/pt" + arp_text)
                corr = candidates.get("label_corrections") or []
                if corr:
                    text += " | " + "; ".join(corr)
                colour = (0.85, 0.0, 0.0) if (arp and arp.get("outside_km") is not None and arp["outside_km"] > ARP_WARN_KM) else magenta
            else:
                text = f"GEOREF YOK[{method}]: {failure}"
                colour = (0.85, 0.0, 0.0)
            upright_text((6.0, float(page.rect.height) - 5.0), text, colour, size=9.0, boxed=True)   # alt not: buyuk, beyaz kutulu
        return annotate

    if diagnostic_path is not None:
        try:
            save_grid_diagnostic(source_pdf, diagnostic_path, roi_data, annotate=make_annotate(), detector=detector)
        except Exception:  # teshis gorseli asil isi engellemesin
            pass

    if failure is not None:
        err = GeoreferenceError(str(failure))
        err.report = report
        raise err
    review_reason = None
    if arp and arp.get("outside_km") is not None and arp["outside_km"] > ARP_WARN_KM:
        # georef gridden uretildi ama ARP ile celisiyor: GeoPDF YAZILMAZ, sayfa yalniz kontrol klasorune gider
        review_reason = (f"ARP grid'e gore ROI'den {arp['outside_km']:.0f} km uzakta; grid etiketleri veya ARP "
                         f"tutarsiz olabilir (georef grid'den hesaplandi, ARP hesaba katilmadi)")
    if review_reason is not None:
        report.update({"review_reason": review_reason, "rms_m": fit["rms_m"], "rms_pt": fit["rms_pt"],
                       "max_m": fit["max_m"], "m_per_pt_x": fit["m_per_pt_x"], "m_per_pt_y": fit["m_per_pt_y"],
                       "arp_offset_m": None, "arp_outside_km": arp["outside_km"], "arp_note": arp["note"],
                       "notes": list(candidates.get("label_corrections", []))})
        return report
    # Reopen the source for annotation coordinates. Failed/review pages never reach this point,
    # so the 02-Georef-Kontrol source copy remains completely unmarked.
    with pymupdf.open(source_pdf) as annotation_doc:
        annotation_page = annotation_doc[0]
        info = write_geopdf(source_pdf, output_pdf, fit, {
            "source_page": annotation_page, "roi": roi, "arp": arp,
            "candidates": candidates, "method": method, "reference": reference,
        })
    reference_offset_pt = None
    if reference and reference.get("xy") and arp and arp.get("arp_xy"):
        reference_offset_pt = math.hypot(reference["xy"][0]-arp["arp_xy"][0],
                                         reference["xy"][1]-arp["arp_xy"][1])
    report.update({
        "reference_status": (reference or {}).get("status", "TEXT_ONLY" if reference and reference.get("kind") == "APPROACH_COORD_TEXT" else ""),
        "reference_xy": (reference or {}).get("xy") or (reference or {}).get("arp_xy"),
        "reference_offset_pt": reference_offset_pt,
        "rms_m": fit["rms_m"], "max_m": fit["max_m"], "rms_pt": fit["rms_pt"],
        "m_per_pt_x": fit["m_per_pt_x"], "m_per_pt_y": fit["m_per_pt_y"],
        "corners_lat_lon": info["corners_lat_lon"],
        "arp_offset_m": None if not arp else arp["offset_m"],
        "arp_outside_km": None if not arp else arp["outside_km"],
        "arp_note": "" if not arp else arp["note"],
        "arp_correction": info.get("arp_correction_notes", ""),
        "tick_corrections_written": info.get("tick_corrections_written", 0),
    })
    report["notes"] = list(candidates.get("label_corrections", []))
    if info.get("arp_correction_notes"):
        report["notes"].append(f"ARP koordinat notu: {info['arp_correction_notes']}")
    if info.get("tick_corrections_written"):
        report["notes"].append(f"GeoPDF uzerine yazilan tick duzeltme notu: {info['tick_corrections_written']}")
    return report


# ------------------------------------------------------------------ klasor
def _find_manifest(input_dir: Path, manifest_path: Path | None) -> Path | None:
    """roi_manifest.json konumu: acik parametre > input_dir > input_dir'in ustu (HEDEF/roi_manifest.json).
    Birlesik ROI+orientation asamasi manifesti HEDEF kokune yazar; georef_stage de ayni yerden okur."""
    candidates = [manifest_path] if manifest_path else []
    candidates += [input_dir / "roi_manifest.json", input_dir.parent / "roi_manifest.json"]
    return next((p for p in candidates if p and Path(p).is_file()), None)


def _roi_for_current_page(record: dict, page_rect: pymupdf.Rect) -> pymupdf.Rect:
    """Manifest ROI'sini bu PDF'in gorunen sayfa uzayina getirir; belirsizse hata verir (tahmin yok)."""
    roi_data = record["roi"]
    roi = pymupdf.Rect(float(roi_data["x0"]), float(roi_data["y0"]), float(roi_data["x1"]), float(roi_data["y1"]))
    rec_w, rec_h = record.get("page_width"), record.get("page_height")
    if rec_w and rec_h:
        same = abs(rec_w - page_rect.width) <= 1.0 and abs(rec_h - page_rect.height) <= 1.0
        swapped = abs(rec_w - page_rect.height) <= 1.0 and abs(rec_h - page_rect.width) <= 1.0
        if not same and swapped:
            raise GeoreferenceError(
                "manifest ROI/sayfa olculeri uyusmuyor (ROI donmeden onceki koordinatlarda olabilir)")
    tolerance = 2.0
    if roi.x0 < -tolerance or roi.y0 < -tolerance or roi.x1 > page_rect.width + tolerance \
            or roi.y1 > page_rect.height + tolerance or roi.is_empty:
        raise GeoreferenceError(
            f"ROI sayfa disinda (ROI {tuple(round(v, 1) for v in roi)}, sayfa {page_rect.width:.0f}x{page_rect.height:.0f})")
    return roi


def _georef_method(procedure: str, category: str) -> str | None:
    """Hangi algoritma: aerodrome -> cizgili grid; Approach ve Radar Minimum Altitudes -> tick.
    Arrival/Departure (tick yok) ve digerleri bu asamada islenmez."""
    proc, cat = procedure.strip().upper(), category.strip().upper()
    if proc == "AERODROME DIAGRAM":
        return "lines"
    if proc == "RADAR MINIMUM ALTITUDES" or cat == "APPROACH":
        return "ticks"
    return None


def run_geopdf_stage(input_dir: Path, output_dir: Path, charts: Iterable[object] | None = None,
                     manifest_path: Path | None = None, diagnostic_dir: Path | None = None,
                     review_dir: Path | None = None, manifest_output_path: Path | None = None):
    """input_dir  : donmus (north-up) PDF'ler, orn. HEDEF/01-Rotation
    output_dir : basarili GeoPDF'ler, orn. HEDEF/02-GeoPDF
    review_dir : georef kurulamayanlarin kopyasi, varsayilan HEDEF/02-Georef-Kontrol
    diagnostic_dir: verilirse her sayfa icin (basarisizlar dahil) *_geopdf-diagnostic.png yazilir.
    Sonuc: [(dosya_adi, rapor)]; rapor["status"] "OK" | "SKIPPED: ..." | "ERROR: ...", rapor["method"]."""
    output_dir.mkdir(parents=True, exist_ok=True)
    review_dir = review_dir or (output_dir.parent / "02-Georef-Kontrol")
    manifest = _find_manifest(input_dir, manifest_path)
    if manifest is None:
        return [("(roi_manifest.json)", {"status": f"ERROR: roi_manifest.json bulunamadi "
                                                  f"({input_dir} veya {input_dir.parent})", "method": ""})]
    records = json.loads(manifest.read_text(encoding="utf-8"))

    jobs: list[tuple[str, str]] = []  # (dosya, method)
    if charts is not None:
        for chart in charts:
            method = _georef_method(str(getattr(chart, "procedure", "")), str(getattr(chart, "category", "")))
            if method:
                jobs.append((str(getattr(chart, "filename", "")), method))
    else:
        for filename, rec in records.items():
            method = _georef_method(str(rec.get("procedure", "")), str(rec.get("category", "")))
            if method:
                jobs.append((filename, method))

    results = []
    for filename, method in sorted(set(jobs)):
        source = input_dir / filename
        record = records.get(filename)
        target = output_dir / filename
        review_target = review_dir / filename
        if not source.is_file():
            results.append((filename, {"status": f"SKIPPED: PDF bulunamadi ({source.parent.name})", "method": method}))
            continue
        if not record or not record.get("roi"):
            rep = {"status": "SKIPPED: manifest'te ROI kaydi yok", "method": method}
        else:
            try:
                with pymupdf.open(source) as probe:
                    roi = _roi_for_current_page(record, probe[0].rect)
                diag = None if diagnostic_dir is None else diagnostic_dir / f"{Path(filename).stem}_geopdf-diagnostic.png"
                rep = georeference_aerodrome_page(
                    source, {"x0": roi.x0, "y0": roi.y0, "x1": roi.x1, "y1": roi.y1},
                    target, diag, method, str(record.get("procedure", "")))
                rep["status"] = f"REVIEW: {rep['review_reason']}" if rep.get("review_reason") else "OK"
            except GeoreferenceError as exc:
                rep = {**getattr(exc, "report", {"method": method}), "status": f"SKIPPED: {exc}"}
            except Exception as exc:  # tek dosya hatasi toplu islemi durdurmasin
                rep = {"method": method, "status": f"ERROR: {type(exc).__name__}: {exc}"}
        if rep["status"] == "OK":
            review_target.unlink(missing_ok=True)      # onceki calistirmadan kalan kontrol kopyasi
        else:
            target.unlink(missing_ok=True)             # bir sayfa YALNIZ BIR klasorde olur: eski GeoPDF silinir
            review_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, review_target)        # kaynak 01-Rotation'da kalir, kopya kontrole gider
        results.append((filename, rep))

    csv_path = manifest_output_path or (output_dir / "geopdf_manifest.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("filename", "method", "status", "lat_lines", "long_lines", "calculated", "calc_step",
                         "control_points", "rms_m", "rms_pt", "max_m", "m_per_pt_x", "m_per_pt_y",
                         "arp_symbol_offset_m", "arp_outside_roi_km", "arp_note",
                         "reference_status", "reference_x_pt", "reference_y_pt", "reference_offset_pt", "notes",
                         "LL_lat_lon", "UL_lat_lon", "UR_lat_lon", "LR_lat_lon"))
        for filename, rep in results:
            corners = rep.get("corners_lat_lon") or [("", "")] * 4
            writer.writerow([
                filename, rep.get("method", ""), rep.get("status", ""), rep.get("lat_lines", ""),
                rep.get("long_lines", ""), rep.get("calculated", ""), rep.get("calc_step", ""),
                rep.get("control_points", ""),
                f"{rep['rms_m']:.2f}" if "rms_m" in rep else "",
                f"{rep['rms_pt']:.2f}" if "rms_pt" in rep else "",
                f"{rep['max_m']:.2f}" if "max_m" in rep else "",
                f"{rep['m_per_pt_x']:.3f}" if "m_per_pt_x" in rep else "",
                f"{rep['m_per_pt_y']:.3f}" if "m_per_pt_y" in rep else "",
                f"{rep['arp_offset_m']:.1f}" if rep.get("arp_offset_m") is not None else "",
                f"{rep['arp_outside_km']:.1f}" if rep.get("arp_outside_km") is not None else "",
                rep.get("arp_note", ""), rep.get("reference_status", ""),
                f"{rep['reference_xy'][0]:.1f}" if rep.get("reference_xy") else "",
                f"{rep['reference_xy'][1]:.1f}" if rep.get("reference_xy") else "",
                f"{rep['reference_offset_pt']:.1f}" if rep.get("reference_offset_pt") is not None else "",
                " | ".join(rep.get("notes", [])),
                *[f"{c[0]:.7f},{c[1]:.7f}" if c[0] != "" else "" for c in corners],
            ])
    return results


# main.py uyumlulugu: eski ad ayni asamayi calistirir (artik Approach ve Radar da islenir)
run_aerodrome_geopdf = run_geopdf_stage