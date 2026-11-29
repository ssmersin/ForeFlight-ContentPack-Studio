from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pymupdf

# Grid tespiti / hesaplanan (calculated) cizgiler ayni modulden gelir.
from aerodrome_grid_diagnostic import detect_page_grid_candidates, save_grid_diagnostic
from orientation_turn import _collect_text_lines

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
    return {
        "lon_coef": lon_coef, "lat_coef": lat_coef,
        "rms_m": float(np.sqrt(np.mean(err_m ** 2))), "max_m": float(err_m.max()),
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


def arp_check(page: pymupdf.Page, fit: dict, roi: pymupdf.Rect) -> dict | None:
    """'AERODROME ELEVATION' kutusundaki ARP koordinatini georef ile sayfaya yansitir ve oradaki
    ARP simgesine (daire/capraz, ~6-16 pt) olan uzakligi olcer. Bagimsiz bir dogrulamadir."""
    for line in _collect_text_lines(page, page.rect):
        m = _ARP_RE.search(line["text"])
        if not m:
            continue
        lat = float(m.group(1)) + float(m.group(2).replace(",", ".")) / 60.0
        lon = float(m.group(4)) + float(m.group(5).replace(",", ".")) / 60.0
        if m.group(3).upper() == "S":
            lat = -lat
        if m.group(6).upper() == "W":
            lon = -lon
        px, py = _lonlat_to_xy(fit, lon, lat)
        if not roi.contains(pymupdf.Point(px, py)):
            return {"arp_xy": (px, py), "offset_pt": None, "offset_m": None, "note": "ARP ROI disinda"}
        rm = page.rotation_matrix
        best = None
        for d in page.get_drawings():
            r = pymupdf.Rect(d["rect"]) * rm
            r.normalize()
            if 5.0 <= r.width <= 18.0 and 5.0 <= r.height <= 18.0 and len(d.get("items", ())) >= 2:
                cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
                dist = math.hypot(cx - px, cy - py)
                if dist <= 25.0 and (best is None or dist < best):
                    best = dist
        off_m = None if best is None else best * (fit["m_per_pt_x"] + fit["m_per_pt_y"]) / 2.0
        return {"arp_xy": (px, py), "offset_pt": best, "offset_m": off_m, "note": "" if best is not None else "simge bulunamadi"}
    return None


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


def write_geopdf(src_pdf: Path, dst_pdf: Path, fit: dict) -> dict:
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
        doc.save(str(dst_pdf), garbage=4, deflate=True, clean=True)
        return {"corners_lat_lon": corner_lonlat, "page_w": width, "page_h": height}
    finally:
        if "doc" in locals() and doc is not src:
            doc.close()
        src.close()


# ------------------------------------------------------------------ tek sayfa
def georeference_aerodrome_page(source_pdf: Path, roi_data: dict, output_pdf: Path,
                                diagnostic_path: Path | None = None) -> dict:
    doc = pymupdf.open(source_pdf)
    try:
        page = doc[0]
        roi = pymupdf.Rect(float(roi_data["x0"]), float(roi_data["y0"]),
                           float(roi_data["x1"]), float(roi_data["y1"]))
        candidates = detect_page_grid_candidates(page, roi)
        points, n_lat, n_lon = collect_control_points(candidates)
        calc = candidates.get("calculation") or {}
        report = {
            "lat_lines": n_lat, "long_lines": n_lon,
            "calculated": len(candidates["CALCULATED"]), "calc_step": calc.get("step", ""),
            "control_points": len(points),
        }
        fit = fit_affine(points)
        arp = arp_check(page, fit, roi)
    finally:
        doc.close()
    info = write_geopdf(source_pdf, output_pdf, fit)
    if diagnostic_path is not None:
        def annotate(page, raw_point, draw_line, upright_text):
            magenta = (0.75, 0.0, 0.75)
            if arp and arp.get("arp_xy"):
                ax, ay = arp["arp_xy"]
                draw_line((ax - 9, ay), (ax + 9, ay), color=magenta, width=1.2, overlay=True)
                draw_line((ax, ay - 9), (ax, ay + 9), color=magenta, width=1.2, overlay=True)
                page.draw_circle(raw_point(ax, ay), 7, color=magenta, width=1.2, overlay=True)
                upright_text((ax + 10, ay - 8), "ARP (hesaplanan)", magenta)
            off = "-" if not arp or arp.get("offset_m") is None else f"{arp['offset_m']:.1f} m"
            upright_text((6.0, float(page.rect.height) - 5.0),
                         f"GEOPDF pts={len(points)} RMS={fit['rms_m']:.2f} m MAX={fit['max_m']:.2f} m "
                         f"| scale {fit['m_per_pt_x']:.2f}/{fit['m_per_pt_y']:.2f} m/pt | ARP offset {off}",
                         magenta)
        save_grid_diagnostic(source_pdf, diagnostic_path, roi_data, annotate=annotate)
    report.update({
        "rms_m": fit["rms_m"], "max_m": fit["max_m"],
        "m_per_pt_x": fit["m_per_pt_x"], "m_per_pt_y": fit["m_per_pt_y"],
        "corners_lat_lon": info["corners_lat_lon"],
        "arp_offset_m": None if not arp else arp["offset_m"],
        "arp_note": "" if not arp else arp["note"],
    })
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


def run_aerodrome_geopdf(input_dir: Path, output_dir: Path, charts: Iterable[object] | None = None,
                         manifest_path: Path | None = None, diagnostic_dir: Path | None = None):
    """input_dir : donmus (north-up) PDF'ler, orn. HEDEF/01-Rotation
    output_dir: GeoPDF'lerin yazilacagi klasor, orn. HEDEF/02-GeoPDF
    manifest_path: istege bagli; yoksa input_dir veya HEDEF/roi_manifest.json aranir.
    diagnostic_dir: verilirse her basarili sayfa icin grid + ARP + RMS iceren *_geopdf-diagnostic.png yazilir.
    Hata/eksik durumlar sessiz gecilmez: sonuc listesine acik durum satiri eklenir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = _find_manifest(input_dir, manifest_path)
    if manifest is None:
        return [("(roi_manifest.json)", {"status": f"ERROR: roi_manifest.json bulunamadi "
                                                  f"({input_dir} veya {input_dir.parent})"})]
    records = json.loads(manifest.read_text(encoding="utf-8"))
    wanted = None
    if charts is not None:
        wanted = {str(getattr(c, "filename", "")) for c in charts
                  if str(getattr(c, "procedure", "")).strip().upper() == "AERODROME DIAGRAM"}

    results = []
    names = list(wanted) if wanted is not None else [
        fn for fn, rec in records.items()
        if str(rec.get("procedure", "")).strip().upper() == "AERODROME DIAGRAM" or "AERODROME DIAGRAM" in fn.upper()]
    for filename in sorted(names):
        source = input_dir / filename
        record = records.get(filename)
        if not source.is_file():
            results.append((filename, {"status": f"SKIPPED: PDF bulunamadi ({source.parent.name})"}))
            continue
        if not record or not record.get("roi"):
            results.append((filename, {"status": "SKIPPED: manifest'te ROI kaydi yok"}))
            continue
        target = output_dir / filename
        try:
            with pymupdf.open(source) as probe:
                roi = _roi_for_current_page(record, probe[0].rect)
            diag_path = None if diagnostic_dir is None else diagnostic_dir / f"{Path(filename).stem}_geopdf-diagnostic.png"
            rep = georeference_aerodrome_page(
                source, {"x0": roi.x0, "y0": roi.y0, "x1": roi.x1, "y1": roi.y1}, target, diag_path)
            rep["status"] = "OK"
        except GeoreferenceError as exc:
            rep = {"status": f"SKIPPED: {exc}"}
        except Exception as exc:  # tek dosya hatasi toplu islemi durdurmasin
            rep = {"status": f"ERROR: {type(exc).__name__}: {exc}"}
        results.append((filename, rep))

    with (output_dir / "geopdf_manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("filename", "status", "lat_lines", "long_lines", "calculated", "calc_step",
                         "control_points", "rms_m", "max_m", "m_per_pt_x", "m_per_pt_y", "arp_offset_m", "arp_note",
                         "LL_lat_lon", "UL_lat_lon", "UR_lat_lon", "LR_lat_lon"))
        for filename, rep in results:
            corners = rep.get("corners_lat_lon") or [("", "")] * 4
            writer.writerow([
                filename, rep.get("status", ""), rep.get("lat_lines", ""), rep.get("long_lines", ""),
                rep.get("calculated", ""), rep.get("calc_step", ""), rep.get("control_points", ""),
                f"{rep['rms_m']:.2f}" if "rms_m" in rep else "",
                f"{rep['max_m']:.2f}" if "max_m" in rep else "",
                f"{rep['m_per_pt_x']:.3f}" if "m_per_pt_x" in rep else "",
                f"{rep['m_per_pt_y']:.3f}" if "m_per_pt_y" in rep else "",
                f"{rep['arp_offset_m']:.1f}" if rep.get("arp_offset_m") is not None else "",
                rep.get("arp_note", ""),
                *[f"{c[0]:.7f},{c[1]:.7f}" if c[0] != "" else "" for c in corners],
            ])
    return results