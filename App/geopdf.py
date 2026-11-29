from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pymupdf
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject,
    DictionaryObject,
    FloatObject,
    NameObject,
    NumberObject,
)


def _line_value(line: tuple, axis: str, along: float) -> float:
    if axis == "LAT":
        return float(line[0]) + float(line[6]) * (along - float(line[7]))
    return float(line[0]) + float(line[6]) * (along - float(line[7]))


def _intersections(grid: dict[str, Any], page_width: float, page_height: float) -> list[dict[str, float]]:
    lat_lines = list(grid.get("LAT", ())) + list(grid.get("CALCULATED", ()) if
                    (grid.get("calculation") or {}).get("axis") == "LAT" else ())
    lon_lines = list(grid.get("LONG", ())) + list(grid.get("CALCULATED", ()) if
                    (grid.get("calculation") or {}).get("axis") == "LONG" else ())
    points: list[dict[str, float]] = []
    for lat in lat_lines:
        lat_value = lat[4]
        if lat_value is None:
            continue
        for lon in lon_lines:
            lon_value = lon[4]
            if lon_value is None:
                continue
            # y = lat[0] + lat_slope * (x - lat_center)
            # x = lon[0] + lon_slope * (y - lon_center)
            lat_slope, lat_center = float(lat[6]), float(lat[7])
            lon_slope, lon_center = float(lon[6]), float(lon[7])
            denominator = 1.0 - lat_slope * lon_slope
            if abs(denominator) < 1e-8:
                continue
            x = (
                float(lon[0])
                + lon_slope * (float(lat[0]) - lat_slope * lat_center - lon_center)
            ) / denominator
            y = float(lat[0]) + lat_slope * (x - lat_center)
            # Use every crossing of the confirmed grid axes that lies on the page.
            # Their stored start/end values describe detected source segments, not
            # the full axes drawn in the diagnostic overlay.
            if not (0.0 <= x <= page_width and 0.0 <= y <= page_height):
                continue
            point = {
                "x": x,
                "y": y,
                "lat": float(lat_value),
                "lon": float(lon_value),
            }
            if not any(math.hypot(point["x"] - p["x"], point["y"] - p["y"]) < 0.5
                       for p in points):
                points.append(point)
    return points


def _fit_quality(points: list[dict[str, float]]) -> dict[str, float]:
    """Fit page x/y -> latitude/longitude affine models and report angular residuals."""
    import numpy as np

    if len(points) < 4:
        raise ValueError(
            f"Georeferans için en az 4 grid kesişimi gerekli; bulunan: {len(points)}"
        )
    xy = np.asarray([[p["x"], p["y"], 1.0] for p in points], dtype=float)
    if np.linalg.matrix_rank(xy) < 3:
        raise ValueError("Grid kesişimleri georeferans dönüşümü için doğrusal bağımsız değil.")
    geo = np.asarray([[p["lat"], p["lon"]] for p in points], dtype=float)
    coefficients, _, _, _ = np.linalg.lstsq(xy, geo, rcond=None)
    residuals = xy @ coefficients - geo
    lat_rms = float(np.sqrt(np.mean(np.square(residuals[:, 0]))))
    lon_rms = float(np.sqrt(np.mean(np.square(residuals[:, 1]))))
    mean_lat = float(np.mean(geo[:, 0]))
    meters = math.hypot(lat_rms * 111_320.0,
                        lon_rms * 111_320.0 * math.cos(math.radians(mean_lat)))
    return {
        "control_points": len(points),
        "latitude_rms_deg": lat_rms,
        "longitude_rms_deg": lon_rms,
        "rms_meters_approx": meters,
    }


def _visible_to_lpts(page: pymupdf.Page, x: float, y: float) -> tuple[float, float]:
    # Grid coordinates are measured in visible (rotation-aware) page space.
    # GeoPDF LPTS must address the underlying unrotated PDF user space.
    # Convert once with the derotation matrix and normalize against the MediaBox.
    media = page.mediabox
    width = float(media.width)
    height = float(media.height)
    if width <= 0 or height <= 0:
        raise ValueError("PDF kaynak sayfa ölçüleri geçersiz.")
    raw = pymupdf.Point(x, y) * page.derotation_matrix
    return (
        min(1.0, max(0.0, (float(raw.x) - float(media.x0)) / width)),
        min(1.0, max(0.0, 1.0 - (float(raw.y) - float(media.y0)) / height)),
    )


def write_geopdf(pdf_path: Path, page_geometry: dict[str, float],
                 grid: dict[str, Any], datum_epsg: int | None = None,
                 max_rms_meters: float = 250.0) -> dict[str, Any]:
    """Attach an ISO 32000 GeoPDF viewport using detected grid intersections.

    Datum is never guessed: the caller must supply a datum/EPSG verified from the chart.
    This initial writer supports geographic WGS 84 (EPSG:4326) only.
    """
    if datum_epsg is None:
        raise ValueError("Kaynak chart datum bilgisi doğrulanamadı; GeoPDF üretimi durduruldu.")
    if int(datum_epsg) != 4326:
        raise ValueError(f"Şimdilik yalnızca doğrulanmış WGS 84 / EPSG:4326 destekleniyor; gelen: {datum_epsg}")
    points = _intersections(grid, float(page_geometry["width"]), float(page_geometry["height"]))
    quality = _fit_quality(points)
    if quality["rms_meters_approx"] > max_rms_meters:
        raise ValueError(
            "Grid dönüşüm artık hatası kabul eşiğini aşıyor: "
            f"{quality['rms_meters_approx']:.1f} m > {max_rms_meters:.1f} m"
        )

    check = pymupdf.open(pdf_path)
    try:
        if len(check) != 1:
            raise ValueError("GeoPDF üretimi yalnızca tek sayfalı chart PDF'lerini destekler.")
        page = check[0]
        visible_width = float(page.rect.width)
        visible_height = float(page.rect.height)
        expected_width = float(page_geometry["width"])
        expected_height = float(page_geometry["height"])
        if abs(visible_width - expected_width) > 0.5 or abs(visible_height - expected_height) > 0.5:
            raise ValueError(
                "Rotasyon sonrası görünür sayfa geometrisi değişmiş: "
                f"beklenen {expected_width:.2f}×{expected_height:.2f}, "
                f"PDF {visible_width:.2f}×{visible_height:.2f}"
            )
        media = page.mediabox
        bbox = [float(media.x0), float(media.y0), float(media.x1), float(media.y1)]
        lpts: list[float] = []
        gpts: list[float] = []
        for point in points:
            lx, ly = _visible_to_lpts(page, point["x"], point["y"])
            lpts.extend((lx, ly))
            gpts.extend((point["lat"], point["lon"]))
        # BBox belongs to unrotated PDF default user space (MediaBox).
        # LPTS maps visible grid points back into this coordinate system.
    finally:
        check.close()

    reader = PdfReader(str(pdf_path), strict=False)
    writer = PdfWriter(clone_from=reader)
    target = writer.pages[0]
    measure = DictionaryObject({
        NameObject("/Type"): NameObject("/Measure"),
        NameObject("/Subtype"): NameObject("/GEO"),
        NameObject("/Bounds"): ArrayObject([FloatObject(v) for v in
            (0, 0, 1, 0, 1, 1, 0, 1)]),
        NameObject("/LPTS"): ArrayObject([FloatObject(v) for v in lpts]),
        NameObject("/GPTS"): ArrayObject([FloatObject(v) for v in gpts]),
        NameObject("/GCS"): DictionaryObject({
            NameObject("/Type"): NameObject("/GEOGCS"),
            NameObject("/EPSG"): NumberObject(int(datum_epsg)),
        }),
    })
    viewport = DictionaryObject({
        NameObject("/Type"): NameObject("/Viewport"),
        NameObject("/BBox"): ArrayObject([FloatObject(v) for v in bbox]),
        NameObject("/Measure"): writer._add_object(measure),
    })
    target[NameObject("/VP")] = ArrayObject([writer._add_object(viewport)])
    temporary = pdf_path.with_name(f".{pdf_path.stem}.georef.tmp.pdf")
    try:
        with temporary.open("wb") as stream:
            writer.write(stream)
        temporary.replace(pdf_path)
    finally:
        temporary.unlink(missing_ok=True)
        reader.stream.close()

    validate_geopdf(pdf_path, len(points), int(datum_epsg))
    return {
        **quality,
        "gcs": f"EPSG:{int(datum_epsg)}",
        "page_width": expected_width,
        "page_height": expected_height,
        "pdf_user_space_width": bbox[2] - bbox[0],
        "pdf_user_space_height": bbox[3] - bbox[1],
        "viewport_bbox": bbox,
    }


def validate_geopdf(pdf_path: Path, expected_points: int, expected_epsg: int = 4326) -> None:
    reader = PdfReader(str(pdf_path), strict=False)
    try:
        page = reader.pages[0]
        if "/VP" not in page or not page["/VP"]:
            raise ValueError("GeoPDF doğrulaması başarısız: /VP bulunamadı.")
        viewport = page["/VP"][0].get_object()
        measure = viewport["/Measure"].get_object()
        lpts = measure["/LPTS"]
        gpts = measure["/GPTS"]
        if len(lpts) != len(gpts) or len(lpts) != expected_points * 2:
            raise ValueError("GeoPDF doğrulaması başarısız: LPTS/GPTS eşleşmesi geçersiz.")
        if measure["/GCS"].get_object()["/EPSG"] != expected_epsg:
            raise ValueError("GeoPDF doğrulaması başarısız: GCS beklenen EPSG:4326 değil.")
    finally:
        reader.stream.close()
