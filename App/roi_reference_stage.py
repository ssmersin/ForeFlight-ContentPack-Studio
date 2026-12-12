from __future__ import annotations

import csv
import json
import math
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from pypdf import PdfReader, PdfWriter

from aerodrome_geopdf import write_geopdf


MIN_OVERLAP_RATIO = 0.001
MIN_FEATURE_MATCHES = 30
MIN_RANSAC_INLIERS = 12
MAX_OVERLAP_ERROR_M = 250.0
MAX_OVERLAP_P90_M = 500.0
MIN_INLIER_RATIO = 0.20
MIN_SPREAD_RATIO = 0.08


def _geo_transform(pdf_path: Path) -> dict:
    """Read the page's GeoPDF viewport and build page-points -> (lon, lat) affine mapping."""
    reader = PdfReader(str(pdf_path), strict=False)
    try:
        page = reader.pages[0]
        viewports = page.get("/VP")
        if not viewports:
            raise ValueError("GeoPDF /VP bulunamadı.")
        viewport = viewports[0].get_object()
        measure = viewport.get("/Measure")
        if measure is None:
            raise ValueError("GeoPDF /Measure bulunamadı.")
        measure = measure.get_object()
        lpts = [float(v) for v in measure["/LPTS"]]
        gpts = [float(v) for v in measure["/GPTS"]]
        bbox = [float(v) for v in viewport["/BBox"]]
        if len(lpts) < 6 or len(lpts) != len(gpts) or len(lpts) % 2:
            raise ValueError("GeoPDF LPTS/GPTS eşleşmesi geçersiz.")
        width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if width <= 0 or height <= 0:
            raise ValueError("GeoPDF BBox ölçüleri geçersiz.")
        xy, geo = [], []
        for i in range(0, len(lpts), 2):
            # LPTS is PDF user space (origin at bottom-left); PyMuPDF page space is top-left.
            px = bbox[0] + lpts[i] * width
            py_bottom = bbox[1] + lpts[i + 1] * height
            py_top = bbox[3] - py_bottom
            xy.append((px - bbox[0], py_top))
            geo.append((gpts[i + 1], gpts[i]))  # (longitude, latitude)
        design = np.asarray([[x, y, 1.0] for x, y in xy], dtype=float)
        if np.linalg.matrix_rank(design) < 3:
            raise ValueError("GeoPDF kontrol noktaları afin dönüşüm için bağımsız değil.")
        values = np.asarray(geo, dtype=float)
        coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
        return {
            "lon_coef": coefficients[:, 0],
            "lat_coef": coefficients[:, 1],
            "width": width,
            "height": height,
        }
    finally:
        reader.stream.close()


def _geo_at(transform: dict, x: float, y: float) -> tuple[float, float]:
    lon_coef, lat_coef = transform["lon_coef"], transform["lat_coef"]
    lon = float(lon_coef[0] * x + lon_coef[1] * y + lon_coef[2])
    lat = float(lat_coef[0] * x + lat_coef[1] * y + lat_coef[2])
    return lon, lat


def _project_polygon(
    points: list[tuple[float, float]], reference_lat: float | None = None,
    origin_lon: float = 0.0, origin_lat: float = 0.0,
) -> list[tuple[float, float]]:
    """Project coordinates into one shared local equirectangular frame."""
    if not points:
        return []
    if reference_lat is None:
        reference_lat = sum(lat for _lon, lat in points) / len(points)
    cosine = math.cos(math.radians(reference_lat))
    return [
        ((lon - origin_lon) * 111_320.0 * cosine,
         (lat - origin_lat) * 111_320.0)
        for lon, lat in points
    ]


def _signed_area(poly: list[tuple[float, float]]) -> float:
    return sum(
        poly[i][0] * poly[(i + 1) % len(poly)][1]
        - poly[(i + 1) % len(poly)][0] * poly[i][1]
        for i in range(len(poly))
    ) / 2.0


def _clip_polygon(subject: list[tuple[float, float]],
                  clip: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clipping for the convex ROI quadrilaterals."""
    output = list(subject)
    orientation = 1.0 if _signed_area(clip) >= 0 else -1.0

    def inside(p, a, b):
        cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        return orientation * cross >= -1e-7

    def intersection(s, e, a, b):
        dx1, dy1 = e[0] - s[0], e[1] - s[1]
        dx2, dy2 = b[0] - a[0], b[1] - a[1]
        denominator = dx1 * dy2 - dy1 * dx2
        if abs(denominator) < 1e-12:
            return e
        t = ((a[0] - s[0]) * dy2 - (a[1] - s[1]) * dx2) / denominator
        return (s[0] + t * dx1, s[1] + t * dy1)

    for i, a in enumerate(clip):
        b = clip[(i + 1) % len(clip)]
        source = output
        output = []
        if not source:
            break
        previous = source[-1]
        for current in source:
            current_inside, previous_inside = inside(current, a, b), inside(previous, a, b)
            if current_inside:
                if not previous_inside:
                    output.append(intersection(previous, current, a, b))
                output.append(current)
            elif previous_inside:
                output.append(intersection(previous, current, a, b))
            previous = current
    return output


def _point_in_polygon(point: tuple[float, float],
                      polygon: list[tuple[float, float]]) -> bool:
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            crossing = (xj - xi) * (y - yi) / ((yj - yi) or 1e-15) + xi
            if x < crossing:
                inside = not inside
        j = i
    return inside


def _distance_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    lon1, lat1 = map(math.radians, a)
    lon2, lat2 = map(math.radians, b)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6_371_000.0 * 2.0 * math.asin(min(1.0, math.sqrt(h)))


def _background_pixel_mask(rgb: np.ndarray) -> np.ndarray:
    """Keep colored/tonal terrain pixels; suppress dark procedure overlays and blank paper."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    colored = (saturation >= 14) & (value >= 105)
    pale_tonal = (saturation >= 7) & (value >= 145) & (value <= 247)
    mask = np.where(colored | pale_tonal, 255, 0).astype(np.uint8)

    # Low-saturation scans: retain textured mid-tones, never the complete page.
    if cv2.countNonZero(mask) < max(400, int(mask.size * 0.025)):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        local_detail = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        textured = (gray >= 115) & (gray <= 242) & (np.abs(local_detail) >= 3.0)
        mask = np.where(textured, 255, 0).astype(np.uint8)
    return mask


def _mask_text_regions(page: pymupdf.Page, roi: pymupdf.Rect,
                       mask: np.ndarray, sx: float, sy: float) -> None:
    """Exclude PDF text spans so labels cannot become geographic background features."""
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except Exception:
        return
    height, width = mask.shape[:2]
    for block in blocks:
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                bbox = span.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                x0 = max(0, int(math.floor((float(bbox[0]) - roi.x0 - 2.0) / sx)))
                y0 = max(0, int(math.floor((float(bbox[1]) - roi.y0 - 2.0) / sy)))
                x1 = min(width, int(math.ceil((float(bbox[2]) - roi.x0 + 2.0) / sx)))
                y1 = min(height, int(math.ceil((float(bbox[3]) - roi.y0 + 2.0) / sy)))
                if x1 > x0 and y1 > y0:
                    cv2.rectangle(mask, (x0, y0), (x1, y1), 0, thickness=-1)


def _render_geometry_roi(page: pymupdf.Page, roi: pymupdf.Rect):
    """Render dark geometric chart features such as runways and taxiways."""
    scale = 1.5
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=roi, alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)
    elif pix.n == 1:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dark = (gray <= 150).astype(np.uint8) * 255
    edges = cv2.Canny(gray, 45, 135)
    mask = cv2.bitwise_or(dark, edges)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    sx, sy = roi.width / pix.width, roi.height / pix.height
    _mask_text_regions(page, roi, mask, sx, sy)
    return gray, mask, sx, sy

def _render_background_roi(page: pymupdf.Page, roi: pymupdf.Rect):
    """Render stable map-background texture, excluding text and dark chart overlays."""
    scale = 1.5
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=roi, alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)
    elif pix.n == 1:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    mask = _background_pixel_mask(rgb)
    sx, sy = roi.width / pix.width, roi.height / pix.height
    _mask_text_regions(page, roi, mask, sx, sy)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return gray, mask, sx, sy


def _overlap_polygon_mask(
    item: dict,
    overlap_polygon: list[tuple[float, float]],
    reference_lat: float,
    image_shape: tuple[int, int],
    sx: float,
    sy: float,
) -> np.ndarray:
    """Rasterize the shared geographic intersection in this page's ROI pixel space."""
    mask = np.zeros(image_shape, dtype=np.uint8)
    if len(overlap_polygon) < 3:
        return mask

    cosine = max(1e-8, math.cos(math.radians(reference_lat)))
    page_points = []
    transform = item["transform"]
    roi = item["roi"]
    matrix = np.asarray([
        [transform["lon_coef"][0], transform["lon_coef"][1]],
        [transform["lat_coef"][0], transform["lat_coef"][1]],
    ], dtype=float)
    if abs(float(np.linalg.det(matrix))) < 1e-15:
        return mask
    inverse = np.linalg.inv(matrix)
    offset = np.asarray([
        transform["lon_coef"][2], transform["lat_coef"][2],
    ], dtype=float)

    for east_m, north_m in overlap_polygon:
        lon = east_m / (111_320.0 * cosine)
        lat = north_m / 111_320.0
        page_x, page_y = inverse @ (np.asarray([lon, lat]) - offset)
        pixel_x = (float(page_x) - roi.x0) / sx
        pixel_y = (float(page_y) - roi.y0) / sy
        page_points.append([int(round(pixel_x)), int(round(pixel_y))])

    polygon = np.asarray(page_points, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [polygon], 255)
    return mask


def _compare_overlap(first: dict, second: dict,
                     overlap_polygon: list[tuple[float, float]] | None = None,
                     reference_lat: float | None = None) -> dict:
    """Compare only the common geographic footprint of two successfully georeferenced ROIs.

    Feature detection, matching, and spatial-spread checks are all restricted to
    the polygon intersection. Non-overlapping page regions cannot contribute
    false correspondences. Text and dark chart overlays remain excluded.
    """
    empty = {"compatible": None, "matches": 0, "inliers": 0,
             "median_error_m": None, "p90_error_m": None,
             "reason": "Arka plan eşleşmesi karar vermek için yetersiz."}
    if len(overlap_polygon or []) < 3 or reference_lat is None:
        empty["reason"] = "Karşılaştırılabilir coğrafi ROI kesişimi bulunamadı."
        return empty
    if _is_aerodrome_diagram(first) or _is_aerodrome_diagram(second):
        image_a, mask_a, sx_a, sy_a = _render_geometry_roi(first["page"], first["roi"])
        image_b, mask_b, sx_b, sy_b = _render_geometry_roi(second["page"], second["roi"])
    else:
        image_a, mask_a, sx_a, sy_a = _render_background_roi(first["page"], first["roi"])
        image_b, mask_b, sx_b, sy_b = _render_background_roi(second["page"], second["roi"])
    overlap_mask_a = _overlap_polygon_mask(
        first, overlap_polygon, reference_lat, image_a.shape[:2], sx_a, sy_a
    )
    overlap_mask_b = _overlap_polygon_mask(
        second, overlap_polygon, reference_lat, image_b.shape[:2], sx_b, sy_b
    )
    mask_a = cv2.bitwise_and(mask_a, overlap_mask_a)
    mask_b = cv2.bitwise_and(mask_b, overlap_mask_b)
    overlap_area_a = float(cv2.countNonZero(overlap_mask_a))
    overlap_area_b = float(cv2.countNonZero(overlap_mask_b))
    if (overlap_area_a < 400 or overlap_area_b < 400
            or cv2.countNonZero(mask_a) < max(100, int(overlap_area_a * 0.025))
            or cv2.countNonZero(mask_b) < max(100, int(overlap_area_b * 0.025))):
        empty["reason"] = "Karşılaştırılabilir renkli/arazi arka planı yeterli değil."
        return empty

    # SIFT tolerates different map scales much better than the previous ORB-only path.
    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(nfeatures=9000, contrastThreshold=0.025,
                                   edgeThreshold=12, sigma=1.2)
        norm, ratio_threshold = cv2.NORM_L2, 0.76
    else:
        detector = cv2.ORB_create(nfeatures=9000, scaleFactor=1.15, nlevels=12,
                                  edgeThreshold=15, patchSize=31, fastThreshold=8)
        norm, ratio_threshold = cv2.NORM_HAMMING, 0.80

    key_a, desc_a = detector.detectAndCompute(image_a, mask_a)
    key_b, desc_b = detector.detectAndCompute(image_b, mask_b)
    if (desc_a is None or desc_b is None
            or len(key_a) < MIN_FEATURE_MATCHES or len(key_b) < MIN_FEATURE_MATCHES):
        return empty

    matcher = cv2.BFMatcher(norm)
    pairs = matcher.knnMatch(desc_a, desc_b, k=2)
    good = [m for pair in pairs if len(pair) == 2
            for m, n in [pair] if m.distance < ratio_threshold * n.distance]
    if len(good) < MIN_FEATURE_MATCHES:
        empty["matches"] = len(good)
        return empty

    points_a = np.float32([key_a[m.queryIdx].pt for m in good])
    points_b = np.float32([key_b[m.trainIdx].pt for m in good])
    homography, inlier_mask = cv2.findHomography(points_a, points_b, cv2.RANSAC, 5.0)
    if homography is None or inlier_mask is None:
        empty["matches"] = len(good)
        empty["reason"] = "Arka plan eşleşmeleri tek bir geometrik dönüşümle doğrulanamadı."
        return empty
    inlier_mask = inlier_mask.ravel().astype(bool)
    inlier_matches = [match for match, keep in zip(good, inlier_mask) if keep]
    inlier_ratio = len(inlier_matches) / max(1, len(good))

    # Keep spatial coverage visible even when a pair falls below the acceptance floor.
    if len(inlier_matches) >= 3:
        spread_a = cv2.contourArea(cv2.convexHull(points_a[inlier_mask].reshape(-1, 1, 2)))
        spread_b = cv2.contourArea(cv2.convexHull(points_b[inlier_mask].reshape(-1, 1, 2)))
        spread = min(
            float(spread_a / max(1.0, overlap_area_a)),
            float(spread_b / max(1.0, overlap_area_b)),
        )
    else:
        spread = 0.0

    if len(inlier_matches) < MIN_RANSAC_INLIERS or inlier_ratio < MIN_INLIER_RATIO:
        return {
            "compatible": None, "matches": len(good), "inliers": len(inlier_matches),
            "median_error_m": None, "p90_error_m": None,
            "reason": (
                f"Arka plan eşleşme uzlaşısı zayıf: {len(inlier_matches)}/{len(good)} "
                f"geometrik iç-uyum ({inlier_ratio:.0%})."
            ),
            "inlier_ratio": inlier_ratio, "spread_ratio": spread,
        }

    # Judge feature coverage against the actual shared footprint, not each
    # page's full ROI; a narrow intersection must not be penalized unfairly.
    if spread < MIN_SPREAD_RATIO:
        return {
            "compatible": None, "matches": len(good), "inliers": len(inlier_matches),
            "median_error_m": None, "p90_error_m": None,
            "reason": f"Arka plan eşleşmeleri yeterince geniş alana dağılmıyor (alan oranı {spread:.1%}).",
            "inlier_ratio": inlier_ratio, "spread_ratio": spread,
        }

    errors = []
    for match in inlier_matches:
        ka, kb = key_a[match.queryIdx].pt, key_b[match.trainIdx].pt
        ax, ay = first["roi"].x0 + ka[0] * sx_a, first["roi"].y0 + ka[1] * sy_a
        bx, by = second["roi"].x0 + kb[0] * sx_b, second["roi"].y0 + kb[1] * sy_b
        errors.append(_distance_m(_geo_at(first["transform"], ax, ay),
                                  _geo_at(second["transform"], bx, by)))

    median_error = float(np.median(errors))
    p90_error = float(np.percentile(errors, 90))
    compatible = median_error <= MAX_OVERLAP_ERROR_M and p90_error <= MAX_OVERLAP_P90_M
    reason = "" if compatible else (
        "Eşleşen sabit arka plan noktalarının GeoRef koordinatları uyuşmuyor: "
        f"{len(inlier_matches)} iç-uyum, medyan {median_error:.1f} m, P90 {p90_error:.1f} m."
    )
    return {
        "compatible": compatible, "matches": len(good), "inliers": len(inlier_matches),
        "median_error_m": median_error, "p90_error_m": p90_error,
        "reason": reason, "inlier_ratio": inlier_ratio, "spread_ratio": spread,
    }


def _is_aerodrome_diagram(item: dict) -> bool:
    """Recognize aerodrome diagrams from chart metadata or filename."""
    metadata = item.get("metadata") or {}
    category = " ".join(str(metadata.get("category", "")).upper().split())
    procedure = " ".join(str(metadata.get("procedure", "")).upper().split())
    filename = " ".join(str(item.get("filename", "")).upper().replace("_", " ").split())
    combined = f"{category} {procedure} {filename}"
    return "AERODROME DIAGRAM" in combined or "AIRPORT DIAGRAM" in combined


def _independence_key(item: dict) -> str:
    """Collapse repeated pages from the same chart family into one vote."""
    metadata = item.get("metadata") or {}
    explicit = metadata.get("chart_family") or metadata.get("family_id") or metadata.get("source_chart")
    if explicit:
        return str(explicit).strip().casefold()
    category = " ".join(str(metadata.get("category", "")).casefold().split())
    procedure = " ".join(str(metadata.get("procedure", "")).casefold().split())
    if category or procedure:
        return f"{category}|{procedure}"
    return Path(str(item.get("filename", ""))).stem.casefold()


def _is_rma_item(item: dict) -> bool:
    """Identify RMA sheets from chart metadata, not a loose filename token."""
    metadata = item.get("metadata") or {}
    category = str(metadata.get("category", "")).strip().upper()
    procedure = " ".join(str(metadata.get("procedure", "")).strip().upper().split())
    filename = " ".join(str(item.get("filename", "")).upper().split())
    return (
        category == "RMA"
        or procedure == "RMA"
        or procedure.startswith("RADAR MINIMUM ALTITUDE")
        or "RADAR MINIMUM ALTITUDE" in filename
    )


def _roi_polygon(item: dict) -> list[tuple[float, float]]:
    roi, transform = item["roi"], item["transform"]
    corners = [
        (roi.x0, roi.y0), (roi.x1, roi.y0),
        (roi.x1, roi.y1), (roi.x0, roi.y1),
    ]
    return [_geo_at(transform, x, y) for x, y in corners]


def _crop_fit(transform: dict, roi: pymupdf.Rect) -> dict:
    lon = np.asarray(transform["lon_coef"], dtype=float).copy()
    lat = np.asarray(transform["lat_coef"], dtype=float).copy()
    lon[2] += lon[0] * roi.x0 + lon[1] * roi.y0
    lat[2] += lat[0] * roi.x0 + lat[1] * roi.y0
    return {"lon_coef": lon, "lat_coef": lat}


def _move_to_review(source: Path, review_dir: Path) -> Path:
    """Move a review item without deleting an earlier file with the same name."""
    target = review_dir / source.name
    if target.exists():
        index = 1
        while True:
            candidate = review_dir / f"{source.stem}.roi-review-{index}{source.suffix}"
            if not candidate.exists():
                target = candidate
                break
            index += 1
    shutil.move(str(source), str(target))
    return target


def _assert_roi_visual_identity(source_page: pymupdf.Page, roi: pymupdf.Rect,
                                output_page: pymupdf.Page, filename: str) -> None:
    """Reject a cropped page if its visible orientation/content differs from the source ROI.

    PDF page boxes are stored as floating-point values and may be rounded when
    serialized. At the diagnostic render scale this can produce a one-pixel
    width/height difference even when the crop is correct. Compare the common
    raster area and allow only a very small antialiasing tolerance; do not apply
    any rotation, mirroring, or geometric correction.
    """
    matrix = pymupdf.Matrix(1.5, 1.5)
    source = source_page.get_pixmap(matrix=matrix, clip=roi, alpha=False)
    output = output_page.get_pixmap(matrix=matrix, alpha=False)
    if source.n != output.n or abs(source.width - output.width) > 1 or abs(source.height - output.height) > 1:
        raise ValueError(
            f"{filename}: ROI çıktı ölçüleri kaynakla uyuşmuyor "
            f"(source={source.width}x{source.height}, output={output.width}x{output.height})."
        )
    width = min(source.width, output.width)
    height = min(source.height, output.height)
    source_pixels = np.frombuffer(source.samples, dtype=np.uint8).reshape(source.height, source.width, source.n)[:height, :width]
    output_pixels = np.frombuffer(output.samples, dtype=np.uint8).reshape(output.height, output.width, output.n)[:height, :width]
    difference = np.abs(source_pixels.astype(np.int16) - output_pixels.astype(np.int16))
    changed = float(np.count_nonzero(np.any(difference > 12, axis=2)) / (width * height) * 100.0)
    if changed > 0.5:
        raise ValueError(
            f"{filename}: ROI çıktı görüntüsü kaynak ROI ile aynı değil "
            f"({changed:.2f}% belirgin piksel farklı). Olası yön/ayna/kırpma bozulması; sayfa reddedildi."
        )


def _write_reference_geopdf(items: list[dict], output_path: Path) -> int:
    """Write one clipped, independently georeferenced page per accepted ROI."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not items:
        output_path.unlink(missing_ok=True)
        return 0

    with tempfile.TemporaryDirectory(prefix="ffcs_roi_") as temp:
        temp_dir = Path(temp)
        writer = PdfWriter()
        for index, item in enumerate(items, start=1):
            roi = item["roi"]
            crop_path = temp_dir / f"roi_{index:04d}.pdf"
            georef_path = temp_dir / f"roi_{index:04d}_georef.pdf"
            cropped = pymupdf.open()
            try:
                page = cropped.new_page(width=roi.width, height=roi.height)
                page.show_pdf_page(page.rect, item["doc"], 0, clip=roi)
                cropped.save(crop_path, garbage=4, deflate=True)
            finally:
                cropped.close()
            write_geopdf(crop_path, georef_path, _crop_fit(item["transform"], roi))
            writer.append(str(georef_path))
        with output_path.open("wb") as stream:
            writer.write(stream)

    reader = PdfReader(str(output_path), strict=False)
    try:
        if len(reader.pages) != len(items):
            raise ValueError("Referans GeoPDF sayfa sayısı beklenen ROI sayısıyla uyuşmuyor.")
        for page in reader.pages:
            if not page.get("/VP"):
                raise ValueError("Referans GeoPDF sayfalarından birinde /VP eksik.")
            measure = page["/VP"][0].get_object()["/Measure"].get_object()
            if len(measure["/LPTS"]) != 8 or len(measure["/GPTS"]) != 8:
                raise ValueError("Referans GeoPDF sayfasında LPTS/GPTS doğrulaması başarısız.")
    finally:
        reader.stream.close()

    # Validate the FINAL merged PDF, not only its temporary per-chart files.
    # This catches page-level rotation/mirroring introduced during GeoPDF writing
    # or multi-page assembly before a visually corrupted diagnostic is delivered.
    merged = pymupdf.open(output_path)
    try:
        if merged.page_count != len(items):
            raise ValueError("Birleştirilmiş ROI PDF sayfa sayısı beklenen değerle uyuşmuyor.")
        for output_page, item in zip(merged, items):
            _assert_roi_visual_identity(item["page"], item["roi"], output_page, item["filename"])
    finally:
        merged.close()
    return len(items)


def run_roi_reference_stage(
    geopdf_dir: Path,
    roi_manifest_path: Path,
    reference_pdf_path: Path,
    review_dir: Path,
    report_csv_path: Path,
    successful_filenames: list[str] | None = None,
) -> list[dict]:
    """Validate overlapping successful GeoPDF ROIs and create a multi-page reference GeoPDF."""
    filenames = (
        sorted(set(successful_filenames))
        if successful_filenames is not None
        else sorted(path.name for path in geopdf_dir.glob("*.pdf"))
    )
    if not filenames:
        _write_reference_geopdf([], reference_pdf_path)
        report_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with report_csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
            csv.writer(stream).writerow((
                "filename", "status", "candidate_count", "overlap_count", "compatible_count",
                "review_count", "uncertain_count", "overlap_partners", "pair_metrics", "review_reasons",
            ))
        summary_path = reference_pdf_path.parent / "diagnostic_summary.txt"
        summary_path.write_text(
            "Successful GeoPDF inputs: 0\nReference GeoPDF pages: 0\nMoved to ROI review: 0\n",
            encoding="utf-8",
        )
        return []
    if not roi_manifest_path.is_file():
        raise FileNotFoundError(f"ROI manifest bulunamadı: {roi_manifest_path}")
    records = json.loads(roi_manifest_path.read_text(encoding="utf-8"))
    items, reports, invalid = [], {}, []
    for filename in filenames:
        source = geopdf_dir / filename
        if not source.is_file():
            invalid.append((filename, "Başarılı GeoPDF dosyası bulunamadı."))
            reports[filename] = {
                "filename": filename, "status": "REVIEW", "overlap_count": 0,
                "candidate_count": 0, "compatible_count": 0, "review_count": 0, "uncertain_count": 0,
                "partners": [], "reasons": ["Başarılı GeoPDF dosyası bulunamadı."],
                "pair_metrics": [],
            }
            continue
        record = records.get(filename) or {}
        roi_data = record.get("roi")
        doc = None
        try:
            if not roi_data:
                raise ValueError("ROI manifest kaydı bulunamadı.")
            doc = pymupdf.open(source)
            if len(doc) != 1:
                raise ValueError("Kaynak GeoPDF tek sayfalı değil.")
            page = doc[0]
            if page.rotation % 360:
                raise ValueError("GeoPDF sayfası 0° yönünde değil; ROI koordinat uzayı belirsiz.")
            roi = pymupdf.Rect(
                float(roi_data["x0"]), float(roi_data["y0"]),
                float(roi_data["x1"]), float(roi_data["y1"]),
            )
            if roi.is_empty or roi.x0 < 0 or roi.y0 < 0 or roi.x1 > page.rect.width or roi.y1 > page.rect.height:
                raise ValueError("ROI, GeoPDF sayfa sınırları dışında.")
            transform = _geo_transform(source)
            if abs(transform["width"] - page.rect.width) > 1.0 or abs(transform["height"] - page.rect.height) > 1.0:
                raise ValueError("GeoPDF BBox ile sayfa ölçüleri uyuşmuyor.")
            item = {
                "filename": filename, "source": source, "doc": doc, "page": page,
                "roi": roi, "transform": transform, "metadata": record,
            }
            item["geo_polygon"] = _roi_polygon(item)
            item["doc_closed"] = False
            items.append(item)
            reports[filename] = {
                "filename": filename, "status": "OK", "overlap_count": 0,
                "candidate_count": 0, "compatible_count": 0, "review_count": 0, "uncertain_count": 0,
                "partners": [], "reasons": [], "pair_metrics": [],
            }
        except Exception as exc:
            if doc is not None and not any(item["doc"] is doc for item in items):
                doc.close()
            invalid.append((filename, f"{type(exc).__name__}: {exc}"))
            reports[filename] = {
                "filename": filename, "status": "REVIEW", "overlap_count": 0,
                "candidate_count": 0, "compatible_count": 0, "review_count": 0, "uncertain_count": 0,
                "partners": [], "reasons": [f"{type(exc).__name__}: {exc}"],
                "pair_metrics": [],
            }

    flagged: set[str] = set()
    pair_results = []
    try:
        for i, first in enumerate(items):
            for second in items[i + 1:]:
                reference_lat = sum(
                    lat for _lon, lat in first["geo_polygon"] + second["geo_polygon"]
                ) / (len(first["geo_polygon"]) + len(second["geo_polygon"]))
                projected_a = _project_polygon(first["geo_polygon"], reference_lat)
                projected_b = _project_polygon(second["geo_polygon"], reference_lat)
                overlap = _clip_polygon(projected_a, projected_b)
                overlap_area = abs(_signed_area(overlap)) if len(overlap) >= 3 else 0.0
                area_a = abs(_signed_area(projected_a))
                area_b = abs(_signed_area(projected_b))
                ratio = overlap_area / max(1.0, min(area_a, area_b))
                # Every pair, including RMA, must share a real geographic
                # footprint. Never compare unrelated pages merely because one is RMA.
                if ratio < MIN_OVERLAP_RATIO:
                    continue
                result = _compare_overlap(first, second, overlap, reference_lat)
                pair_results.append((first["filename"], second["filename"], ratio, result))
                first_name, second_name = first["filename"], second["filename"]
                first_rma, second_rma = _is_rma_item(first), _is_rma_item(second)
                for name, partner, is_rma in (
                    (first_name, second_name, first_rma),
                    (second_name, first_name, second_rma),
                ):
                    row = reports[name]
                    row["candidate_count"] += 1
                    if ratio >= MIN_OVERLAP_RATIO:
                        row["overlap_count"] += 1
                    row["partners"].append(partner)
                    row["pair_metrics"].append(
                        f"{partner}: overlap={ratio:.1%}, matches={result['matches']}, "
                        f"inliers={result['inliers']}, median={result['median_error_m']}, "
                        f"P90={result['p90_error_m']}, "
                        f"inlier_ratio={result.get('inlier_ratio')}, "
                        f"spread={result.get('spread_ratio')}"
                    )
                    if result["compatible"] is True:
                        row["compatible_count"] += 1
                    elif result["compatible"] is False:
                        # A mixed RMA/local-chart pair contributes to RMA consensus.
                        # The local chart is reviewed only if the RMA is independently
                        # supported by a majority of its strong background matches.
                        if not (first_rma != second_rma and not is_rma):
                            row["review_count"] += 1
                            if first_rma == second_rma:
                                row["reasons"].append(f"{partner}: {result['reason']}")
                    else:
                        # Record inconclusive comparisons for every chart type.
                        row["uncertain_count"] += 1

        # Provisional inclusion: weak or indeterminate evidence is neutral.
        # Exclude only when at least two independent chart families strongly conflict.
        items_by_name = {item["filename"]: item for item in items}
        conflict_support = {item["filename"]: set() for item in items}
        conflict_partners = {item["filename"]: [] for item in items}
        for first_name, second_name, _ratio, result in pair_results:
            if result["compatible"] is not False:
                continue
            first_item, second_item = items_by_name[first_name], items_by_name[second_name]
            conflict_support[first_name].add(_independence_key(second_item))
            conflict_support[second_name].add(_independence_key(first_item))
            conflict_partners[first_name].append(second_name)
            conflict_partners[second_name].append(first_name)

        accepted_names: set[str] = set()
        MIN_INDEPENDENT_CONFLICT_GROUPS = 2
        for item in items:
            name = item["filename"]
            row = reports[name]
            support = conflict_support[name]
            if len(support) >= MIN_INDEPENDENT_CONFLICT_GROUPS:
                flagged.add(name)
                row["reasons"].append(
                    f"{len(support)} bağımsız chart ailesinden güçlü GeoRef çelişkisi: "
                    + ", ".join(conflict_partners[name])
                )
            else:
                accepted_names.add(name)
                if support:
                    row["reasons"].append(
                        "Tek bağımsız aileden çelişki var; ikinci bağımsız doğrulama olmadığından sayfa geçici olarak korundu."
                    )
                elif row["uncertain_count"]:
                    row["reasons"].append(
                        "Sonuçsuz karşılaştırmalar ret nedeni sayılmadı; sayfa geçici olarak korundu."
                    )
                elif row["overlap_count"] == 0:
                    row["reasons"].append("Coğrafi ROI kesişimi yok; GeoRef sayfası geçici olarak korundu.")
                else:
                    row["reasons"].append("Güçlü çelişki saptanmadı; GeoRef sayfası geçici olarak korundu.")

        accepted = [item for item in items if item["filename"] in accepted_names]
        for name in flagged:
            reports[name]["status"] = "REVIEW"
        for item in accepted:
            reports[item["filename"]]["status"] = (
                "OK_NO_OVERLAP" if reports[item["filename"]]["overlap_count"] == 0 else "OK"
            )

        page_count = _write_reference_geopdf(accepted, reference_pdf_path)

        # Close every source PDF before moving files; Windows may lock open documents.
        for item in items:
            if not item["doc_closed"]:
                item["doc"].close()
                item["doc_closed"] = True

        review_dir.mkdir(parents=True, exist_ok=True)
        for filename, reason in invalid:
            source = geopdf_dir / filename
            if source.is_file():
                _move_to_review(source, review_dir)
        for filename in flagged:
            source = geopdf_dir / filename
            if source.is_file():
                _move_to_review(source, review_dir)

        report_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with report_csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow((
                "filename", "status", "candidate_count", "overlap_count", "compatible_count",
                "review_count", "uncertain_count", "overlap_partners", "pair_metrics", "review_reasons",
            ))
            for filename in filenames:
                row = reports[filename]
                writer.writerow((
                    filename, row["status"], row["candidate_count"], row["overlap_count"],
                    row["compatible_count"], row["review_count"], row["uncertain_count"],
                    " | ".join(row["partners"]), " | ".join(row["pair_metrics"]),
                    " | ".join(row["reasons"]),
                ))

        summary_path = reference_pdf_path.parent / "diagnostic_summary.txt"
        summary_path.write_text(
            f"Successful GeoPDF inputs: {len(filenames)}\n"
            f"Reference GeoPDF pages: {page_count}\n"
            f"Moved to ROI review: {len(flagged) + len(invalid)}\n"
            f"Candidate pairs checked (geographic ROI intersections only): {len(pair_results)}\n"
            f"Pair outcomes: compatible={sum(1 for _, _, _, result in pair_results if result['compatible'] is True)}, "
            f"conflicting={sum(1 for _, _, _, result in pair_results if result['compatible'] is False)}, "
            f"indeterminate={sum(1 for _, _, _, result in pair_results if result['compatible'] is None)}\n"
            f"Background matching: text spans excluded; SIFT scale-tolerant matching when available.\\n"
            f"Aerodrome Diagram pairs use dark runway/taxiway geometry features.\\n"
            f"Decision: provisional inclusion; exclude only with >= 2 independent strong-conflict chart families.\\n"
            f"Indeterminate comparisons are neutral and never cause exclusion.\\n"
            f"Visual match thresholds: >= {MIN_FEATURE_MATCHES} descriptor matches, "
            f">= {MIN_RANSAC_INLIERS} RANSAC inliers, "
            f"inlier ratio >= {MIN_INLIER_RATIO:.0%}, spread >= {MIN_SPREAD_RATIO:.0%}; "
            f"GeoRef median <= {MAX_OVERLAP_ERROR_M:.0f} m, P90 <= {MAX_OVERLAP_P90_M:.0f} m\\n",
            encoding="utf-8",
        )
        return [reports[name] for name in filenames]
    finally:
        for item in items:
            if not item["doc_closed"]:
                item["doc"].close()
                item["doc_closed"] = True
