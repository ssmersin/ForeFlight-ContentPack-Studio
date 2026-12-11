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


MIN_OVERLAP_RATIO = 0.01
MIN_FEATURE_MATCHES = 8
MAX_OVERLAP_ERROR_M = 250.0
MAX_OVERLAP_P90_M = 500.0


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


def _render_roi(page: pymupdf.Page, roi: pymupdf.Rect):
    scale = 1.5
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=roi, alpha=False)
    image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image, roi.width / pix.width, roi.height / pix.height


def _compare_overlap(first: dict, second: dict,
                     overlap_polygon: list[tuple[float, float]],
                     reference_lat: float | None = None) -> dict:
    """Compare visual features inside the common geographic ROI, then compare their GeoPDF positions."""
    image_a, sx_a, sy_a = _render_roi(first["page"], first["roi"])
    image_b, sx_b, sy_b = _render_roi(second["page"], second["roi"])
    orb = cv2.ORB_create(nfeatures=6000, scaleFactor=1.2, nlevels=8)
    key_a, desc_a = orb.detectAndCompute(image_a, None)
    key_b, desc_b = orb.detectAndCompute(image_b, None)
    if desc_a is None or desc_b is None:
        return {"compatible": None, "matches": 0, "inliers": 0,
                "median_error_m": None, "p90_error_m": None,
                "reason": "Görüntü özellikleri karşılaştırma için yetersiz; uyumluluk belirsiz."}

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(desc_a, desc_b, k=2)
    good = [m for pair in pairs if len(pair) == 2
            for m, n in [pair] if m.distance < 0.78 * n.distance]
    errors = []
    for match in good:
        ka, kb = key_a[match.queryIdx].pt, key_b[match.trainIdx].pt
        ax = first["roi"].x0 + ka[0] * sx_a
        ay = first["roi"].y0 + ka[1] * sy_a
        bx = second["roi"].x0 + kb[0] * sx_b
        by = second["roi"].y0 + kb[1] * sy_b
        geo_a = _geo_at(first["transform"], ax, ay)
        geo_b = _geo_at(second["transform"], bx, by)
        projected_a = _project_polygon([geo_a], reference_lat)[0]
        projected_b = _project_polygon([geo_b], reference_lat)[0]
        if not (_point_in_polygon(projected_a, overlap_polygon)
                and _point_in_polygon(projected_b, overlap_polygon)):
            continue
        errors.append(_distance_m(geo_a, geo_b))

    inliers = [value for value in errors if value <= MAX_OVERLAP_ERROR_M]
    median_error = float(np.median(inliers)) if inliers else None
    p90_error = float(np.percentile(inliers, 90)) if inliers else None
    compatible = None
    if len(inliers) >= MIN_FEATURE_MATCHES:
        compatible = (
            median_error is not None and median_error <= MAX_OVERLAP_ERROR_M
            and p90_error is not None and p90_error <= MAX_OVERLAP_P90_M
        )
    reason = "" if compatible is True else (
        "Yeterli bağımsız eşleşme bulunamadı; uyumluluk belirsiz."
        if compatible is None else
        f"Ortak alan uyumu uyuşmuyor: eşleşme={len(inliers)}, "
        f"medyan={median_error if median_error is not None else 'N/A'} m, "
        f"P90={p90_error if p90_error is not None else 'N/A'} m."
    )
    return {
        "compatible": compatible,
        "matches": len(good),
        "inliers": len(inliers),
        "median_error_m": median_error,
        "p90_error_m": p90_error,
        "reason": reason,
    }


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
                "filename", "status", "overlap_count", "compatible_count",
                "review_count", "overlap_partners", "pair_metrics", "review_reasons",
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
                "compatible_count": 0, "review_count": 0,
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
                "roi": roi, "transform": transform,
            }
            item["geo_polygon"] = _roi_polygon(item)
            item["doc_closed"] = False
            items.append(item)
            reports[filename] = {
                "filename": filename, "status": "OK", "overlap_count": 0,
                "compatible_count": 0, "review_count": 0,
                "partners": [], "reasons": [], "pair_metrics": [],
            }
        except Exception as exc:
            if doc is not None and not any(item["doc"] is doc for item in items):
                doc.close()
            invalid.append((filename, f"{type(exc).__name__}: {exc}"))
            reports[filename] = {
                "filename": filename, "status": "REVIEW", "overlap_count": 0,
                "compatible_count": 0, "review_count": 0,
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
                if ratio < MIN_OVERLAP_RATIO:
                    continue
                result = _compare_overlap(first, second, overlap, reference_lat)
                pair_results.append((first["filename"], second["filename"], ratio, result))
                for name in (first["filename"], second["filename"]):
                    row = reports[name]
                    row["overlap_count"] += 1
                    partner = second["filename"] if name == first["filename"] else first["filename"]
                    row["partners"].append(partner)
                    row["pair_metrics"].append(
                        f"{partner}: overlap={ratio:.1%}, matches={result['matches']}, "
                        f"inliers={result['inliers']}, median={result['median_error_m']}, "
                        f"P90={result['p90_error_m']}"
                    )
                    if result["compatible"] is True:
                        row["compatible_count"] += 1
                    elif result["compatible"] is False:
                        row["review_count"] += 1
                        row["reasons"].append(
                            f"{second['filename'] if name == first['filename'] else first['filename']}: {result['reason']}"
                        )

        # Pair failures do not condemn both charts. Keep a unique largest
        # mutually-compatible subset within each connected overlap group.
        overlap_graph = {item["filename"]: set() for item in items}
        compatible_graph = {item["filename"]: set() for item in items}
        for first_name, second_name, _ratio, result in pair_results:
            overlap_graph[first_name].add(second_name)
            overlap_graph[second_name].add(first_name)
            if result["compatible"] is True:
                compatible_graph[first_name].add(second_name)
                compatible_graph[second_name].add(first_name)

        def maximum_clique(nodes: set[str]) -> tuple[set[str], bool]:
            best: set[str] = set()
            best_size = 0
            tied = False

            def search(chosen: set[str], candidates: set[str]) -> None:
                nonlocal best, best_size, tied
                if len(chosen) + len(candidates) < best_size:
                    return
                if not candidates:
                    size = len(chosen)
                    if size > best_size:
                        best, best_size, tied = set(chosen), size, False
                    elif size == best_size and size:
                        tied = True
                    return
                ordered = sorted(candidates, key=lambda n: len(compatible_graph[n] & candidates), reverse=True)
                while ordered:
                    node = ordered.pop(0)
                    if node not in candidates:
                        continue
                    search(chosen | {node}, candidates & compatible_graph[node])
                    candidates.remove(node)
                    if len(chosen) + len(candidates) < best_size:
                        break

            search(set(), set(nodes))
            return best, tied

        visited: set[str] = set()
        accepted_names: set[str] = set()
        for start in overlap_graph:
            if start in visited or not overlap_graph[start]:
                continue
            component, stack = set(), [start]
            while stack:
                node = stack.pop()
                if node in component:
                    continue
                component.add(node)
                stack.extend(overlap_graph[node] - component)
            visited.update(component)
            clique, tied = maximum_clique(component)
            if len(clique) >= 2 and not tied:
                accepted_names.update(clique)
                for name in component - clique:
                    flagged.add(name)
                    reports[name]["reasons"].append(
                        "Örtüşme grubunda tekil en büyük tutarlı alt grubun dışında kaldı."
                    )
            else:
                flagged.update(component)
                for name in component:
                    reports[name]["reasons"].append(
                        "Örtüşme grubunda güvenilir ve tekil bir uyum uzlaşısı kurulamadı."
                    )

        accepted_names.update(name for name, neighbors in overlap_graph.items() if not neighbors)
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
                "filename", "status", "overlap_count", "compatible_count",
                "review_count", "overlap_partners", "pair_metrics", "review_reasons",
            ))
            for filename in filenames:
                row = reports[filename]
                writer.writerow((
                    filename, row["status"], row["overlap_count"],
                    row["compatible_count"], row["review_count"],
                    " | ".join(row["partners"]), " | ".join(row["pair_metrics"]),
                    " | ".join(row["reasons"]),
                ))

        summary_path = reference_pdf_path.parent / "diagnostic_summary.txt"
        summary_path.write_text(
            f"Successful GeoPDF inputs: {len(filenames)}\n"
            f"Reference GeoPDF pages: {page_count}\n"
            f"Moved to ROI review: {len(flagged) + len(invalid)}\n"
            f"Overlapping pairs checked: {len(pair_results)}\n"
            f"Overlap feature-match thresholds: >= {MIN_FEATURE_MATCHES} inliers, "
            f"median <= {MAX_OVERLAP_ERROR_M:.0f} m, P90 <= {MAX_OVERLAP_P90_M:.0f} m\n",
            encoding="utf-8",
        )
        return [reports[name] for name in filenames]
    finally:
        for item in items:
            if not item["doc_closed"]:
                item["doc"].close()
                item["doc_closed"] = True
