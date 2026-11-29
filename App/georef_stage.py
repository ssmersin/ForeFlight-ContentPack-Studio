from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Iterable

import pymupdf

from aerodrome_grid_diagnostic import detect_page_grid_candidates
from geopdf import write_geopdf
from orientation_turn import _collect_text_lines


def _diagnostic_image(page, grid, target: Path) -> None:
    """Render the grid overlay from the already-open Stage 01 page."""
    width, height = float(page.rect.width), float(page.rect.height)
    derotation = page.derotation_matrix

    def raw(x, y):
        return pymupdf.Point(x, y) * derotation

    def line(p1, p2, color, dashed=False):
        page.draw_line(raw(*p1), raw(*p2), color=color, width=1.4,
                       dashes="[5 3] 0" if dashed else None, overlay=True)

    def extend(item, axis):
        fixed, _start, _end, _caption, _value, _hemisphere, slope, center = item[:8]
        if axis == "LAT":
            return (0.0, fixed + slope * -center), (width, fixed + slope * (width-center))
        return (fixed + slope * -center, 0.0), (fixed + slope * (height-center), height)

    def label(item, axis, color):
        p1, _ = extend(item, axis)
        point = (5.0, max(10.0, p1[1]-4.0)) if axis == "LAT" else (p1[0]+3.0, 22.0)
        page.insert_text(raw(*point), item[3], fontsize=7, color=color,
                         rotate=page.rotation % 360, overlay=True)

    for axis, color in (("LAT", (1, 0, 0)), ("LONG", (0, 0.25, 1))):
        for item in grid[axis]:
            line(*extend(item, axis), color)
            label(item, axis, color)
    calc = grid.get("calculation")
    if calc:
        for item in grid["CALCULATED"]:
            axis = calc["axis"]
            line(*extend(item, axis), (0.1, 0.65, 0.1), calc.get("step") == "half")
            label(item, axis, (0.1, 0.65, 0.1))
    note = (f"GRID LAT={len(grid['LAT'])} LONG={len(grid['LONG'])} "
            f"CALCULATED={len(grid['CALCULATED'])} LABELS={len(grid['labels'])}")
    page.insert_text(raw(6, 9), note, fontsize=7, color=(0.55, 0, 0.55),
                     rotate=page.rotation % 360, overlay=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(target)


def run_georef_stage(
    rotation_dir: Path,
    success_dir: Path,
    review_dir: Path,
    diagnostic_dir: Path,
    charts: Iterable[object],
    diagnostics: bool = True,
):
    """Stage 02: detect grid and build GeoPDF while the Stage 01 source page stays open."""
    success_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = rotation_dir / "roi_manifest.json"
    records = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    results = []

    for chart in charts:
        if str(getattr(chart, "procedure", "")).strip().upper() != "AERODROME DIAGRAM":
            continue
        filename = str(getattr(chart, "filename", ""))
        source = rotation_dir / filename
        record = records.get(filename, {})
        roi_data = record.get("roi")
        if not source.is_file() or not roi_data:
            continue

        grid_summary = {}
        status = "review_required"
        error = None
        temp_pdf = source.with_name(f".{source.stem}.georef.tmp.pdf")
        try:
            doc = pymupdf.open(source)
            try:
                page = doc[0]
                roi = pymupdf.Rect(roi_data["x0"], roi_data["y0"], roi_data["x1"], roi_data["y1"])
                grid = detect_page_grid_candidates(page, roi)
                text = " ".join(line["text"] for line in _collect_text_lines(page, page.rect))
                datum = 4326 if re.search(r"\\bWGS[\\s-]*84\\b|EPSG\\s*:?\\s*4326", text, re.I) else None
                grid["datum_epsg"] = datum
                grid_summary = {
                    "LAT": len(grid["LAT"]), "LONG": len(grid["LONG"]),
                    "CALCULATED": len(grid["CALCULATED"]), "labels": len(grid["labels"]),
                    "calculation": grid["calculation"],
                    "lat_lines": [(round(x[0], 2), x[3], x[4]) for x in grid["LAT"]],
                    "long_lines": [(round(x[0], 2), x[3], x[4]) for x in grid["LONG"]],
                    "calculated_lines": [(round(x[0], 2), x[3], x[4]) for x in grid["CALCULATED"]],
                }
                if diagnostics:
                    _diagnostic_image(page, grid, diagnostic_dir / f"{Path(filename).stem}_grid-diagnostic.png")
                # Keep the Stage 01 PDF open. GeoPDF metadata is built from an in-memory
                # copy of that exact page; the source page is not reopened or rotated.
                temp_pdf.write_bytes(doc.tobytes(garbage=4, deflate=True))
                georef = write_geopdf(
                    temp_pdf,
                    {"width": float(page.rect.width), "height": float(page.rect.height)},
                    grid,
                    datum_epsg=datum,
                )
                grid_summary["georeferencing"] = {"status": "success", **georef}
                status = "success"
            finally:
                doc.close()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            grid_summary["georeferencing"] = {"status": "review_required", "error": error}
        finally:
            temp_pdf.unlink(missing_ok=True)

        destination_dir = success_dir if status == "success" else review_dir
        destination = destination_dir / filename
        if status == "success":
            shutil.move(str(temp_pdf), str(destination)) if temp_pdf.exists() else shutil.move(str(source), str(destination))
        else:
            shutil.move(str(source), str(destination))
        record["grid"] = grid_summary
        record["georef_status"] = status
        records[filename] = record
        results.append((filename, status, grid_summary.get("georeferencing", {})))

    if records:
        (diagnostic_dir / "georef_manifest.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return results
