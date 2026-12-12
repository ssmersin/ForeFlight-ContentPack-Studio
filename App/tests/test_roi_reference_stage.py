from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aerodrome_geopdf import write_geopdf
import roi_reference_stage


class RoiReferenceStageTests(unittest.TestCase):
    def _make_geopdf(self, path: Path, longitude_offset: float = 0.0) -> None:
        source_path = path.with_name(path.stem + "_source.pdf")
        doc = pymupdf.open()
        page = doc.new_page(width=400, height=300)
        for x in range(20, 390, 20):
            page.draw_line((x, 20), (x, 280), color=(0, 0, 0), width=0.7)
        for y in range(20, 290, 20):
            page.draw_line((20, y), (390, y), color=(0, 0, 0), width=0.7)
        for x in range(35, 380, 35):
            page.draw_circle((x, (x * 7) % 250 + 25), 3, color=(0, 0, 0), fill=(0, 0, 0))
        doc.save(source_path)
        doc.close()
        fit = {
            "lon_coef": np.asarray([0.001, 0.0, 29.0 + longitude_offset]),
            "lat_coef": np.asarray([0.0, -0.001, 41.0]),
        }
        write_geopdf(source_path, path, fit)

    def test_geo_transform_reads_existing_geopdf_viewport(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.pdf"
            self._make_geopdf(path)
            transform = roi_reference_stage._geo_transform(path)
            lon, lat = roi_reference_stage._geo_at(transform, 100, 100)
            self.assertAlmostEqual(lon, 29.1, places=5)
            self.assertAlmostEqual(lat, 40.9, places=5)

    def test_polygon_clipping_detects_common_roi(self):
        first = [(0, 0), (10, 0), (10, 10), (0, 10)]
        second = [(5, 0), (15, 0), (15, 10), (5, 10)]
        overlap = roi_reference_stage._clip_polygon(first, second)
        self.assertAlmostEqual(abs(roi_reference_stage._signed_area(overlap)), 50.0)

    def test_compatible_rois_are_combined_as_individually_georeferenced_pages(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            geopdf = root / "02-GeoPDF"
            geopdf.mkdir()
            for name in ("A.pdf", "B.pdf"):
                self._make_geopdf(geopdf / name)
            manifest = root / "roi_manifest.json"
            roi = {"x0": 50, "y0": 40, "x1": 350, "y1": 260}
            manifest.write_text(json.dumps({
                "A.pdf": {"roi": roi}, "B.pdf": {"roi": roi},
            }), encoding="utf-8")
            output = root / "02-ROI-Diagnostic" / "ROI-Diagnostic.pdf"
            review = root / "02-ROI-Kontrol"
            report = root / "roi_diagnostic_manifest.csv"
            with patch.object(roi_reference_stage, "_compare_overlap", return_value={
                "compatible": True, "matches": 30, "inliers": 20,
                "median_error_m": 2.0, "p90_error_m": 5.0, "reason": "",
            }):
                results = roi_reference_stage.run_roi_reference_stage(
                    geopdf, manifest, output, review, report,
                    successful_filenames=["A.pdf", "B.pdf"],
                )
            self.assertEqual(len(results), 2)
            self.assertTrue(output.is_file())
            reference = pymupdf.open(output)
            try:
                self.assertEqual(reference.page_count, 2)
            finally:
                reference.close()
            self.assertTrue((geopdf / "A.pdf").is_file())
            self.assertTrue((geopdf / "B.pdf").is_file())
            with report.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({row["status"] for row in rows}, {"OK"})

    def test_reference_geopdf_appends_complete_source_page_without_crop(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "asymmetric_source.pdf"
            geopdf = root / "asymmetric.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=400, height=300)
            page.insert_text((28, 42), "TOP LEFT", fontsize=18, color=(1, 0, 0))
            page.insert_text((265, 270), "BOTTOM RIGHT", fontsize=18, color=(0, 0, 1))
            page.draw_line((45, 55), (355, 245), color=(0, 0.6, 0), width=3)
            page.draw_rect(pymupdf.Rect(70, 80, 330, 220), color=(0, 0, 0), width=1.5)
            doc.save(source)
            doc.close()
            fit = {
                "lon_coef": np.asarray([0.001, 0.0, 29.0]),
                "lat_coef": np.asarray([0.0, -0.001, 41.0]),
            }
            write_geopdf(source, geopdf, fit)
            source_doc = pymupdf.open(geopdf)
            try:
                item = {
                    "filename": geopdf.name,
                    "source": geopdf,
                    "doc": source_doc,
                    "page": source_doc[0],
                    "roi": pymupdf.Rect(35, 30, 365, 285),
                    "transform": roi_reference_stage._geo_transform(geopdf),
                }
                output = root / "ROI-Diagnostic.pdf"
                self.assertEqual(roi_reference_stage._write_reference_geopdf([item], output), 1)
                merged = pymupdf.open(output)
                try:
                    self.assertEqual(merged.page_count, 1)
                    self.assertAlmostEqual(merged[0].rect.width, source_doc[0].rect.width, places=2)
                    self.assertAlmostEqual(merged[0].rect.height, source_doc[0].rect.height, places=2)
                    self.assertEqual(merged[0].rotation, source_doc[0].rotation)
                    self.assertEqual(
                        merged[0].get_pixmap(alpha=False).samples,
                        source_doc[0].get_pixmap(alpha=False).samples,
                    )
                finally:
                    merged.close()
            finally:
                source_doc.close()

    def test_single_pair_conflict_keeps_both_pages_provisional(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            geopdf = root / "02-GeoPDF"
            geopdf.mkdir()
            for name in ("A.pdf", "B.pdf"):
                self._make_geopdf(geopdf / name)
            manifest = root / "roi_manifest.json"
            roi = {"x0": 50, "y0": 40, "x1": 350, "y1": 260}
            manifest.write_text(json.dumps({
                "A.pdf": {"roi": roi}, "B.pdf": {"roi": roi},
            }), encoding="utf-8")
            output = root / "02-ROI-Diagnostic" / "ROI-Diagnostic.pdf"
            review = root / "02-ROI-Kontrol"
            report = root / "roi_diagnostic_manifest.csv"
            with patch.object(roi_reference_stage, "_compare_overlap", return_value={
                "compatible": False, "matches": 18, "inliers": 2,
                "median_error_m": 900.0, "p90_error_m": 1200.0,
                "reason": "test mismatch",
            }):
                results = roi_reference_stage.run_roi_reference_stage(
                    geopdf, manifest, output, review, report,
                    successful_filenames=["A.pdf", "B.pdf"],
                )
            self.assertEqual({row["status"] for row in results}, {"OK"})
            self.assertTrue((geopdf / "A.pdf").is_file())
            self.assertTrue((geopdf / "B.pdf").is_file())
            self.assertFalse((review / "A.pdf").exists())
            self.assertFalse((review / "B.pdf").exists())
            self.assertTrue(output.is_file())


    def test_group_consensus_keeps_consistent_pair_and_reviews_outlier(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            geopdf = root / "02-GeoPDF"
            geopdf.mkdir()
            for name in ("A.pdf", "B.pdf", "C.pdf"):
                self._make_geopdf(geopdf / name)
            manifest = root / "roi_manifest.json"
            roi = {"x0": 50, "y0": 40, "x1": 350, "y1": 260}
            manifest.write_text(json.dumps({
                "A.pdf": {"roi": roi}, "B.pdf": {"roi": roi}, "C.pdf": {"roi": roi},
            }), encoding="utf-8")
            output = root / "02-ROI-Diagnostic" / "ROI-Diagnostic.pdf"
            review = root / "02-ROI-Kontrol"
            report = root / "roi_diagnostic_manifest.csv"

            def compare(first, second, _overlap, reference_lat=None):
                compatible = {first["filename"], second["filename"]} == {"B.pdf", "C.pdf"}
                return {
                    "compatible": compatible, "matches": 30, "inliers": 20 if compatible else 1,
                    "median_error_m": 2.0 if compatible else 900.0,
                    "p90_error_m": 5.0 if compatible else 1200.0,
                    "reason": "test mismatch" if not compatible else "",
                }

            with patch.object(roi_reference_stage, "_compare_overlap", side_effect=compare):
                results = roi_reference_stage.run_roi_reference_stage(
                    geopdf, manifest, output, review, report,
                    successful_filenames=["A.pdf", "B.pdf", "C.pdf"],
                )

            statuses = {row["filename"]: row["status"] for row in results}
            self.assertEqual(statuses, {"A.pdf": "REVIEW", "B.pdf": "OK", "C.pdf": "OK"})
            self.assertTrue((review / "A.pdf").is_file())
            self.assertTrue((geopdf / "B.pdf").is_file())
            self.assertTrue((geopdf / "C.pdf").is_file())
            reference = pymupdf.open(output)
            try:
                self.assertEqual(reference.page_count, 2)
            finally:
                reference.close()


    def test_radar_minimum_altitudes_diagram_is_rma(self):
        item = {
            "filename": "LTAG_Diagram_FLIP 20-10 RADAR MINIMUM ALTITUDES.pdf",
            "metadata": {
                "category": "Diagram",
                "procedure": "RADAR MINIMUM ALTITUDES",
            },
        }
        self.assertTrue(roi_reference_stage._is_rma_item(item))

    def test_rma_candidate_without_geographic_overlap_is_not_compared(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            geopdf = root / "02-GeoPDF"
            geopdf.mkdir()
            for name, offset in (("RMA.pdf", 0.0), ("APPROACH.pdf", 2.0)):
                self._make_geopdf(geopdf / name, longitude_offset=offset)
            manifest = root / "roi_manifest.json"
            roi = {"x0": 50, "y0": 40, "x1": 350, "y1": 260}
            manifest.write_text(json.dumps({
                "RMA.pdf": {"roi": roi, "category": "RMA"},
                "APPROACH.pdf": {"roi": roi, "category": "Approach"},
            }), encoding="utf-8")
            output = root / "02-ROI-Diagnostic" / "ROI-Diagnostic.pdf"
            review = root / "02-ROI-Kontrol"
            report = root / "roi_diagnostic_manifest.csv"
            mocked = {
                "compatible": False, "matches": 45, "inliers": 38,
                "median_error_m": 220000.0, "p90_error_m": 240000.0,
                "reason": "test mismatch",
            }
            with patch.object(roi_reference_stage, "_compare_overlap", return_value=mocked) as compare:
                results = roi_reference_stage.run_roi_reference_stage(
                    geopdf, manifest, output, review, report,
                    successful_filenames=["RMA.pdf", "APPROACH.pdf"],
                )
            compare.assert_not_called()
            statuses = {row["filename"]: row["status"] for row in results}
            self.assertEqual(statuses["RMA.pdf"], "OK_NO_OVERLAP")
            self.assertEqual(statuses["APPROACH.pdf"], "OK_NO_OVERLAP")
            self.assertTrue((geopdf / "RMA.pdf").is_file())
            self.assertTrue((geopdf / "APPROACH.pdf").is_file())
            self.assertFalse((review / "RMA.pdf").exists())
            self.assertFalse((review / "APPROACH.pdf").exists())
            with report.open(encoding="utf-8-sig", newline="") as stream:
                rows = {row["filename"]: row for row in csv.DictReader(stream)}
            self.assertEqual(rows["RMA.pdf"]["candidate_count"], "0")
            self.assertEqual(rows["RMA.pdf"]["overlap_count"], "0")
            self.assertEqual(rows["APPROACH.pdf"]["review_count"], "0")

    def test_single_rma_conflict_does_not_exclude_local_chart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            geopdf = root / "02-GeoPDF"
            geopdf.mkdir()
            for name, offset in (
                ("A.pdf", 0.0), ("B.pdf", 0.0001), ("C.pdf", 0.0002), ("RMA.pdf", 0.0003),
            ):
                self._make_geopdf(geopdf / name, longitude_offset=offset)
            manifest = root / "roi_manifest.json"
            roi = {"x0": 50, "y0": 40, "x1": 350, "y1": 260}
            manifest.write_text(json.dumps({
                name: {"roi": roi, "category": "RMA" if name == "RMA.pdf" else "Approach"}
                for name in ("A.pdf", "B.pdf", "C.pdf", "RMA.pdf")
            }), encoding="utf-8")
            output = root / "02-ROI-Diagnostic" / "ROI-Diagnostic.pdf"
            review = root / "02-ROI-Kontrol"
            report = root / "roi_diagnostic_manifest.csv"

            def compare(first, second, _overlap, reference_lat=None):
                names = {first["filename"], second["filename"]}
                if "RMA.pdf" not in names:
                    compatible = True
                else:
                    local = (names - {"RMA.pdf"}).pop()
                    compatible = local in {"A.pdf", "B.pdf"}
                return {
                    "compatible": compatible, "matches": 80, "inliers": 65,
                    "median_error_m": 20.0 if compatible else 220000.0,
                    "p90_error_m": 45.0 if compatible else 240000.0,
                    "reason": "test mismatch" if not compatible else "",
                }

            with patch.object(roi_reference_stage, "_compare_overlap", side_effect=compare):
                results = roi_reference_stage.run_roi_reference_stage(
                    geopdf, manifest, output, review, report,
                    successful_filenames=["A.pdf", "B.pdf", "C.pdf", "RMA.pdf"],
                )

            statuses = {row["filename"]: row["status"] for row in results}
            self.assertEqual(statuses["RMA.pdf"], "OK")
            self.assertEqual(statuses["A.pdf"], "OK")
            self.assertEqual(statuses["B.pdf"], "OK")
            self.assertEqual(statuses["C.pdf"], "OK")
            self.assertTrue((geopdf / "RMA.pdf").is_file())
            self.assertTrue((geopdf / "A.pdf").is_file())
            self.assertTrue((geopdf / "B.pdf").is_file())
            self.assertTrue((geopdf / "C.pdf").is_file())
            self.assertFalse((review / "C.pdf").exists())
            reference = pymupdf.open(output)
            try:
                self.assertEqual(reference.page_count, 4)
            finally:
                reference.close()

    def test_unverified_rma_candidate_is_reviewed_without_demoting_local_chart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            geopdf = root / "02-GeoPDF"
            geopdf.mkdir()
            for name, offset in (
                ("RMA.pdf", 0.0), ("APPROACH.pdf", 0.0001), ("APPROACH2.pdf", 0.0002),
            ):
                self._make_geopdf(geopdf / name, longitude_offset=offset)
            manifest = root / "roi_manifest.json"
            roi = {"x0": 50, "y0": 40, "x1": 350, "y1": 260}
            manifest.write_text(json.dumps({
                "RMA.pdf": {"roi": roi, "category": "RMA"},
                "APPROACH.pdf": {"roi": roi, "category": "Approach"},
                "APPROACH2.pdf": {"roi": roi, "category": "Approach"},
            }), encoding="utf-8")
            output = root / "02-ROI-Diagnostic" / "ROI-Diagnostic.pdf"
            review = root / "02-ROI-Kontrol"
            report = root / "roi_diagnostic_manifest.csv"

            def compare(first, second, _overlap, reference_lat=None):
                if "RMA.pdf" in {first["filename"], second["filename"]}:
                    return {
                        "compatible": None, "matches": 9, "inliers": 4,
                        "median_error_m": None, "p90_error_m": None,
                        "reason": "insufficient background evidence",
                    }
                return {
                    "compatible": True, "matches": 45, "inliers": 38,
                    "median_error_m": 20.0, "p90_error_m": 45.0, "reason": "",
                }

            with patch.object(roi_reference_stage, "_compare_overlap", side_effect=compare):
                results = roi_reference_stage.run_roi_reference_stage(
                    geopdf, manifest, output, review, report,
                    successful_filenames=["RMA.pdf", "APPROACH.pdf", "APPROACH2.pdf"],
                )
            statuses = {row["filename"]: row["status"] for row in results}
            self.assertEqual(statuses["RMA.pdf"], "OK")
            self.assertEqual(statuses["APPROACH.pdf"], "OK")
            self.assertEqual(statuses["APPROACH2.pdf"], "OK")
            with report.open(encoding="utf-8-sig", newline="") as stream:
                rows = {row["filename"]: row for row in csv.DictReader(stream)}
            self.assertEqual(rows["RMA.pdf"]["uncertain_count"], "2")
            self.assertEqual(rows["APPROACH.pdf"]["uncertain_count"], "1")
            self.assertEqual(rows["APPROACH2.pdf"]["uncertain_count"], "1")
            summary = (output.parent / "diagnostic_summary.txt").read_text(encoding="utf-8")
            self.assertIn("Pair outcomes: compatible=1, conflicting=0, indeterminate=2", summary)
            self.assertIn(">= 12 RANSAC inliers", summary)
            self.assertTrue((geopdf / "RMA.pdf").is_file())
            self.assertFalse((review / "RMA.pdf").exists())
            self.assertTrue((geopdf / "APPROACH.pdf").is_file())
            self.assertTrue((geopdf / "APPROACH2.pdf").is_file())

    def test_rma_detection_uses_chart_identity_not_banner_token(self):
        rma = {
            "filename": "LTAG_Diagram_FLIP 20-10 RADAR MINIMUM ALTITUDES.pdf",
            "metadata": {"category": "Diagram", "procedure": "RADAR MINIMUM ALTITUDES"},
        }
        approach = {
            "filename": "LTBT_Approach_FLIP 3-3 TACAN RWY 31R.pdf",
            "metadata": {
                "category": "Approach",
                "procedure": "TACAN RWY 31R",
                "header_badges": ["DIAGRAM", "APPROACH", "SID", "RMA"],
            },
        }
        self.assertTrue(roi_reference_stage._is_rma_item(rma))
        self.assertFalse(roi_reference_stage._is_rma_item(approach))

    def test_background_pixel_mask_excludes_dark_overlays_and_white_paper(self):
        rgb = np.full((100, 100, 3), (205, 175, 145), dtype=np.uint8)
        rgb[45:55, :] = (12, 12, 12)
        rgb[:10, :10] = (255, 255, 255)
        mask = roi_reference_stage._background_pixel_mask(rgb)
        self.assertEqual(int(mask[20, 20]), 255)
        self.assertEqual(int(mask[50, 50]), 0)
        self.assertEqual(int(mask[5, 5]), 0)

    def test_background_matching_accepts_same_map_at_different_scales(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            roi = pymupdf.Rect(40, 30, 360, 270)
            items = []
            scale_factor = 1.35

            for index, scale in enumerate((1.0, scale_factor), start=1):
                source = root / f"map_{index}_source.pdf"
                target = root / f"map_{index}.pdf"
                doc = pymupdf.open()
                page = doc.new_page(width=400, height=300)
                page.draw_rect(page.rect, color=(0.78, 0.68, 0.55), fill=(0.78, 0.68, 0.55))
                rng = np.random.default_rng(20261212)
                for _ in range(180):
                    x = float(rng.uniform(45, 355))
                    y = float(rng.uniform(35, 265))
                    px = 200 + (x - 200) * scale
                    py = 150 + (y - 150) * scale
                    radius = float(rng.uniform(3, 9)) * scale
                    color = tuple(float(v) for v in rng.uniform(0.35, 0.82, 3))
                    page.draw_circle((px, py), radius, color=color, fill=color, width=0.4)
                    if rng.random() < 0.5:
                        inner = tuple(max(0.05, min(0.95, v * 0.78)) for v in color)
                        page.draw_circle((px, py), radius * 0.48,
                                         color=inner, fill=inner, width=0.3)

                # Deliberately different foreground overlays must not drive the match.
                page.draw_circle((200, 150), 65 * scale, color=(0.02, 0.02, 0.02), width=2)
                page.draw_line((50, 150), (350, 150), color=(0.02, 0.02, 0.02), width=2)
                page.insert_text((80, 90), f"RMA {index} 8400 FT", fontsize=12, color=(0, 0, 0))
                doc.save(source)
                doc.close()

                if scale == 1.0:
                    fit = {
                        "lon_coef": np.asarray([0.001, 0.0, 29.0]),
                        "lat_coef": np.asarray([0.0, -0.001, 41.0]),
                    }
                else:
                    fit = {
                        "lon_coef": np.asarray([
                            0.001 / scale,
                            0.0,
                            29.0 + 0.001 * 200 * (1 - 1 / scale),
                        ]),
                        "lat_coef": np.asarray([
                            0.0,
                            -0.001 / scale,
                            41.0 + 0.001 * 150 * (1 / scale - 1),
                        ]),
                    }
                write_geopdf(source, target, fit)
                geo_doc = pymupdf.open(target)
                items.append({
                    "filename": target.name,
                    "doc": geo_doc,
                    "page": geo_doc[0],
                    "roi": roi,
                    "transform": roi_reference_stage._geo_transform(target),
                })
                items[-1]["geo_polygon"] = roi_reference_stage._roi_polygon(items[-1])

            try:
                reference_lat = sum(
                    lat for item in items for _lon, lat in item["geo_polygon"]
                ) / 8
                projected_a = roi_reference_stage._project_polygon(items[0]["geo_polygon"], reference_lat)
                projected_b = roi_reference_stage._project_polygon(items[1]["geo_polygon"], reference_lat)
                overlap = roi_reference_stage._clip_polygon(projected_a, projected_b)
                result = roi_reference_stage._compare_overlap(
                    items[0], items[1], overlap, reference_lat
                )
                self.assertTrue(result["compatible"], result["reason"])
                self.assertGreaterEqual(result["inliers"], roi_reference_stage.MIN_RANSAC_INLIERS)
                self.assertLessEqual(result["median_error_m"], roi_reference_stage.MAX_OVERLAP_ERROR_M)
                self.assertLessEqual(result["p90_error_m"], roi_reference_stage.MAX_OVERLAP_P90_M)
            finally:
                for item in items:
                    item["doc"].close()

    def test_aerodrome_diagram_detection_and_geometry_mask(self):
        item = {"filename": "LTAC_Aerodrome Diagram.pdf", "metadata": {"category": "Diagram"}}
        self.assertTrue(roi_reference_stage._is_aerodrome_diagram(item))
        doc = pymupdf.open()
        try:
            page = doc.new_page(width=120, height=100)
            page.draw_rect(page.rect, color=(1, 1, 1), fill=(1, 1, 1))
            page.draw_line((15, 50), (105, 50), color=(0, 0, 0), width=2)
            roi = pymupdf.Rect(0, 0, 120, 100)
            _gray, mask, sx, sy = roi_reference_stage._render_geometry_roi(page, roi)
            self.assertEqual(int(mask[int(50 / sy), int(60 / sx)]), 255)
        finally:
            doc.close()

    def test_text_span_regions_are_removed_from_background_mask(self):
        doc = pymupdf.open()
        try:
            page = doc.new_page(width=120, height=100)
            page.draw_rect(page.rect, color=(0.75, 0.65, 0.5), fill=(0.75, 0.65, 0.5))
            page.insert_text((20, 45), "TACAN RWY 31R", fontsize=12, color=(0, 0, 0))
            roi = pymupdf.Rect(0, 0, 120, 100)
            _gray, mask, sx, sy = roi_reference_stage._render_background_roi(page, roi)
            spans = [
                span for block in page.get_text("dict")["blocks"]
                for line in block.get("lines", [])
                for span in line.get("spans", [])
            ]
            self.assertTrue(spans)
            x0, y0, x1, y1 = spans[0]["bbox"]
            cx, cy = int(((x0 + x1) / 2) / sx), int(((y0 + y1) / 2) / sy)
            self.assertEqual(int(mask[cy, cx]), 0)
        finally:
            doc.close()


    def test_move_to_review_preserves_existing_file_on_name_collision(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_dir = root / "02-GeoPDF"
            review_dir = root / "02-ROI-Kontrol"
            source_dir.mkdir()
            review_dir.mkdir()
            source = source_dir / "CHART.pdf"
            original_review = review_dir / "CHART.pdf"
            source.write_bytes(b"new source")
            original_review.write_bytes(b"previous review")

            destination = roi_reference_stage._move_to_review(source, review_dir)

            self.assertEqual(destination, review_dir / "CHART__2.pdf")
            self.assertFalse(source.exists())
            self.assertEqual(original_review.read_bytes(), b"previous review")
            self.assertEqual(destination.read_bytes(), b"new source")


if __name__ == "__main__":
    unittest.main()
