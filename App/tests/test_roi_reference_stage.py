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

    def test_incompatible_overlap_moves_both_ambiguous_pages_to_review(self):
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
            self.assertEqual({row["status"] for row in results}, {"REVIEW"})
            self.assertTrue((review / "A.pdf").is_file())
            self.assertTrue((review / "B.pdf").is_file())
            self.assertFalse((geopdf / "A.pdf").exists())
            self.assertFalse((geopdf / "B.pdf").exists())
            self.assertFalse(output.exists())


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

    def test_rma_candidate_is_compared_without_geographic_overlap(self):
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
            compare.assert_called_once()
            self.assertEqual({row["status"] for row in results}, {"REVIEW"})
            with report.open(encoding="utf-8-sig", newline="") as stream:
                rows = {row["filename"]: row for row in csv.DictReader(stream)}
            self.assertEqual(rows["RMA.pdf"]["candidate_count"], "1")
            self.assertEqual(rows["RMA.pdf"]["overlap_count"], "0")

if __name__ == "__main__":
    unittest.main()
