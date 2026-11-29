from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import georef_stage


class GeoRefStageTests(unittest.TestCase):
    def test_stage02_routes_success_and_failure_without_reopening_source_for_grid(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rotation = root / "01-Rotation"
            success = root / "02-GeoREF"
            review = root / "02-Georef-Kontrol"
            diagnostic = root / "02-GeoPDF-Diagnostic"
            rotation.mkdir()
            for name in ("GOOD.pdf", "BAD.pdf"):
                doc = pymupdf.open()
                doc.new_page(width=400, height=300)
                doc.save(rotation / name)
                doc.close()
            (root / "roi_manifest.json").write_text(json.dumps({
                name: {"roi": {"x0": 10, "y0": 10, "x1": 390, "y1": 290}}
                for name in ("GOOD.pdf", "BAD.pdf")
            }), encoding="utf-8")
            charts = [
                SimpleNamespace(filename="GOOD.pdf", procedure="AERODROME DIAGRAM"),
                SimpleNamespace(filename="BAD.pdf", procedure="AERODROME DIAGRAM"),
            ]
            grid = {"LAT": [], "LONG": [], "CALCULATED": [], "labels": [], "calculation": None}
            real_open = pymupdf.open
            source_opens = []

            def fake_geopdf(path, geometry, candidates, datum_epsg=None):
                if path.name.startswith(".BAD"):
                    raise ValueError("test failure")
                return {"control_points": 4, "rms_meters_approx": 1.0}

            def tracked_open(path, *args, **kwargs):
                if Path(path).name in {"GOOD.pdf", "BAD.pdf"}:
                    source_opens.append(Path(path).name)
                return real_open(path, *args, **kwargs)

            with (
                patch.object(georef_stage.pymupdf, "open", side_effect=tracked_open),
                patch.object(georef_stage, "detect_page_grid_candidates", return_value=grid),
                patch.object(georef_stage, "_collect_text_lines", return_value=[]),
                patch.object(georef_stage, "write_geopdf", side_effect=fake_geopdf),
            ):
                results = georef_stage.run_georef_stage(
                    rotation, success, review, diagnostic, charts, diagnostics=False
                )

            self.assertEqual(source_opens.count("GOOD.pdf"), 1)
            self.assertEqual(source_opens.count("BAD.pdf"), 1)
            self.assertTrue((success / "GOOD.pdf").is_file())
            self.assertTrue((review / "BAD.pdf").is_file())
            self.assertFalse((rotation / "GOOD.pdf").exists())
            self.assertFalse((rotation / "BAD.pdf").exists())
            self.assertEqual([item[1] for item in results], ["success", "review_required"])
            self.assertTrue((root / "georef_manifest.json").is_file())
            self.assertFalse((diagnostic / "georef_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()