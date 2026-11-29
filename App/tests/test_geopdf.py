from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geopdf import write_geopdf


class GeoPdfGenerationTests(unittest.TestCase):
    def _grid(self):
        # Stage 02 line tuple:
        # position, start, end, label, decimal_value, hemisphere, slope, center
        return {
            "LAT": [
                (100.0, 120.0, 280.0, "40 00 00 N", 40.0, "N", 0.0, 150.0),
                (300.0, 120.0, 280.0, "39 58 00 N", 39.9666666667, "N", 0.0, 150.0),
            ],
            "LONG": [
                (80.0, 150.0, 350.0, "029 00 00 E", 29.0, "E", 0.0, 200.0),
                (220.0, 150.0, 350.0, "029 02 00 E", 29.0333333333, "E", 0.0, 200.0),
            ],
            "CALCULATED": [],
            "calculation": None,
        }

    def test_geopdf_uses_actual_rotated_page_dimensions(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rotated.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=400, height=300)
            page.set_rotation(90)
            doc.save(path)
            doc.close()

            result = write_geopdf(
                path,
                {"width": 300.0, "height": 400.0},
                self._grid(),
                datum_epsg=4326,
            )
            self.assertEqual(result["page_width"], 300.0)
            self.assertEqual(result["page_height"], 400.0)
            self.assertEqual(result["control_points"], 4)

            reader = PdfReader(str(path))
            page = reader.pages[0]
            self.assertIn("/VP", page)
            viewport = page["/VP"][0].get_object()
            self.assertEqual([float(v) for v in viewport["/BBox"]], [0.0, 0.0, 400.0, 300.0])
            measure = viewport["/Measure"].get_object()
            self.assertEqual(measure["/GCS"].get_object()["/EPSG"], 4326)
            self.assertEqual(len(measure["/LPTS"]), 8)
            self.assertEqual(len(measure["/GPTS"]), 8)
            # Visible (80,100) must map to unrotated PDF user space (100,220).
            self.assertAlmostEqual(float(measure["/LPTS"][0]), 100.0 / 400.0, places=6)
            self.assertAlmostEqual(float(measure["/LPTS"][1]), 1.0 - 220.0 / 300.0, places=6)

    def test_rejects_insufficient_grid_intersections(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "insufficient.pdf"
            doc = pymupdf.open()
            doc.new_page(width=400, height=300)
            doc.save(path)
            doc.close()
            grid = self._grid()
            grid["LAT"] = grid["LAT"][:1]
            with self.assertRaisesRegex(ValueError, "en az 4 grid kesişimi"):
                write_geopdf(path, {"width": 400.0, "height": 300.0}, grid, datum_epsg=4326)


if __name__ == "__main__":
    unittest.main()
