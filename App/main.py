from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from cover_metadata import read_cover_metadata
from flip_parser import inspect_pdf
from pdf_splitter import split_chart_pages
from roi_orientation_pipeline import run_combined_roi_orientation_stage
from georef_stage import run_georef_stage
from roi_reference_stage import run_roi_reference_stage

#CLAUDE Denemesi
from aerodrome_geopdf import run_aerodrome_geopdf
#Claude Denemesi

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze a ForeFlight/TurAF FLIP PDF and export each chart page as a separate PDF."
    )
    parser.add_argument("pdf", type=Path, help="Source FLIP PDF")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "HEDEF" / "00-Initial",
        help="Folder for the manifest and initial chart PDFs (default: HEDEF/00-Initial)",
    )
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Export ROI and orientation diagnostic images",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source = args.pdf.expanduser().resolve()
    if not source.is_file():
        print(f"ERROR: PDF not found: {source}", file=sys.stderr)
        return 2

    hedef_root = Path(__file__).resolve().parent.parent / "HEDEF"
    initial_dir = args.output.expanduser().resolve()
    first_dir = hedef_root / "01-Rotation"
    diagnostic_dir = hedef_root / "01-Rotation-Diagnostic"
    turn_diag_dir = hedef_root / "01-Orientation-Diagnostic"

    try:
        metadata = read_cover_metadata(source)
        charts, unresolved = inspect_pdf(source, metadata.effective_date, metadata.document_type)
        initial_dir.mkdir(parents=True, exist_ok=True)
        manifest = initial_dir / "chart_manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(("pdf_page", "chart_number", "airport", "category", "procedure", "filename"))
            for chart in charts:
                writer.writerow((
                    chart.pdf_page, chart.chart_no, chart.airport,
                    chart.category, chart.procedure, chart.filename,
                ))

        generated = split_chart_pages(source, charts, initial_dir)
        (
            first_exports,
            diag_exports,
            turn_diag_exports,
            skipped_first,
            rotated_items,
        ) = run_combined_roi_orientation_stage(
            initial_dir=initial_dir,
            output_dir=first_dir,
            charts=charts,
            diagnostic=args.diagnostic,
            roi_diagnostic_dir=diagnostic_dir if args.diagnostic else None,
            orientation_diagnostic_dir=turn_diag_dir if args.diagnostic else None,
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"Document type : {metadata.document_type}")
    print(f"Effective     : {metadata.effective_from} TO {metadata.effective_to}")
    print(f"Filename date : {metadata.effective_date}")
    print(f"Chart pages   : {len(charts)}")
    print(f"PDF exports   : {len(generated)}")
    print(f"01-Rotation: {len(first_exports)} (skipped: {len(skipped_first)})")
    for name in skipped_first:
        print(f"00-INITIAL REMAINED (no closed frame): {name}")
    if args.diagnostic:
        print(f"01-Rotation-Diag: {len(diag_exports)}")
    #georef_results = run_georef_stage(
    #    rotation_dir=first_dir,
    #    success_dir=hedef_root / "02-GeoREF",
    #    review_dir=hedef_root / "02-Georef-Kontrol",
    #    diagnostic_dir=hedef_root / "02-GeoPDF-Diagnostic",
    #    charts=charts,
    #    diagnostics=True,
    #)
    #georef_ok = sum(1 for _, status, _ in georef_results if status == "success")
    #print(f"02-GeoREF: {georef_ok}")
    #print(f"02-Georef-Kontrol: {len(georef_results) - georef_ok}")
    #print(f"02-GeoPDF-Diagnostic: {len(list((hedef_root / '02-GeoPDF-Diagnostic').glob('*_grid-diagnostic.png')))}")
    #for name, status, details in georef_results:
    #    print(f"  {status.upper()} {name}: {details.get('error', details.get('control_points', ''))}")

    #Claude Denemesi
    geopdf_dir = hedef_root / "02-GeoPDF"
    geopdf_manifest = hedef_root / "geopdf_manifest.csv"
    geo_results = run_aerodrome_geopdf(
        first_dir, geopdf_dir, charts,
        diagnostic_dir=(hedef_root / "02-GeoPDF-Diagnostic") if args.diagnostic else None,
        manifest_output_path=geopdf_manifest,
    )
    geo_ok = sum(1 for _, rep in geo_results if rep["status"] == "OK")
    print(f"02-GeoPDF     : {geo_ok}/{len(geo_results)}  ({geopdf_manifest})")

    # 03: Compare overlapping successful GeoPDF ROI areas and build one multi-page reference GeoPDF.
    roi_reference_dir = hedef_root / "02-ROI-Diagnostic"
    roi_reference_pdf = roi_reference_dir / "ROI-Diagnostic.GeoPDF"
    roi_review_dir = hedef_root / "02-ROI-Kontrol"
    roi_report_csv = hedef_root / "roi_diagnostic_manifest.csv"
    try:
        roi_results = run_roi_reference_stage(
            geopdf_dir=geopdf_dir,
            roi_manifest_path=hedef_root / "roi_manifest.json",
            reference_pdf_path=roi_reference_pdf,
            review_dir=roi_review_dir,
            report_csv_path=roi_report_csv,
            successful_filenames=[
                name for name, rep in geo_results if rep.get("status") == "OK"
            ],
        )
    except Exception as exc:
        print(f"03-ROI REFERENCE ERROR: {type(exc).__name__}: {exc}")
        return 4
    roi_ok = sum(1 for row in roi_results if row["status"] in ("OK", "OK_NO_OVERLAP"))
    roi_review = sum(1 for row in roi_results if row["status"] == "REVIEW")
    print(f"03-ROI Reference: {roi_ok}/{len(roi_results)} accepted; {roi_review} review")
    print(f"ROI GeoPDF     : {roi_reference_pdf}")
    print(f"ROI CSV report : {roi_report_csv}")
    print(f"ROI review     : {roi_review_dir}")
    for name, rep in geo_results:
        if rep["status"] != "OK":
            print(f"  {rep['status']}: {name}")

    #Claude Denemesi

    print(f"Orientation rotated: {len(rotated_items)}")
    for fname, rot_deg, method in rotated_items:
        print(f"  ROTATED {rot_deg}° CW [{method}]: {fname}")
    if args.diagnostic:
        print(f"01-Orientation-Diag: {len(turn_diag_exports)}")
    print(f"Unresolved    : {len(unresolved)}")
    print(f"Initial folder: {initial_dir}")
    print(f"Stage 01 (Rotation) folder: {first_dir}")
    print(f"Chart manifest: {manifest.resolve()}")
    print(f"ROI manifest  : {(hedef_root / 'roi_manifest.json').resolve()}")
    for page_number, reason in unresolved:
        print(f"REVIEW page {page_number}: {reason}")
    return 0 if not unresolved else 3


if __name__ == "__main__":
    raise SystemExit(main())