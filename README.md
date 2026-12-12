# ForeFlight Content Pack Studio — Python project

This stage is a **document-analysis and chart-page export core**, not a user-interface implementation.

## Open in Visual Studio 2026

Open \`ForeFlight-ContentPack-Studio.sln\` from the repository root. The solution contains the Python project in \`App/\`.

Use Visual Studio's **Python Environments** window to create/select the project's Python environment. Install \`App/requirements.txt\` into that environment. The export engine uses PyMuPDF for ordinary PDF pages and pypdf for widget appearance flattening and GeoPDF-safe page copying.

## PDF text engine

The sample FLIP PDF uses embedded/custom character maps that require Poppler's \`pdftotext\` for reliable text extraction. The application checks for Poppler and, if missing, automatically downloads the Windows package, verifies its SHA-256 checksum, and installs it under \`App/tools/poppler\` on first use. No manual PS1 upload or separate installation step is required.

## Workflow

Set the source PDF path in the Visual Studio project's **Debug > Script Arguments** property, or run the project with a PDF path argument. For example:

\`\`\`text
D:\\ForeFlight\\Kitap.pdf
\`\`\`

The application:

1. Reads the document type and effective date range from page 1.
2. Analyzes chart pages and writes \`HEDEF/Initial/chart_manifest.csv\`.
3. Exports every detected chart page as a separate, one-page PDF into the same \`HEDEF/Initial/\` folder.
4. Replaces an existing export with the same generated filename when rerun.\n5. Runs the established ROI/orientation logic as the isolated `01-Rotation` stage; this stage does not perform grid detection or GeoPDF conversion.
6. Runs aerodrome grid detection and GeoPDF creation in the dedicated Stage 02 process. The Stage 01 PDF remains open while the grid is detected and a memory copy is converted to GeoPDF.
7. Routes validated GeoPDFs to `02-GeoREF`, unsuccessful or incomplete cases to `02-Georef-Kontrol`, and writes grid overlay images plus `georef_manifest.json` to `02-GeoPDF-Diagnostic` when `--diagnostic` is enabled.\nThe writer currently supports explicitly verified WGS 84 (EPSG:4326) only and never silently assumes a datum.
8. Uses only successful GeoPDFs and their saved ROI bounds for validation. Background matching excludes PDF text spans, dark procedure overlays/RMA rings, and blank paper. SIFT is used for scale-tolerant feature matching when available, with ORB as a compatibility fallback. Ordinary chart pairs are compared when their GeoRef areas overlap. RMA sheets are identified from chart category/procedure metadata, but follow the same geographic-overlap rule as every other ROI: unrelated regions are never compared. Feature detection and matching are clipped to the exact shared geographic polygon in both pages, and feature-spread thresholds are measured against that shared footprint rather than the full ROI. An RMA is accepted only when independent background matches within real shared footprints reach a positive consensus; contradictory local charts are sent to review only when the RMA reference itself is supported. Uncertain RMA candidates and incompatible ordinary chart pairs are routed to `02-ROI-Kontrol`.
9. Builds `02-ROI-Diagnostic/ROI-Diagnostic.pdf` with one clipped, independently georeferenced page per accepted ROI, and writes `HEDEF/roi_diagnostic_manifest.csv` plus a short summary. The CSV includes candidate, compatible, review, and uncertain comparison counts.

Filenames are derived from the cover's effective-to date (for example, \`01 MAR 2027\` becomes \`MAR2027\`). The PDF page number in the manifest is the source document's 1-based page number.

## PDF preservation strategy

- **Ordinary PDFs:** PyMuPDF copies vector page content. Visible form/widget appearances (such as FLIP's top navigation tabs and home icon) are flattened into the page as vector form XObjects. Their interactive actions and links are not retained because their destinations refer to the original multi-page publication.
- **GeoPDFs:** Before export, the source is checked for page \`/VP\`, \`/Measure\`, \`/LGIDict\`, and catalog \`/LGIDict\` structures. GeoPDF pages use pypdf object copying rather than page rewriting/rasterization; detected page-level geospatial dictionaries are checked in the exported file. Catalog-level \`/LGIDict\` is copied as well.

The current \`Kitap.pdf\` sample follows the ordinary-PDF path. Its page artwork and visible navigation widget appearances were compared against the source. The GeoPDF path is covered by a synthetic preservation test; representative real-world GeoPDFs are still required for broader validation.

## Output

Default output folder: \`HEDEF/Initial/\`

- \`chart_manifest.csv\`
- One PDF per chart page, using the filename in the manifest

Unresolved pages are listed in the console and cause exit code \`3\`; successful analysis/export with no unresolved pages returns \`0\`.


## Regression tests and test package

The Windows GitHub Actions workflow `ROI and RMA regression test package` runs the complete `App/tests` unittest suite on pushes to `main`. It covers background masking, PDF text exclusion, scale-different background matching, RMA metadata classification, unverified candidates, RMA consensus, and local-chart outlier routing.

When all tests pass, the workflow publishes one source test package as a GitHub Actions artifact for 14 days. The artifact contains the Python application and pinned requirements; it is a portable source package, not a compiled executable.
