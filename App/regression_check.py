from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pymupdf

from aerodrome_geopdf import _georef_method, _roi_for_current_page
from aerodrome_grid_diagnostic import detect_page_grid_candidates
from tick_grid import detect_tick_grid_candidates

# ---------------------------------------------------------------------------
# Gerileme (regression) kontrolu -- "duzelttigimiz hatalar geri geliyor mu?"
#
#   python regression_check.py --init     # gorsel olarak DOGRULADIGINIZ sonuclari "altin dosya" olarak dondurur
#   python regression_check.py            # her degisiklikten sonra: sayilar altin dosyayla karsilastirilir
#
# Girdi: HEDEF/01-Rotation + HEDEF/roi_manifest.json (gercek hat ciktilari). Altin dosya: HEDEF/grid_golden.json.
# Karsilastirilan: her sayfa icin LAT / LONG / hesaplanan cizgi sayisi. Dusus = GERILEME (cikis kodu 1).
# ---------------------------------------------------------------------------


def measure(hedef: Path) -> dict[str, dict]:
    first_dir = hedef / "01-Rotation"
    manifest = hedef / "roi_manifest.json"
    records = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    out: dict[str, dict] = {}
    for filename, rec in sorted(records.items()):
        method = _georef_method(str(rec.get("procedure", "")), str(rec.get("category", "")))
        source = first_dir / filename
        if not method or not source.is_file() or not rec.get("roi"):
            continue
        with pymupdf.open(source) as doc:
            page = doc[0]
            try:
                roi = _roi_for_current_page(rec, page.rect)
                grid = (detect_page_grid_candidates if method == "lines" else detect_tick_grid_candidates)(page, roi)
                out[filename] = {"method": method, "LAT": len(grid["LAT"]), "LONG": len(grid["LONG"]),
                                 "CALC": len(grid["CALCULATED"])}
            except Exception as exc:  # noqa: BLE001
                out[filename] = {"method": method, "error": f"{type(exc).__name__}: {exc}"}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="LAT/LONG tespit sayilarini altin dosyayla karsilastir.")
    parser.add_argument("--init", action="store_true", help="mevcut sonuclari altin dosya olarak kaydet")
    parser.add_argument("--hedef", type=Path, default=Path(__file__).resolve().parent.parent / "HEDEF")
    args = parser.parse_args()
    golden_path = args.hedef / "grid_golden.json"
    current = measure(args.hedef)
    if args.init:
        golden_path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{len(current)} sayfa altin dosyaya yazildi: {golden_path}")
        return 0
    if not golden_path.is_file():
        print(f"Altin dosya yok: {golden_path}  (once --init ile dogrulanmis sonuclari dondurun)")
        return 2
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    bad = 0
    for name in sorted(set(golden) | set(current)):
        g, c = golden.get(name), current.get(name)
        label = name if len(name) <= 60 else name[:57] + "..."
        if c is None:
            print(f"EKSIK     {label}: altin dosyada var, bu calistirmada yok")
        elif g is None:
            print(f"YENI      {label}: LAT={c.get('LAT')} LONG={c.get('LONG')} (altin dosyada yok)")
        elif "error" in c:
            print(f"HATA      {label}: {c['error']}")
            bad += 1
        elif (c["LAT"] < g["LAT"]) or (c["LONG"] < g["LONG"]):
            print(f"GERILEME  {label}: LAT {g['LAT']}->{c['LAT']}  LONG {g['LONG']}->{c['LONG']}")
            bad += 1
        elif (c["LAT"], c["LONG"]) != (g["LAT"], g["LONG"]):
            print(f"DEGISTI   {label}: LAT {g['LAT']}->{c['LAT']}  LONG {g['LONG']}->{c['LONG']}")
    print("Gerileme yok." if not bad else f"{bad} sayfada GERILEME/HATA var.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())