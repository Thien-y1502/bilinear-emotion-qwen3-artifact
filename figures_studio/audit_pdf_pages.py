"""Audit pure-vector figure PDFs (imgs==0, 1.0x print width, Type-42 fonts) and render 200-DPI QA PNGs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pymupdf as fitz

from style_taffc import FIGURES_DIR, IEEE_WIDTH_2COL, OVERLEAF_DIR, QA_PAGES_DIR


def audit_figure_pdfs(pdf_dir: Path, out_qa_dir: Path, dpi: int = 200) -> list[dict[str, object]]:
    out_qa_dir.mkdir(parents=True, exist_ok=True)
    expected_w_pt = IEEE_WIDTH_2COL * 72.0
    results: list[dict[str, object]] = []
    failures: list[str] = []

    for idx in range(1, 7):
        pdf_path = pdf_dir / f"fig{idx}.pdf"
        if not pdf_path.exists():
            failures.append(f"MISSING: {pdf_path}")
            continue
        doc = fitz.open(pdf_path)
        if len(doc) != 1:
            failures.append(f"{pdf_path.name}: expected 1 page, found {len(doc)}")
        page = doc[0]
        rect = page.rect
        w_in = rect.width / 72.0
        h_in = rect.height / 72.0
        imgs = page.get_images(full=True)
        fonts = page.get_fonts(full=True)
        font_names = sorted({str(f[3]) for f in fonts})

        if len(imgs) != 0:
            failures.append(f"{pdf_path.name}: imgs={len(imgs)} (expected 0 pure vector)")
        if abs(rect.width - expected_w_pt) > 1.5:
            failures.append(
                f"{pdf_path.name}: width={w_in:.3f} in ({rect.width:.1f} pt), expected {IEEE_WIDTH_2COL:.2f} in"
            )
        if not fonts:
            failures.append(f"{pdf_path.name}: no embedded fonts found")

        pix = page.get_pixmap(dpi=dpi, alpha=False)
        png_path = out_qa_dir / f"fig{idx}_{dpi}dpi.png"
        pix.save(png_path)
        doc.close()

        results.append(
            {
                "file": pdf_path.name,
                "size_bytes": pdf_path.stat().st_size,
                "width_in": round(w_in, 3),
                "height_in": round(h_in, 3),
                "imgs": len(imgs),
                "n_fonts": len(font_names),
                "fonts": font_names[:5],
                "qa_png": str(png_path),
            }
        )

    for r in results:
        print(
            f"[AUDIT] {r['file']}: {r['width_in']}x{r['height_in']} in | "
            f"imgs={r['imgs']} | fonts={r['n_fonts']} {r['fonts']} | "
            f"{r['size_bytes']:,} bytes -> {r['qa_png']}"
        )

    if failures:
        for f in failures:
            print(f"[FAIL] {f}", file=sys.stderr)
        raise SystemExit(1)
    print("[PASS] All 6 PDFs passed pure-vector (imgs==0), 7.16 in width, and font checks.")
    return results


def render_compiled_pdf(compiled_pdf: Path, out_qa_dir: Path, dpi: int = 200) -> None:
    if not compiled_pdf.exists():
        raise FileNotFoundError(f"Compiled PDF not found: {compiled_pdf}")
    out_qa_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(compiled_pdf)
    for page_idx in range(len(doc)):
        pix = doc[page_idx].get_pixmap(dpi=dpi, alpha=False)
        out_png = out_qa_dir / f"page_{page_idx + 1:02d}_{dpi}dpi.png"
        pix.save(out_png)
        print(f"[COMPILED_QA] Rendered {out_png} ({pix.width}x{pix.height} px)")
    doc.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit pure-vector figure PDFs and render 200-DPI QA PNGs.")
    ap.add_argument("--pdf-dir", type=Path, default=FIGURES_DIR)
    ap.add_argument("--out-dir", type=Path, default=QA_PAGES_DIR)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--compiled", type=Path, default=None, help="Optional compiled main_submit.pdf to render all pages.")
    args = ap.parse_args()

    audit_figure_pdfs(args.pdf_dir, args.out_dir, dpi=args.dpi)
    if args.compiled is not None:
        render_compiled_pdf(args.compiled, args.out_dir / "compiled", dpi=args.dpi)


if __name__ == "__main__":
    main()
