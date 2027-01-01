#!/usr/bin/env python3
"""Build the single reference PDF from the project's Markdown docs.

    python tools/build_docs_pdf.py [--out 4K_Video_Comparator_Guide.pdf]

Combines README.md (the guide) with appendices - ENVIRONMENT_SETUP.md,
tools/opencv_cuda/README_OPENCV_CUDA.md and Useful_Guide.md - into one document
with a title page, a clickable table of contents and PDF bookmarks.

Needs pandoc (https://pandoc.org) and Chrome or Edge on the machine; no Python
packages beyond the standard library.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

APPENDICES = [
    ("A", "Environment setup (authoritative)", ROOT / "ENVIRONMENT_SETUP.md"),
    ("B", "OpenCV with CUDA: wheel, rebuild and benchmark", ROOT / "tools" / "opencv_cuda" / "README_OPENCV_CUDA.md"),
    ("C", "Architecture and internals guide", ROOT / "Useful_Guide.md"),
]

BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "google-chrome", "chromium", "chromium-browser", "microsoft-edge",
]

CSS = r"""
@page { size: A4; margin: 16mm 14mm 16mm 14mm; }
html { font-size: 10.2pt; }
body { font-family: "Segoe UI", Calibri, Arial, sans-serif; line-height: 1.45; color: #1d1d1f; max-width: none; margin: 0; }
h1, h2, h3, h4 { font-family: "Segoe UI Semibold", "Segoe UI", Arial, sans-serif; color: #0b3d63; line-height: 1.25; break-after: avoid; }
h1 { font-size: 21pt; border-bottom: 2.5px solid #0b3d63; padding-bottom: 4px; margin-top: 0; break-before: page; }
h2 { font-size: 14.5pt; border-bottom: 1px solid #c9d6e2; padding-bottom: 2px; margin-top: 20px; }
h3 { font-size: 12pt; margin-top: 16px; }
h4 { font-size: 10.8pt; margin-top: 12px; }
p, li { orphans: 3; widows: 3; }
a { color: #0a5bb5; text-decoration: none; }
code { font-family: Consolas, "Cascadia Mono", monospace; font-size: 8.8pt; background: #f2f4f7; padding: 0 3px; border-radius: 3px; }
pre { background: #f5f7fa; border: 1px solid #dde3ea; border-left: 3px solid #0b3d63; border-radius: 4px; padding: 7px 9px;
      white-space: pre-wrap; word-break: break-word; overflow-wrap: anywhere; break-inside: avoid; font-size: 8.4pt; }
pre code { background: none; padding: 0; font-size: inherit; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 12px; font-size: 8.7pt; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th { background: #0b3d63; color: #fff; text-align: left; padding: 4px 6px; }
td { border: 1px solid #d5dde6; padding: 3.5px 6px; vertical-align: top; overflow-wrap: anywhere; }
tbody tr:nth-child(even) td { background: #f7f9fb; }
blockquote { border-left: 3px solid #e0a800; background: #fffaf0; margin: 8px 0; padding: 4px 10px; }
hr { border: none; border-top: 1px solid #c9d6e2; margin: 14px 0; }
/* Title page */
.titlepage { height: 245mm; display: flex; flex-direction: column; justify-content: center; text-align: center; break-after: page; }
.titlepage .t1 { font-size: 30pt; font-weight: 700; color: #0b3d63; margin-bottom: 6px; }
.titlepage .t2 { font-size: 13pt; color: #3b4b5c; margin-bottom: 26px; }
.titlepage .meta { font-size: 10pt; color: #5b6b7c; line-height: 1.7; }
.titlepage .box { margin: 26px auto 0; max-width: 150mm; text-align: left; font-size: 9.6pt; border: 1px solid #c9d6e2;
                  border-radius: 6px; padding: 10px 14px; background: #f7f9fb; }
/* Table of contents */
nav#TOC { break-after: page; }
nav#TOC::before { content: "Contents"; display: block; font-size: 21pt; font-weight: 700; color: #0b3d63;
                  border-bottom: 2.5px solid #0b3d63; padding-bottom: 4px; margin-bottom: 8px; }
nav#TOC ul { list-style: none; padding-left: 0; margin: 0; }
nav#TOC > ul > li { margin-top: 7px; font-weight: 600; }
nav#TOC ul ul { padding-left: 16px; font-weight: 400; }
nav#TOC ul ul li { margin: 1px 0; font-size: 9.4pt; }
header#title-block-header { display: none; }
"""


def _find_browser() -> str:
    for cand in BROWSER_CANDIDATES:
        path = cand if os.path.isabs(cand) else shutil.which(cand)
        if path and Path(path).exists():
            return path
    sys.exit("Chrome or Edge not found - install one, or print the generated HTML to PDF manually.")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def _demote_extra_h1(md: str) -> str:
    """Turn any remaining H1 into H2 so it can't break out of its appendix.

    Fenced code blocks are left untouched (their '#' lines are shell comments).
    """
    out, fence = [], None
    for line in md.splitlines():
        m = re.match(r"^\s*(`{3,}|~{3,})", line)
        if m:
            marker = m.group(1)[0]
            if fence is None:
                fence = marker
            elif fence == marker:
                fence = None
        elif fence is None and re.match(r"^#\s+", line):
            line = "#" + line
        out.append(line)
    return "\n".join(out) + "\n"


def _strip_first_h1(md: str) -> tuple[str, str]:
    lines = md.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("# "):
            return line[2:].strip(), "\n".join(lines[:i] + lines[i + 1:])
    return "", md


def _strip_manual_toc(md: str) -> str:
    """Remove the README's hand-written 'Table of contents' section (pandoc builds a global one)."""
    return re.sub(r"(?ms)^## Table of contents\s*\n.*?(?=^## |\Z)", "", md)


def build_markdown() -> str:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    _, readme_body = _strip_first_h1(readme)
    readme_body = _strip_manual_toc(readme_body)
    # README chapters are H2 already; give Part I its own H1 so the TOC nests cleanly.
    parts = ["# Part I - Guide\n", readme_body]
    for letter, title, path in APPENDICES:
        if not path.exists():
            print(f"warning: appendix {letter} missing: {path}", file=sys.stderr)
            continue
        _, body = _strip_first_h1(path.read_text(encoding="utf-8"))
        parts.append(f"\n# Appendix {letter} - {title}\n\n*Source file: `{path.relative_to(ROOT).as_posix()}`*\n")
        # The appendix's own H1 was stripped and replaced above, so its H2 chapters
        # already nest under "Appendix X"; only demote any stray extra H1s.
        parts.append(_demote_extra_h1(body))
    return "\n".join(parts)


def title_page_html() -> str:
    commit = _git("rev-parse", "--short", "HEAD") or "unknown"
    branch = _git("rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    today = _dt.date.today().isoformat()
    return f"""
<div class="titlepage">
  <div class="t1">4K Video Comparator</div>
  <div class="t2">Complete reference: setup from scratch, usage, troubleshooting, accuracy and internals</div>
  <div class="meta">Generated {today}<br>Repository: github.com/Namans12/4K-Video-Comparator<br>
  Built from branch <code>{branch}</code> (latest commit <code>{commit}</code>)</div>
  <div class="box"><b>How to use this document.</b> Part I is the README: purpose, quick start, step-by-step
  installation, moving to a new machine, the OpenCV CUDA decision, usage, every known breaking point with its fix,
  and what changed in this release. Appendix A is the authoritative environment setup, Appendix B the OpenCV CUDA
  wheel / rebuild guide with benchmarks, Appendix C the architecture map of the code base. Regenerate with
  <code>python tools/build_docs_pdf.py</code>.</div>
</div>
"""


def _fix_outline(pdf: Path) -> None:
    """Chromium's outline repeats a heading's text when the heading was moved to a new
    page ("Quick startQuick start"). Clean the bookmark titles if PyMuPDF is installed;
    otherwise leave the (still usable) outline as is."""
    try:
        import fitz  # PyMuPDF, optional
    except ImportError:
        return
    doc = fitz.open(pdf)
    toc = doc.get_toc(simple=False)
    changed = False
    for entry in toc:
        title = entry[1]
        # Chromium repeats the FIRST LINE of a heading that wraps or is moved to a new page:
        # "Quick startQuick start" or "<line 1><line 1><line 2>". Collapse the repeat.
        for k in range(len(title) // 2, 3, -1):
            if title[:k] == title[k:2 * k]:
                entry[1] = (title[:k] + (" " + title[2 * k:] if title[2 * k:] else "")).strip()
                changed = True
                break
    if changed:
        doc.set_toc(toc)
        tmp = pdf.with_suffix(".tmp.pdf")
        doc.save(tmp, garbage=3, deflate=True)
        doc.close()
        os.replace(tmp, pdf)
    else:
        doc.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "4K_Video_Comparator_Guide.pdf")
    ap.add_argument("--keep-html", action="store_true", help="also write the intermediate HTML next to the PDF")
    args = ap.parse_args()
    # Chrome resolves a relative --print-to-pdf path against ITS working directory, not ours.
    args.out = args.out.expanduser().resolve()

    pandoc = shutil.which("pandoc") or sys.exit("pandoc not found - install from https://pandoc.org/installing.html")
    browser = _find_browser()

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "combined.md").write_text(build_markdown(), encoding="utf-8")
        (tdp / "style.css").write_text(CSS, encoding="utf-8")
        (tdp / "title.html").write_text(title_page_html(), encoding="utf-8")
        html = tdp / "guide.html"
        subprocess.run(
            [pandoc, str(tdp / "combined.md"), "-f", "gfm", "-t", "html5", "--standalone",
             "--toc", "--toc-depth=2", "--metadata", "title=4K Video Comparator - Reference",
             "--metadata", "lang=en", "--include-before-body", str(tdp / "title.html"),
             "--css", "style.css", "--embed-resources", "-o", str(html)],
            check=True, cwd=tdp,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             "--generate-pdf-document-outline", f"--print-to-pdf={args.out}", html.as_uri()],
            check=True, capture_output=True, timeout=180,
        )
        if args.keep_html:
            shutil.copy2(html, args.out.with_suffix(".html"))

    _fix_outline(args.out)

    size_kb = args.out.stat().st_size // 1024
    print(f"wrote {args.out} ({size_kb} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
