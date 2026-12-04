"""REPORT.md -> REPORT.pdf (Markdown -> HTML with images inlined -> headless Chromium print).

    python tools/make_pdf.py
"""

import base64
import os
import re
import shutil
import subprocess
import tempfile

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSS = """
body { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45;
       max-width: 100%; margin: 0; color: #111; }
h1 { font-size: 20pt; margin: 0 0 4pt; } h2 { font-size: 14pt; border-bottom: 1px solid #bbb;
     padding-bottom: 2pt; margin-top: 18pt; } h3 { font-size: 12pt; margin-top: 12pt; }
table { border-collapse: collapse; margin: 6pt 0; font-size: 8.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 2pt 5pt; } th { background: #eee; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.5pt; background: #f4f4f4; }
pre { background: #f4f4f4; padding: 6pt; font-size: 7.5pt; white-space: pre-wrap; word-break: break-all;
      page-break-inside: avoid; }
img { max-width: 92%; display: block; margin: 6pt auto; page-break-inside: avoid; }
@page { size: Letter; margin: 16mm 15mm; }
"""


def inline_images(html):
    def repl(m):
        path = os.path.join(ROOT, m.group(1))
        with open(path, "rb") as handle:
            data = base64.b64encode(handle.read()).decode()
        return 'src="data:image/png;base64,%s"' % data
    return re.sub(r'src="([^"]+\.png)"', repl, html)


def main():
    with open(os.path.join(ROOT, "REPORT.md"), encoding="utf-8") as handle:
        body = markdown.markdown(handle.read(), extensions=["tables", "fenced_code"])
    html = "<!doctype html><html><head><meta charset='utf-8'><style>%s</style></head><body>%s</body></html>" % (
        CSS, inline_images(body))
    # snap Chromium can only read and write under $HOME
    tmp = tempfile.mkdtemp(dir=os.path.expanduser("~"))
    try:
        src, out = os.path.join(tmp, "report.html"), os.path.join(tmp, "report.pdf")
        with open(src, "w", encoding="utf-8") as handle:
            handle.write(html)
        subprocess.run(["chromium", "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        "--print-to-pdf=%s" % out, "file://%s" % src],
                       check=True, capture_output=True, timeout=120)
        shutil.copy(out, os.path.join(ROOT, "REPORT.pdf"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("wrote", os.path.join(ROOT, "REPORT.pdf"))


if __name__ == "__main__":
    main()
