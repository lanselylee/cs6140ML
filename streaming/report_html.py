"""Self-contained HTML copy of the mBERT report (figures embedded) for sharing.

  python streaming/report_html.py --out ~/Desktop/mBERT_Final_Report.html
"""
import argparse
import base64
import re
from pathlib import Path

import markdown

F = Path("results/phase2/final")
CSS = """body{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:1000px;margin:40px auto;padding:0 24px;color:#191919;line-height:1.55}
table{border-collapse:collapse;margin:12px 0;font-size:13px}th,td{border:1px solid #ddd;padding:4px 8px;text-align:left}
th{background:#f4f4f4}code{background:#f4f4f4;padding:1px 4px;border-radius:3px;font-size:90%}pre{background:#f4f4f4;padding:12px;overflow-x:auto}
img{max-width:100%}blockquote{border-left:4px solid #f2a600;margin:0;padding:4px 16px;background:#fffaf0}h2{border-bottom:1px solid #eee;padding-bottom:4px;margin-top:36px}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(F / "mBERT_Final_Report.html"))
    args = ap.parse_args()
    body = markdown.markdown((F / "mBERT_Final_Report.md").read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
    body = re.sub(r'src="(figures/[^"]+\.png)"',
                  lambda m: f'src="data:image/png;base64,{base64.b64encode((F / m.group(1)).read_bytes()).decode()}"', body)
    html = (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>mBERT Final Experimental Report</title>'
            f'<style>{CSS}</style></head><body>{body}</body></html>')
    Path(args.out).expanduser().write_text(html, encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
