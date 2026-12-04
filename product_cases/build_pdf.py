"""Build docs/product_cases/product_landing_cases.pdf from the markdown case file."""

from __future__ import annotations

import re
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "product_cases" / "product_landing_cases.md"
OUT = ROOT / "docs" / "product_cases" / "product_landing_cases.pdf"
FONT = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"


class CasePDF(FPDF):
    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("WQ", size=9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, f"{self.page_no()}", align="C")


def _strip_md(line: str) -> str:
    line = re.sub(r"^#+\s*", "", line)
    line = re.sub(r"\*\*([^*]+)\*\*", r"\1", line)
    line = re.sub(r"`([^`]+)`", r"\1", line)
    line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
    # keep CJK font happy: normalize a few symbols
    repl = {
        "×": "x",
        "→": "->",
        "⇒": "=>",
        "≤": "<=",
        "≥": ">=",
        "—": "-",
        "–": "-",
        "·": "-",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
    }
    for a, b in repl.items():
        line = line.replace(a, b)
    # drop TeX fragments lightly
    line = re.sub(r"\$([^$]+)\$", r"\1", line)
    line = line.replace("\\,", " ").replace("\\;", " ")
    return line.rstrip()


def build(md_path: Path = MD, out_path: Path = OUT) -> Path:
    text = md_path.read_text(encoding="utf-8")
    pdf = CasePDF(format="A4")
    pdf.set_margins(18, 18, 18)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_font("WQ", fname=FONT)
    pdf.add_page()
    pdf.set_font("WQ", size=16)
    pdf.multi_cell(pdf.epw, 10, "产品落地 Case 合集")
    pdf.set_font("WQ", size=10)
    pdf.set_text_color(80, 80, 80)
    pdf.multi_cell(
        pdf.epw,
        6,
        "Counterfactual graph attribution / FSDS+ST diffusion / Search-Fraud RCA / PO data selection",
    )
    pdf.ln(4)
    pdf.set_text_color(0, 0, 0)

    in_code = False
    for raw in text.splitlines():
        if raw.strip().startswith("```"):
            in_code = not in_code
            continue
        if raw.strip() == "---":
            pdf.ln(2)
            continue
        line = _strip_md(raw)
        if not line.strip():
            pdf.ln(2)
            continue
        if raw.startswith("# "):
            continue  # title already printed
        pdf.set_x(pdf.l_margin)
        if raw.startswith("## "):
            pdf.ln(3)
            pdf.set_font("WQ", size=13)
            pdf.multi_cell(pdf.epw, 8, line)
            pdf.set_font("WQ", size=10)
            continue
        if raw.startswith("### "):
            pdf.ln(2)
            pdf.set_font("WQ", size=11)
            pdf.multi_cell(pdf.epw, 7, line)
            pdf.set_font("WQ", size=10)
            continue
        pdf.set_x(pdf.l_margin)
        if in_code or raw.startswith("    ") or raw.startswith("|"):
            pdf.set_font("WQ", size=8)
            pdf.multi_cell(pdf.epw, 4.5, line[:200])
            pdf.set_font("WQ", size=10)
            continue
        pdf.multi_cell(pdf.epw, 5.5, line)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out_path))
    return out_path


def main() -> None:
    path = build()
    print(path)


if __name__ == "__main__":
    main()
