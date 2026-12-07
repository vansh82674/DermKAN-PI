"""Builds a clean academic PDF (DermKAN_PI_Paper.pdf) from paper_draft.md using ReportLab."""

from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _clean_md_inline(text: str) -> str:
    """Converts basic Markdown bold/italic/code/math to ReportLab XML tags."""
    text = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    # Inline code `...`
    text = re.sub(r"`([^`]+)`", r'<font face="Courier" size="9">\1</font>', text)
    # Bold **...**
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    # Italic *...*
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    # Clean LaTeX inline $...$ -> readable plain/italic math
    text = text.replace("$\\rightarrow$", "→").replace("\\rightarrow", "→")
    text = text.replace("\\times", "×").replace("\\odot", "⊙").replace("\\sigma", "σ")
    text = text.replace("\\lambda_b", "λ_b").replace("\\lambda_c", "λ_c")
    text = text.replace("\\lambda_a", "λ_a").replace("\\lambda_r", "λ_r")
    text = text.replace("\\mathcal{L}", "L").replace("\\mathcal{R}", "R").replace("\\mathcal{P}", "P")
    text = text.replace("\\mathbb{R}", "R").replace("\\in", "∈").replace("\\pm", "±")
    text = text.replace("\\hat{q}^*", "q̂*").replace("\\hat{Y}", "Ŷ").replace("\\hat{B}", "B̂").replace("\\hat{U}", "Û")
    text = re.sub(r"\$([^$]+)\$", r"<i>\1</i>", text)
    return text


def build_pdf(
    md_path: Path = Path("paper_draft.md"),
    out_pdf: Path = Path("DermKAN_PI_Paper.pdf"),
    fig_path: Path = Path("research_project.jpg"),
) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PaperTitle",
        parent=styles["Title"],
        fontName="Times-Bold",
        fontSize=15,
        leading=19,
        alignment=TA_CENTER,
        spaceAfter=10,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontName="Times-Bold",
        fontSize=12,
        leading=15,
        spaceBefore=10,
        spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontName="Times-Bold",
        fontSize=10.5,
        leading=14,
        spaceBefore=7,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=10,
        leading=13.5,
        alignment=TA_JUSTIFY,
        spaceAfter=5,
    )
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=16,
        firstLineIndent=-10,
        spaceAfter=3,
    )
    eq_style = ParagraphStyle(
        "Equation",
        parent=body_style,
        fontName="Times-Italic",
        alignment=TA_CENTER,
        spaceBefore=4,
        spaceAfter=6,
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Times-Italic",
        fontSize=9,
        leading=11.5,
        alignment=TA_CENTER,
        spaceAfter=8,
    )

    story = []
    i = 0
    in_eq = False
    eq_buf = []

    while i < len(lines):
        line = lines[i].rstrip()

        # Skip author note blockquote & horizontal rules
        if line.startswith("> ") or line.strip() == "---" or not line.strip():
            i += 1
            continue

        # Display math $$...$$
        if line.strip().startswith("$$"):
            if line.strip().endswith("$$") and len(line.strip()) > 4:
                eq_text = line.strip()[2:-2].strip()
                story.append(Paragraph(_clean_md_inline(f"${eq_text}$"), eq_style))
            else:
                in_eq = not in_eq
                if not in_eq and eq_buf:
                    story.append(Paragraph(_clean_md_inline("$" + " ".join(eq_buf) + "$"), eq_style))
                    eq_buf = []
            i += 1
            continue
        if in_eq:
            eq_buf.append(line.strip())
            i += 1
            continue

        # Markdown table
        if line.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            # Parse header + data rows (skip separator row ---)
            parsed = []
            for idx_t, tl in enumerate(table_lines):
                if idx_t == 1 and set(tl.replace("|", "").replace(":", "").replace("-", "").strip()) == set():
                    continue
                cells = [c.strip().replace("**", "") for c in tl.strip("|").split("|")]
                parsed.append(cells)

            if parsed:
                col_w = (letter[0] - 1.3 * inch) / len(parsed[0])
                t = Table(parsed, colWidths=[col_w] * len(parsed[0]), repeatRows=1)
                t.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("FONTSIZE", (0, 0), (-1, -1), 7.0),
                            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                            ("ALIGN", (0, 0), (0, -1), "LEFT"),
                            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6f9")]),
                            ("TOPPADDING", (0, 0), (-1, -1), 3),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                        ]
                    )
                )
                story.append(Spacer(1, 4))
                story.append(t)
                story.append(Spacer(1, 6))
            continue

        # Headings
        if line.startswith("# "):
            story.append(Paragraph(_clean_md_inline(line[2:].strip()), title_style))
            story.append(Paragraph("Proposed Research Manuscript — ISIC 2016 Experimental Draft", caption_style))
            if fig_path.is_file():
                max_w = letter[0] - 1.4 * inch
                story.append(RLImage(str(fig_path), width=max_w, height=max_w * 0.52))
                story.append(
                    Paragraph(
                        "Figure 1: DermKAN-PI proposed architecture, dual-stream Mamba bottleneck, and 5-term training objective.",
                        caption_style,
                    )
                )
        elif line.startswith("## "):
            story.append(Paragraph(_clean_md_inline(line[3:].strip()), h1_style))
        elif line.startswith("### "):
            story.append(Paragraph(_clean_md_inline(line[4:].strip()), h2_style))
        elif re.match(r"^(\d+\.|- )\s+", line):
            story.append(Paragraph(_clean_md_inline(line), bullet_style))
        else:
            story.append(Paragraph(_clean_md_inline(line), body_style))

        i += 1

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="DermKAN-PI Research Paper",
    )
    doc.build(story)
    print(f"Generated {out_pdf} ({out_pdf.stat().st_size} bytes)")


if __name__ == "__main__":
    build_pdf()
