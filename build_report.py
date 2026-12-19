#!/usr/bin/env python3
"""Render the Markdown project report as a polished PDF using ReportLab."""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def inline_markup(text: str) -> str:
    """Convert the small inline-Markdown subset used by the report."""
    text = html.escape(text, quote=False)
    text = re.sub(
        r"\[([^]]+)]\(([^)]+)\)",
        lambda match: f'<a href="{match.group(2)}" color="#1f5f99">{match.group(1)}</a>',
        text,
    )
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', text)
    return text


def parse_table(lines: list[str], styles: dict) -> Table:
    rows: list[list[Paragraph]] = []
    for index, line in enumerate(lines):
        if index == 1:
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        rows.append([Paragraph(inline_markup(cell), styles["table"]) for cell in cells])
    column_widths = [2.15 * inch, 1.1 * inch, 0.8 * inch, 1.35 * inch, 1.1 * inch]
    table = Table(rows, colWidths=column_widths, repeatRows=1, hAlign="CENTER")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#AAB7C4")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F9")]),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def build_styles() -> dict:
    sample = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ProjectTitle",
            parent=sample["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#17365D"),
            alignment=TA_CENTER,
            spaceAfter=18,
        ),
        "h1": ParagraphStyle(
            "Section",
            parent=sample["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=17,
            textColor=colors.HexColor("#17365D"),
            spaceBefore=14,
            spaceAfter=7,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "Subsection",
            parent=sample["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#315A7D"),
            spaceBefore=10,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=sample["BodyText"],
            fontName="Helvetica",
            fontSize=9.4,
            leading=13.2,
            textColor=colors.HexColor("#20262E"),
            alignment=4,
            spaceAfter=7,
        ),
        "meta": ParagraphStyle(
            "Metadata",
            parent=sample["BodyText"],
            fontSize=9.5,
            leading=13,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#465362"),
            spaceAfter=3,
        ),
        "code": ParagraphStyle(
            "Code",
            parent=sample["Code"],
            fontName="Courier",
            fontSize=8,
            leading=10.5,
            leftIndent=10,
            rightIndent=10,
            borderColor=colors.HexColor("#CDD6DF"),
            borderWidth=0.5,
            borderPadding=7,
            backColor=colors.HexColor("#F5F7F9"),
            spaceBefore=4,
            spaceAfter=8,
        ),
        "table": ParagraphStyle(
            "TableCell",
            parent=sample["BodyText"],
            fontSize=7.7,
            leading=9.4,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=sample["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=10,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#52606D"),
            spaceAfter=8,
        ),
    }


def markdown_story(source: Path, styles: dict) -> list:
    lines = source.read_text(encoding="utf-8").splitlines()
    story: list = []
    paragraph: list[str] = []
    code_lines: list[str] = []
    in_code = False
    index = 0

    def flush_paragraph() -> None:
        if paragraph:
            story.append(Paragraph(inline_markup(" ".join(paragraph)), styles["body"]))
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_paragraph()
            if in_code:
                story.append(Preformatted("\n".join(code_lines), styles["code"]))
                code_lines.clear()
                in_code = False
            else:
                in_code = True
            index += 1
            continue
        if in_code:
            code_lines.append(line)
            index += 1
            continue
        if stripped.startswith("|") and index + 1 < len(lines) and lines[index + 1].strip().startswith("|---"):
            flush_paragraph()
            table_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            story.append(parse_table(table_lines, styles))
            story.append(Spacer(1, 8))
            continue
        image_match = re.fullmatch(r"!\[([^]]+)]\(([^)]+)\)", stripped)
        if image_match:
            flush_paragraph()
            image_path = (source.parent / image_match.group(2)).resolve()
            graphic = Image(str(image_path))
            max_width, max_height = 7.0 * inch, 3.15 * inch
            scale = min(max_width / graphic.imageWidth, max_height / graphic.imageHeight)
            graphic.drawWidth = graphic.imageWidth * scale
            graphic.drawHeight = graphic.imageHeight * scale
            story.append(
                KeepTogether(
                    [
                        graphic,
                        Spacer(1, 3),
                        Paragraph(image_match.group(1), styles["caption"]),
                    ]
                )
            )
            index += 1
            continue
        if stripped.startswith("# "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped[2:]), styles["title"]))
        elif stripped.startswith("## "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped[3:]), styles["h1"]))
        elif stripped.startswith("### "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped[4:]), styles["h2"]))
        elif any(
            stripped.startswith(prefix)
            for prefix in (
                "**Student:",
                "**UNI:",
                "**Project ID:",
                "**Course:",
                "**Date:",
                "**Repository:",
            )
        ):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped), styles["meta"]))
            if stripped.startswith("**Repository:"):
                story.append(Spacer(1, 12))
        elif not stripped:
            flush_paragraph()
        else:
            paragraph.append(stripped)
        index += 1
    flush_paragraph()
    return story


def page_decor(canvas, document) -> None:
    canvas.saveState()
    width, _ = letter
    canvas.setStrokeColor(colors.HexColor("#D5DCE3"))
    canvas.setLineWidth(0.4)
    canvas.line(document.leftMargin, 0.48 * inch, width - document.rightMargin, 0.48 * inch)
    canvas.setFillColor(colors.HexColor("#687684"))
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(document.leftMargin, 0.28 * inch, "Residual Attention Networks for CIFAR-10")
    canvas.drawRightString(width - document.rightMargin, 0.28 * inch, f"Page {document.page}")
    canvas.restoreState()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("report/report.md"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("E4040_2026Fall_Project_Report_ZIQI_zb2389.pdf"),
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(args.output),
        pagesize=letter,
        rightMargin=0.62 * inch,
        leftMargin=0.62 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.62 * inch,
        title="Residual Attention Networks for CIFAR-10 Image Classification",
        author="Ziqi Ben",
    )
    styles = build_styles()
    document.build(
        markdown_story(args.input.resolve(), styles),
        onFirstPage=page_decor,
        onLaterPages=page_decor,
    )
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
