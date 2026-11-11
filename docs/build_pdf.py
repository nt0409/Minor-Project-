"""Render a simple Markdown file (headings, paragraphs, lists, tables) to PDF.

    python docs/build_pdf.py docs/Final_Report.md docs/Final_Report.pdf
"""
import html
import os
import re
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

FONT, BOLD = "Helvetica", "Helvetica-Bold"
for regular, bold in [("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
                      ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]:
    if os.path.exists(regular):  # a Unicode font, so Greek letters render
        pdfmetrics.registerFont(TTFont("Body", regular)); pdfmetrics.registerFont(TTFont("Body-Bold", bold))
        pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body", boldItalic="Body-Bold")
        FONT, BOLD = "Body", "Body-Bold"
        break

ACCENT = colors.HexColor("#0F4C5C")
P = ParagraphStyle("p", fontName=FONT, fontSize=10, leading=14, spaceAfter=6)
H = {1: ParagraphStyle("h1", fontName=BOLD, fontSize=20, leading=24, spaceAfter=10, textColor=ACCENT),
     2: ParagraphStyle("h2", fontName=BOLD, fontSize=13.5, leading=17, spaceBefore=10, spaceAfter=6, textColor=ACCENT),
     3: ParagraphStyle("h3", fontName=BOLD, fontSize=11, leading=14, spaceBefore=6, spaceAfter=4)}
CELL = ParagraphStyle("cell", fontName=FONT, fontSize=8.5, leading=11)
HEAD = ParagraphStyle("head", fontName=BOLD, fontSize=8.5, leading=11, textColor=colors.white)


def inline(text):
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"`(.+?)`", r'<font face="Courier">\1</font>', text)


def build(src, dst):
    lines = open(src, encoding="utf8").read().split("\n")
    story, i, width = [], 0, A4[0] - 36 * mm
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            story.append(Paragraph(inline(line.lstrip("# ")), H[min(level, 3)])); i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            data = [[Paragraph(inline(c), HEAD if r == 0 else CELL) for c in row] for r, row in enumerate(rows)]
            n = len(rows[0])
            first = width * (0.07 if rows[0][0] == "#" else min(0.34, 1.6 / n))
            table = Table(data, colWidths=[first] + [(width - first) / (n - 1)] * (n - 1), repeatRows=1)
            table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), ACCENT), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C4C8")),
                                       ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F6")]),
                                       ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story += [table, Spacer(1, 8)]
        elif re.match(r"^(- |\d+\. )", line):
            numbered, items = line[0].isdigit(), []
            while i < len(lines) and re.match(r"^(- |\d+\. )", lines[i]):
                items.append(ListItem(Paragraph(inline(re.sub(r"^(- |\d+\. )", "", lines[i])), P), leftIndent=14)); i += 1
            story.append(ListFlowable(items, bulletType="1" if numbered else "bullet", bulletFontName=FONT, bulletFontSize=9, leftIndent=14))
            story.append(Spacer(1, 4))
        else:
            story.append(Paragraph(inline(line), P)); i += 1
    SimpleDocTemplate(dst, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                      title=os.path.splitext(os.path.basename(dst))[0].replace("_", " ")).build(story)
    print("wrote", dst)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
