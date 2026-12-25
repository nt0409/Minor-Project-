# -*- coding: utf-8 -*-
"""Builds the project presentation on the IIIT Ranchi UG/PG project template.

python build_deck.py <template.pptx> <out.pptx>
Keeps the template's title, contents and thank-you slides; every other slide is generated from the
"Title and Content" layout, so the master's logo, rules and fonts are kept. Numbers are read from results/.
"""
import copy
import json
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from deck_content import SLIDES, TITLE, STUDENT, ROLL, SUPERVISOR, DEPT

FONT = "Times New Roman"
NAVY = RGBColor(0x1F, 0x38, 0x64)
HEAD_BLUE = RGBColor(0x44, 0x72, 0xC4)
ROW_A, ROW_B = RGBColor(0xCF, 0xD5, 0xEA), RGBColor(0xE9, 0xEB, 0xF5)
INK = RGBColor(0x11, 0x11, 0x11)
ACCENT = RGBColor(0xC0, 0x50, 0x00)

L, T, W, H = Emu(450000), Emu(1300000), Emu(11290000), Emu(5350000)  # content area below the master rule


def font(run, size, bold=None, color=INK, italic=None, name=FONT):
    run.font.name, run.font.size = name, Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color


def text_box(slide, x, y, w, h, paras, size=18, anchor=MSO_ANCHOR.TOP):
    """paras: list of str or (str, dict(level, bold, color, size, bullet))."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    for i, item in enumerate(paras):
        text, o = (item, {}) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        lvl = o.get("level", 0)
        bullet = o.get("bullet", True)
        prefix = ("➢ " if lvl == 0 else "– ") if bullet else ""
        p.space_after = Pt(o.get("after", 6))
        if lvl:
            p.level = 1
        parts = text.split("**")
        r0 = p.add_run()
        r0.text = ("    " * lvl) + prefix
        font(r0, o.get("size", size) - 2 * lvl, color=INK)
        for k, part in enumerate(parts):
            if not part:
                continue
            r = p.add_run()
            r.text = part
            font(r, o.get("size", size) - 2 * lvl, bold=(k % 2 == 1) or o.get("bold"), color=INK,
                 italic=o.get("italic"))
        if o.get("align") == "center":
            p.alignment = PP_ALIGN.CENTER
    return tb


def table(slide, x, y, w, rows, widths, size=12, head=True, hl_rows=(), row_h=None):
    nr, nc = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nr, nc, x, y, w, Emu(int(row_h or 300000) * nr))
    tbl = shp.table
    tot = sum(widths)
    # a column is left-aligned if any of its body cells holds text rather than a short number or mark
    left_col = [j == 0 or any(len(str(r[j])) > 12 or any(ch.isalpha() for ch in str(r[j]).replace("Yes", "").replace("No", ""))
                              for r in rows[1:]) for j in range(nc)]
    for j, cw in enumerate(widths):
        tbl.columns[j].width = Emu(int(w * cw / tot))
    for i, row in enumerate(rows):
        if row_h:
            tbl.rows[i].height = Emu(int(row_h))
        for j, v in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Emu(50000)
            c.margin_top = c.margin_bottom = Emu(20000)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            tf.paragraphs[0].text = ""
            r = tf.paragraphs[0].add_run()
            r.text = str(v)
            is_head = head and i == 0
            font(r, size, bold=is_head, color=INK)
            tf.paragraphs[0].alignment = PP_ALIGN.LEFT if left_col[j] else PP_ALIGN.CENTER
            c.fill.solid()
            c.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            borders(c)
    # plain table: no banding or header styling from the table style
    tblPr = tbl._tbl.tblPr
    for a in ("firstRow", "bandRow"):
        tblPr.set(a, "0")
    return shp


def borders(cell, w=9525):
    from pptx.oxml.ns import qn
    from lxml import etree
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for old in tcPr.findall(qn(tag)):
            tcPr.remove(old)
        ln = etree.SubElement(tcPr, qn(tag), w=str(w), cap="flat", cmpd="sng", algn="ctr")
        sf = etree.SubElement(ln, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr"), val="000000")
        etree.SubElement(ln, qn("a:prstDash"), val="solid")
    # borders must precede the fill element in the schema
    fill = tcPr.find(qn("a:solidFill"))
    if fill is not None:
        tcPr.remove(fill)
        tcPr.append(fill)


def picture(slide, path, x, y, w=None, h=None):
    return slide.shapes.add_picture(os.path.join(ROOT, path), x, y, w, h)


def caption(slide, text, x, y, w, size=12):
    text_box(slide, x, y, w, Emu(350000), [(text, {"bullet": False, "italic": True, "size": size,
                                                 "align": "center", "color": RGBColor(0x40, 0x40, 0x40)})])


def new_slide(prs, title, number):
    s = prs.slides.add_slide(prs.slide_layouts.get_by_name("Title and Content"))
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx != 0:
            ph._element.getparent().remove(ph._element)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Emu(330000), Emu(230000), Emu(10300000), Emu(800000)
    t.text_frame.text = ""
    r = t.text_frame.paragraphs[0].add_run()
    r.text = title
    font(r, 28, bold=True, color=NAVY)
    t.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
    t.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    nb = s.shapes.add_textbox(Emu(11000000), Emu(6420000), Emu(900000), Emu(350000))
    rr = nb.text_frame.paragraphs[0].add_run()
    rr.text = str(number)
    font(rr, 12, color=RGBColor(0x59, 0x59, 0x59))
    nb.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    return s


def fill_title(slide):
    for sh in slide.shapes:
        if sh.name == "Text Placeholder 2":
            tf = sh.text_frame
            lines = [("Minor Project Presentation", 20, False), ("on", 18, False), (TITLE.upper(), 22, True),
                     ("", 10, False), ("By", 18, False), (f"{STUDENT} ({ROLL})", 20, True), ("", 10, False),
                     ("Under the supervision of", 18, False), (SUPERVISOR, 20, True), ("", 10, False),
                     (DEPT, 18, False), ("Indian Institute of Information Technology Ranchi", 18, False),
                     ("Ranchi - 834004", 18, False)]
            first = tf.paragraphs[0]
            proto = copy.deepcopy(first._p)
            for p in list(tf.paragraphs)[1:]:
                p._p.getparent().remove(p._p)
            for i, (txt, sz, b) in enumerate(lines):
                p = first if i == 0 else tf.paragraphs[0].__class__(copy.deepcopy(proto), tf)
                if i:
                    tf._txBody.append(p._p)
                for r in list(p.runs):
                    r._r.getparent().remove(r._r)
                run = p.add_run()
                run.text = txt
                font(run, sz, bold=b, color=INK)
                p.alignment = PP_ALIGN.CENTER


def fill_contents(slide, items):
    for sh in slide.placeholders:
        if sh.placeholder_format.idx == 1:
            tf = sh.text_frame
            paras = list(tf.paragraphs)
            proto = copy.deepcopy(paras[0]._p)
            for p in paras:
                p._p.getparent().remove(p._p)
            for it in items:
                el = copy.deepcopy(proto)
                tf._txBody.append(el)
                p = tf.paragraphs[-1]
                for r in list(p.runs):
                    r._r.getparent().remove(r._r)
                run = p.add_run()
                run.text = it
                font(run, 18, color=INK)


def move_slide(prs, old, new):
    ids = prs.slides._sldIdLst
    el = list(ids)[old]
    ids.remove(el)
    ids.insert(new, el)


def delete_slide(prs, idx):
    ids = prs.slides._sldIdLst
    el = list(ids)[idx]
    prs.part.drop_rel(el.rId)
    ids.remove(el)


def main(template, out):
    prs = Presentation(template)
    fill_title(prs.slides[0])
    fill_contents(prs.slides[1], ["PROBLEM STATEMENT", "INTRODUCTION", "LITERATURE SURVEY",
                                  "CHALLENGES & LIMITATIONS (RESEARCH GAPS)", "PROPOSED METHODOLOGY: QR-BERT",
                                  "EXPERIMENTS", "RESULTS", "DISCUSSION", "CONCLUSION AND FUTURE WORK", "REFERENCES"])
    n_template = len(prs.slides)
    for i, spec in enumerate(SLIDES, start=2):
        s = new_slide(prs, spec["title"], i)
        spec["build"](s, sys.modules[__name__])
        if spec.get("notes"):
            s.notes_slide.notes_text_frame.text = spec["notes"]
    # order: title, contents, generated slides, thank you; drop template slides 3..12
    thank_you = n_template - 1
    move_slide(prs, thank_you, len(prs.slides) - 1)
    for idx in range(n_template - 2, 1, -1):
        delete_slide(prs, idx)
    prs.save(out)
    print("saved", out, len(prs.slides), "slides")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
