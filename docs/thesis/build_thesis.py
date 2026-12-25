# -*- coding: utf-8 -*-
"""Builds the minor-project report on the IIIT Ranchi B.Tech thesis template.

python build_thesis.py <template_merged.docx> <out.docx>
Keeps the template's title page, declaration and certificate, fills them, then writes every chapter.
Word fields (table of contents, list of figures/tables, page numbers) are updated afterwards with Word.
"""
import copy
import os
import re
import sys

import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from content_front import ABSTRACT, ACK, CH1, CH2, CH3, REFS, STUDENT, ROLL, SUPERVISOR, SUPERVISOR_DEPT, TITLE
from content_results import ABSTRACT_RESULTS, ANNEX, CH4, CH5, PERIOD

FONT = "Times New Roman"
TEXT_W = None  # set from the template's section

# ------------------------------------------------------------------------------- citations
ORDER = []


def cite_num(key):
    if key not in REFS:
        raise KeyError(f"missing reference {key}")
    if key not in ORDER:
        ORDER.append(key)
    return ORDER.index(key) + 1


def resolve(text):
    text = re.sub(r"\{cite:([a-z0-9]+)\}", lambda m: f"[{cite_num(m.group(1))}]", text)
    text = re.sub(r"\[([a-z][a-z0-9]+)\]", lambda m: f"[{cite_num(m.group(1))}]" if m.group(1) in REFS else m.group(0),
                  text)
    return text.replace("] [", "], [")


# ------------------------------------------------------------------------------- low-level helpers
def set_font(run, size=12, bold=None, italic=None, name=FONT, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), name)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=6, line=1.5, keep=False, indent=None):
    pf = p.paragraph_format
    p.alignment = align
    pf.space_before, pf.space_after, pf.line_spacing = Pt(before), Pt(after), line
    if keep:
        pf.keep_with_next = True
    if indent is not None:
        pf.left_indent = Inches(indent)


def add_field(paragraph, instr, size=12):
    r = paragraph.add_run()
    set_font(r, size)
    for tag, text in (("begin", None), ("instr", instr), ("separate", None), ("text", "Right-click to update field."),
                      ("end", None)):
        if tag == "instr":
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = f" {text} "
            r._element.append(el)
        elif tag == "text":
            el = OxmlElement("w:t")
            el.text = text
            r._element.append(el)
        else:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
            r._element.append(el)


def page_break(doc):
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)
    fmt(p, after=0, line=1.0)


def styled(doc, name, base, size, bold, align, outline=None, italic=False, before=12, after=6):
    st = doc.styles[name] if name in [s.name for s in doc.styles] else doc.styles.add_style(name, 1)
    if base:
        st.base_style = doc.styles[base]
    st.font.name, st.font.size, st.font.bold, st.font.italic = FONT, Pt(size), bold, italic
    st.font.color.rgb = RGBColor(0, 0, 0)
    rpr = st.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if fonts.get(qn(a)) is not None:
            del fonts.attrib[qn(a)]
    pf = st.paragraph_format
    pf.alignment, pf.space_before, pf.space_after, pf.keep_with_next = align, Pt(before), Pt(after), True
    pf.line_spacing = 1.15
    if outline is not None:
        ppr = st.element.get_or_add_pPr()
        ol = ppr.find(qn("w:outlineLvl"))
        if ol is None:
            ol = OxmlElement("w:outlineLvl")
            ppr.append(ol)
        ol.set(qn("w:val"), str(outline))
    return st


def grid(t):
    tblpr = t._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "000000")
        b.append(e)
    tblpr.append(b)


def shade(cell, hex_color):
    tcpr = cell._element.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_color)
    tcpr.append(sh)


def cell_text(cell, text, size=10, bold=False, align=WD_ALIGN_PARAGRAPH.LEFT, name=FONT):
    cell.text = ""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        r = p.add_run(line)
        set_font(r, size, bold=bold, name=name)
        fmt(p, align=align, after=0, line=1.0)


# ------------------------------------------------------------------------------- block writers
def w_para(doc, text, **kw):
    p = doc.add_paragraph()
    # **bold** spans
    parts = re.split(r"(\*\*[^*]+\*\*)", resolve(text))
    for part in parts:
        if not part:
            continue
        bold = part.startswith("**")
        r = p.add_run(part.strip("*") if bold else part)
        set_font(r, 12, bold=bold or None)
    fmt(p, **kw)
    return p


def w_h1(doc, chap, title):
    page_break(doc)
    p = doc.add_paragraph(style="Heading 1")
    r = p.add_run(chap)
    set_font(r, 16, bold=True)
    r.add_break()
    r2 = p.add_run(title)
    set_font(r2, 16, bold=True)
    p.paragraph_format.space_after = Pt(18)


def w_h(doc, text, level):
    p = doc.add_paragraph(style=f"Heading {level}")
    r = p.add_run(text)
    set_font(r, 13 if level == 2 else 12, bold=True, italic=level == 3)


def w_list(doc, items, numbered):
    for i, it in enumerate(items, 1):
        p = doc.add_paragraph()
        lead = f"{i}.\t" if numbered else "•\t"
        r = p.add_run(lead)
        set_font(r, 12)
        for part in re.split(r"(\*\*[^*]+\*\*)", resolve(it)):
            if part:
                bold = part.startswith("**")
                rr = p.add_run(part.strip("*") if bold else part)
                set_font(rr, 12, bold=bold or None)
        fmt(p, after=3, line=1.5)
        p.paragraph_format.left_indent = Inches(0.4)
        p.paragraph_format.first_line_indent = Inches(-0.3)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.4))


def w_eq(doc, eq, num):
    p = doc.add_paragraph()
    ts = p.paragraph_format.tab_stops
    ts.add_tab_stop(Inches(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
    ts.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
    r = p.add_run("\t" + eq)
    set_font(r, 12, italic=True, name="Cambria Math")
    r2 = p.add_run("\t" + num)
    set_font(r2, 12)
    fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=4, after=8, line=1.2)


def w_caption(doc, text, style):
    p = doc.add_paragraph(style=style)
    r = p.add_run(resolve(text))
    set_font(r, 11, bold=True)
    return p


def w_table(doc, caption, header, rows, widths, size=10):
    w_caption(doc, caption, "TabCaption")
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    grid(t)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    scale = TEXT_W / sum(widths)
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        cell_text(c, h, size, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            al = WD_ALIGN_PARAGRAPH.LEFT if j == 0 or len(str(v)) > 14 else WD_ALIGN_PARAGRAPH.CENTER
            cell_text(t.rows[i].cells[j], resolve(str(v)), size, align=al)
    for j, w in enumerate(widths):
        for row in t.rows:
            row.cells[j].width = Inches(w * scale)
    # repeat header row
    trpr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trpr.append(th)
    sp = doc.add_paragraph()
    fmt(sp, after=4, line=1.0)


def w_fig(doc, path, caption, width):
    p = doc.add_paragraph()
    p.add_run().add_picture(os.path.join(ROOT, path), width=Inches(min(width, TEXT_W)))
    fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=2, line=1.0, keep=True)
    w_caption(doc, caption, "FigCaption")


def w_algo(doc, title, lines):
    t = doc.add_table(rows=2, cols=1)
    grid(t)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell_text(t.rows[0].cells[0], title, 11, bold=True)
    cell_text(t.rows[1].cells[0], "\n".join(lines), 10, name="Consolas")
    for row in t.rows:
        row.cells[0].width = Inches(TEXT_W)
    sp = doc.add_paragraph()
    fmt(sp, after=4, line=1.0)


def w_code(doc, code):
    for line in code.strip("\n").split("\n"):
        p = doc.add_paragraph()
        r = p.add_run(line if line else " ")
        set_font(r, 8.5, name="Consolas")
        fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, after=0, line=1.0)


def counts_table(doc):
    groups = [
        ("Base task, rationales, bias and datasets",
         "mathew2021 devlin2019 rottger2021 schmidt2017 fortuna2018 davidson2017 waseem2016 dixon2018 kennedy2020 "
         "sap2019 kim2022 eilertsen2026 caselli2021 attanasio2022 ramponi2022 rottger2022 vidgen2021 elsherief2021 "
         "hartvigsen2022 sap2020"),
        ("Explainable AI methods", "deyoung2020 jain2019 wiegreffe2019 ribeiro2016 lundberg2017 sundararajan2017 "
                                   "ferret2023 balkir2022 kokhlikyan2020"),
        ("LLM prompting", "roy2023 yang2023 nghiem2024 wang2023 shaikh2023 zhang2024 vishwamitra2024 zampieri2023 "
                          "li2024hot cirillo2025 pan2024 das2024 huang2023 kumar2024 dibonaventura2025"),
        ("Federated and continual learning", "gala2023 singh2024 samee2023 leonidou2023 qian2021 omrani2024 "
                                             "hatevolution2025 contiguard2026"),
        ("Quantum and quantum-inspired ML", "orts2026 qbertox2025 schuld2020 cerezo2021 preskill2018 mari2020 "
                                            "benedetti2019 havlicek2019 schuld2019 bergholm2018 lorenz2023 ruskanda2023 "
                                            "li2024qsann chen2022 disipio2022 zhang2021cfn li2021fusion liu2021smile "
                                            "phukan2024 heese2025 qrlaxai2025"),
        ("Cyberbullying and cyber-aggression", "kumar2020trac kumari2021 kumari2020 maity2022 maity2023 maity2024 "
                                               "maity2023genex"),
        ("Surveys", "mullah2021 jahan2023 garg2023 hasan2023 gongane2024 hee2024 albladi2025"),
    ]
    journal_words = ("vol.", "Transactions", "Access", "Journal", "Nature", "Quantum", "Physical Review",
                     "Surveys", "Computing", "Neurocomputing", "Information", "Future Internet", "Engineering",
                     "Science China", "Expert Systems")
    rows, tot = [], [0, 0, 0, 0]
    seen = set()
    for name, keys in groups:
        keys = [k for k in keys.split() if k not in seen]
        seen.update(keys)
        j = c = o = 0
        for k in keys:
            ref = REFS[k]
            if "arXiv" in ref or "Workshop" in ref or "TRAC" in ref or "WOAH" in ref:
                o += 1
            elif "Proceedings" in ref or "Findings" in ref or "Advances in Neural" in ref:
                c += 1
            elif any(w in ref for w in journal_words):
                j += 1
            else:
                o += 1
        rows.append([name, str(j), str(c), str(o), str(len(keys))])
        tot = [tot[0] + j, tot[1] + c, tot[2] + o, tot[3] + len(keys)]
    rows.append(["Total", *map(str, tot)])
    assert set(REFS) == seen, set(REFS) ^ seen
    w_table(doc, "Table 2.1: Surveyed works by research line and venue type",
            ["Research line", "Journal articles", "Conference papers (incl. Findings)", "Workshop / preprint",
             "Total"], rows, [3.0, 1.3, 2.0, 1.4, 0.8])
    return tot[3]


def write_blocks(doc, blocks):
    for b in blocks:
        k = b[0]
        if k == "h1":
            w_h1(doc, b[1], b[2])
        elif k == "h2":
            w_h(doc, b[1], 2)
        elif k == "h3":
            w_h(doc, b[1], 3)
        elif k == "p":
            w_para(doc, b[1].replace("NREFS", str(len(REFS))))
        elif k in ("bullets", "numbered"):
            w_list(doc, [x.replace("NREFS", str(len(REFS))) for x in b[1]], k == "numbered")
        elif k == "eq":
            w_eq(doc, b[1], b[2])
        elif k == "table":
            w_table(doc, *b[1:])
        elif k == "fig":
            w_fig(doc, *b[1:])
        elif k == "algo":
            w_algo(doc, b[1], b[2])
        elif k == "code":
            w_code(doc, b[1])
        elif k == "counts_table":
            counts_table(doc)
        else:
            raise ValueError(k)


# ------------------------------------------------------------------------------- front matter
def replace_runs(p, mapping):
    for r in p.runs:
        for a, b in mapping.items():
            if a in r.text:
                r.text = r.text.replace(a, b)


def fill_front(doc):
    paras = doc.paragraphs
    simple = {"Report Title": TITLE, "BECHELOR OF TECHNOLOGY": "BACHELOR OF TECHNOLOGY",
              "(Department of Electronics & Communication Engineering/ Computer Science & Engineering)":
                  "Department of Computer Science & Engineering",
              "(Embedded Systems & IoT/Data Science and Artificial Intelligence)": "Data Science and Artificial Intelligence",
              "(Name of Student)": STUDENT, "(Registration No.)": f"({ROLL})", "Name 1": SUPERVISOR,
              "(Designation, Name of Company)": SUPERVISOR_DEPT}
    drop = []
    for p in paras[:80]:
        t = p.text.strip()
        if t in simple:
            for i, r in enumerate(p.runs):
                r.text = simple[t] if i == 0 else ""
        elif t in ("Name 2", "(Designation, Department)"):
            drop.append(p)
        elif t == "Name:":
            p.runs[0].text = f"Name: {STUDENT}"
        elif t == "Roll No.:":
            p.runs[0].text = f"Roll No.: {ROLL}"
        elif t.startswith("This is to certify"):
            rs = p.runs
            texts = [r.text for r in rs]
            new = {"Thesis Title": TITLE, "Name of Candidate": f"{STUDENT} ({ROLL})", "Name of Supervisor": SUPERVISOR,
                   "xxxxxxx ": PERIOD[0] + " ", "xxxxxxx": PERIOD[1]}
            for r, tx in zip(rs, texts):
                if tx in new:
                    r.text = new[tx]
                r.text = r.text.replace("done by him/her during", "done by the candidate during")
                r.text = r.text.replace("this thesis", "this report")
                r.text = r.text.replace("to best of my knowledge", "to the best of my knowledge")
    for p in drop:
        p._element.getparent().remove(p._element)
    ps = doc.paragraphs[:90]
    for i, p in enumerate(ps):
        t = p.text.strip()
        if t in ("CANDIDATE DECLARATION", "CERTIFICATE"):
            p.paragraph_format.page_break_before = True
            # empty lines and manual page breaks just before a forced break only create blank pages
            j = i - 1
            while j >= 0 and not ps[j].text.strip() and "<w:drawing" not in ps[j]._p.xml:
                ps[j]._element.getparent().remove(ps[j]._element)
                j -= 1
    ps = doc.paragraphs[:90]
    for a_, b_ in zip(ps, ps[1:]):  # two consecutive page-break paragraphs -> keep one
        if (not a_.text.strip() and not b_.text.strip() and 'w:type="page"' in a_._p.xml
                and 'w:type="page"' in b_._p.xml):
            a_._element.getparent().remove(a_._element)
            break
    for p in doc.paragraphs[:80]:
        t = p.text.strip()
        if t in ("CANDIDATE DECLARATION", "CERTIFICATE"):
            pass
        ppr = p._element.get_or_add_pPr()  # front-matter lines must not appear in the table of contents
        ol = ppr.find(qn("w:outlineLvl"))
        if ol is None:
            ol = OxmlElement("w:outlineLvl")
            ppr.append(ol)
        ol.set(qn("w:val"), "9")


def strip_after_certificate(doc):
    body = doc.element.body
    kids = list(body.iterchildren())
    start = next(i for i, el in enumerate(kids) if "".join(el.itertext()).strip().startswith("ABSTRACT"))
    for el in kids[start:]:
        if el.tag != qn("w:sectPr"):
            body.remove(el)


def front_heading(doc, text):
    page_break(doc)
    p = doc.add_paragraph(style="FrontHeading")
    r = p.add_run(text)
    set_font(r, 16, bold=True)


def add_page_numbers(doc):
    for s in doc.sections:
        f = s.footer
        f.is_linked_to_previous = False
        p = f.paragraphs[0] if f.paragraphs else f.add_paragraph()
        for r in list(p.runs):
            r._element.getparent().remove(r._element)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_field(p, "PAGE", 11)


def main(template, out):
    global TEXT_W
    doc = docx.Document(template)
    sec = doc.sections[0]
    TEXT_W = (sec.page_width - sec.left_margin - sec.right_margin) / 914400
    fill_front(doc)
    strip_after_certificate(doc)

    styled(doc, "Heading 1", None, 16, True, WD_ALIGN_PARAGRAPH.CENTER, 0, before=0, after=18)
    styled(doc, "Heading 2", None, 13, True, WD_ALIGN_PARAGRAPH.LEFT, 1, before=12, after=6)
    styled(doc, "Heading 3", None, 12, True, WD_ALIGN_PARAGRAPH.LEFT, 2, italic=True, before=8, after=4)
    styled(doc, "FrontHeading", None, 16, True, WD_ALIGN_PARAGRAPH.CENTER, None, before=0, after=18)
    styled(doc, "FigCaption", None, 11, True, WD_ALIGN_PARAGRAPH.CENTER, None, before=2, after=12)
    cap = styled(doc, "TabCaption", None, 11, True, WD_ALIGN_PARAGRAPH.CENTER, None, before=10, after=4)

    # Abstract and acknowledgement
    front_heading(doc, "ABSTRACT")
    for t in ABSTRACT:
        if t == "RESULTS_PARAGRAPH":
            t = ABSTRACT_RESULTS
        if t.startswith("Keywords:"):
            p = doc.add_paragraph()
            r = p.add_run("Keywords: ")
            set_font(r, 12, bold=True)
            r2 = p.add_run(t[len("Keywords: "):])
            set_font(r2, 12, italic=True)
            fmt(p)
        else:
            w_para(doc, t.replace("NREFS", str(len(REFS))))
    front_heading(doc, "ACKNOWLEDGEMENT")
    for t in ACK:
        w_para(doc, t)
    p = doc.add_paragraph()
    r = p.add_run(f"\n{STUDENT}\n{ROLL}")
    set_font(r, 12, bold=True)
    fmt(p, align=WD_ALIGN_PARAGRAPH.RIGHT)

    # Table of contents, lists of figures and tables (Word fields, updated after building)
    front_heading(doc, "TABLE OF CONTENTS")
    p = doc.add_paragraph()
    add_field(p, 'TOC \\o "1-2" \\h \\z \\u')
    front_heading(doc, "LIST OF FIGURES")
    p = doc.add_paragraph()
    add_field(p, 'TOC \\h \\z \\t "FigCaption,1"')
    front_heading(doc, "LIST OF TABLES")
    p = doc.add_paragraph()
    add_field(p, 'TOC \\h \\z \\t "TabCaption,1"')
    front_heading(doc, "LIST OF ABBREVIATIONS")
    abbrev = [("AOPC", "Area Over the Perturbation Curve"), ("AUPRC", "Area Under the Precision-Recall Curve"),
              ("BERT", "Bidirectional Encoder Representations from Transformers"), ("CL", "Continual Learning"),
              ("CNOT", "Controlled-NOT gate"), ("CoT", "Chain-of-Thought"), ("ERASER", "Evaluating Rationales And "
               "Simple English Reasoning benchmark"), ("FL", "Federated Learning"), ("IG", "Integrated Gradients"),
              ("LIME", "Local Interpretable Model-agnostic Explanations"), ("LLM", "Large Language Model"),
              ("NISQ", "Noisy Intermediate-Scale Quantum"), ("NLP", "Natural Language Processing"),
              ("QML", "Quantum Machine Learning"), ("QNLP", "Quantum Natural Language Processing"),
              ("QR-BERT", "Quantum Rationale-guided BERT (proposed model)"),
              ("SHAP", "SHapley Additive exPlanations"), ("VQC", "Variational Quantum Circuit"),
              ("XAI", "Explainable Artificial Intelligence")]
    t = doc.add_table(rows=len(abbrev), cols=2)
    grid(t)
    for i, (a, b) in enumerate(abbrev):
        cell_text(t.rows[i].cells[0], a, 11, bold=True)
        cell_text(t.rows[i].cells[1], b, 11)
        t.rows[i].cells[0].width, t.rows[i].cells[1].width = Inches(1.5), Inches(TEXT_W - 1.5)

    for ch in (CH1, CH2, CH3, CH4, CH5):
        write_blocks(doc, ch)

    # References in order of first citation
    page_break(doc)
    p = doc.add_paragraph(style="Heading 1")
    r = p.add_run("REFERENCES")
    set_font(r, 16, bold=True)
    unused = [k for k in REFS if k not in ORDER]
    for k in unused:  # cited only in the survey tables of other chapters? list them too
        ORDER.append(k)
    for i, k in enumerate(ORDER, 1):
        p = doc.add_paragraph()
        r = p.add_run(f"[{i}]\t{REFS[k]}.")
        set_font(r, 11)
        fmt(p, after=4, line=1.15)
        p.paragraph_format.left_indent = Inches(0.45)
        p.paragraph_format.first_line_indent = Inches(-0.45)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))

    write_blocks(doc, ANNEX)
    add_page_numbers(doc)
    from lxml import etree as _et
    kids = list(doc.element.body.iterchildren())
    for a_, b_ in zip(kids, kids[1:]):  # two empty page-break paragraphs in a row give a blank page
        xa, xb = _et.tostring(a_).decode(), _et.tostring(b_).decode()
        if ('w:type="page"' in xa and 'w:type="page"' in xb and not "".join(a_.itertext()).strip()
                and not "".join(b_.itertext()).strip() and "sectPr" not in xa):
            a_.getparent().remove(a_)
    doc.save(out)
    print("saved", out, "| references:", len(ORDER), "| uncited:", unused)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
