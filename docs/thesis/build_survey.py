# -*- coding: utf-8 -*-
"""Stand-alone comparative literature survey (Chapter 2 of the report plus its references), for the supervisor.

python build_survey.py <out.docx>
"""
import sys

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

import build_thesis as bt
from content_front import CH2, REFS, STUDENT, ROLL, SUPERVISOR, TITLE

INTRO = [
    ("p", "This document reports the literature survey carried out before the implementation of the minor "
          "project. Following the supervisor's guidance, the survey covers quantum-based work, cyberbullying and "
          "cyber-aggression, prompting and LLM-based work, and federated and continual learning from the last five "
          "years, together with the base line of rationale-based and explainable hate speech detection. Sources "
          "are restricted mainly to SCI/SCIE-indexed journals and to conferences ranked A*, A or B. The aim is to "
          "establish what has been done, what has not, and which new study the project should undertake."),
    ("p", "In summary, none of the surveys reviewed here compares these research lines, and within the surveyed "
          "venues no quantum hate speech model has been evaluated for explanation quality, identity bias or "
          "robustness to quantum noise. "
          "The project therefore proposes QR-BERT, a rationale-guided hybrid quantum-classical transformer, "
          "evaluated with explainable-AI metrics, the HateCheck functional test suite and noisy quantum "
          "simulation (Section 2.11)."),
]


def main(out):
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, m, Inches(0.9))
    bt.TEXT_W = 8.27 - 1.8
    bt.styled(doc, "Heading 1", None, 16, True, WD_ALIGN_PARAGRAPH.CENTER, 0, before=0, after=12)
    bt.styled(doc, "Heading 2", None, 13, True, WD_ALIGN_PARAGRAPH.LEFT, 1, before=12, after=6)
    bt.styled(doc, "Heading 3", None, 12, True, WD_ALIGN_PARAGRAPH.LEFT, 2, italic=True, before=8, after=4)
    bt.styled(doc, "FigCaption", None, 11, True, WD_ALIGN_PARAGRAPH.CENTER, None, before=2, after=12)
    bt.styled(doc, "TabCaption", None, 11, True, WD_ALIGN_PARAGRAPH.CENTER, None, before=10, after=4)

    for text, size, bold in [("Comparative Literature Survey", 20, True), (TITLE, 14, True),
                             (f"{STUDENT} ({ROLL})", 12, False),
                             (f"Supervisor: {SUPERVISOR}, Department of Computer Science & Engineering", 12, False),
                             ("Indian Institute of Information Technology Ranchi", 12, False)]:
        p = doc.add_paragraph()
        r = p.add_run(text)
        bt.set_font(r, size, bold=bold)
        bt.fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, after=4, line=1.15)

    blocks = [b for b in CH2 if b[0] != "h1"]
    bt.write_blocks(doc, INTRO + blocks)
    bt.ORDER.extend(k for k in REFS if k not in bt.ORDER)
    p = doc.add_paragraph(style="Heading 1")
    r = p.add_run("References")
    bt.set_font(r, 14, bold=True)
    for i, k in enumerate(bt.ORDER, 1):
        p = doc.add_paragraph()
        r = p.add_run(f"[{i}]\t{REFS[k]}.")
        bt.set_font(r, 10)
        bt.fmt(p, after=3, line=1.1)
        p.paragraph_format.left_indent = Inches(0.45)
        p.paragraph_format.first_line_indent = Inches(-0.45)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))
    bt.add_page_numbers(doc)
    doc.save(out)
    print("saved", out, "references:", len(bt.ORDER))


if __name__ == "__main__":
    main(sys.argv[1])
