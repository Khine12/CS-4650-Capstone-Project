"""Build report/CS4650_Capstone_Report.pdf from report/REPORT.md.

Run from the repo root (Windows, Microsoft Word installed):
    python report/build_pdf.py

Markdown -> temporary Word file (python-docx) -> PDF (Word, via pywin32). The Word file is deleted afterwards.
Supports: # / ## / ### headings, paragraphs, - bullets, 1. lists, > notes, | tables |, ![caption](image),
**bold**, *italic*, `code`, [text](url). Empty table cells are shown as a dash; tables never split across pages.
"""
import re
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
SRC = HERE / "REPORT.md"
PDF = HERE / "CS4650_Capstone_Report.pdf"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))

styles = doc.styles
styles["Normal"].font.name = "Calibri"
styles["Normal"].font.size = Pt(11)
styles["Normal"].paragraph_format.space_after = Pt(6)
for name, size in (("Title", 22), ("Heading 1", 15), ("Heading 2", 12.5)):
    st = styles[name]
    st.font.name = "Calibri"
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    st.paragraph_format.keep_with_next = True
    st.paragraph_format.space_before = Pt(0 if name == "Title" else 14)
    st.paragraph_format.space_after = Pt(6)

INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def add_runs(par, text, bold=False, size=None):
    for part in INLINE.split(text):
        if not part:
            continue
        b, italic, mono, t = bold, False, False, part
        if part.startswith("**") and part.endswith("**"):
            b, t = True, part[2:-2]
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            italic, t = True, part[1:-1]
        elif part.startswith("`") and part.endswith("`"):
            mono, t = True, part[1:-1]
        else:
            m = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", part)
            if m:
                t = m.group(1) if m.group(1) == m.group(2) else f"{m.group(1)} ({m.group(2)})"
        run = par.add_run(t)
        run.bold, run.italic = b, italic
        if mono:
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        elif size:
            run.font.size = size
        if "TODO" in t:
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW


def set_cell_fill(cell, hex_fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    cell._tc.get_or_add_tcPr().append(shd)


def no_row_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    tr_pr.append(cant)


def add_table(rows):
    ncol = len(rows[0])
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r, row in enumerate(rows):
        no_row_split(t.rows[r])
        for c in range(ncol):
            text = row[c] if c < len(row) else ""
            text = text if text.strip() else "–"
            par = t.cell(r, c).paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.keep_with_next = r < len(rows) - 1   # keeps the whole table on one page
            if text == "–":
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(par, text, bold=(r == 0), size=Pt(9.5))
            if r == 0:
                set_cell_fill(t.cell(r, c), "DCE6F0")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def split_cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


lines = SRC.read_text(encoding="utf-8").splitlines()
para, i = [], 0


def flush():
    if para:
        add_runs(doc.add_paragraph(), " ".join(para))
        para.clear()


while i < len(lines):
    s = lines[i].strip()
    if not s:
        flush(); i += 1; continue
    if s.startswith("# "):
        flush(); doc.add_paragraph(s[2:], style="Title"); i += 1; continue
    if s.startswith("## "):
        flush(); doc.add_heading(s[3:], level=1); i += 1; continue
    if s.startswith("### "):
        flush(); doc.add_heading(s[4:], level=2); i += 1; continue
    if s.startswith(">"):
        flush(); add_runs(doc.add_paragraph(), s.lstrip("> ").strip()); i += 1; continue
    if s.startswith("|"):
        flush()
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            if not re.fullmatch(r"\|?[\s:\-|]+\|?", lines[i].strip()):
                rows.append(split_cells(lines[i]))
            i += 1
        # the paragraph right before a table (e.g. a lead-in sentence) stays with it
        if doc.paragraphs:
            doc.paragraphs[-1].paragraph_format.keep_with_next = True
        add_table(rows); continue
    m = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", s)
    if m:
        flush()
        prev = doc.paragraphs[-1] if doc.paragraphs else None
        if prev is not None and prev.text.rstrip().endswith(":"):   # a lead-in like "...page:" stays with its image
            prev.paragraph_format.keep_with_next = True
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(HERE / m.group(2)), width=Inches(6))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(m.group(1)); r.italic = True; r.font.size = Pt(9.5)
        i += 1; continue
    if s.startswith("- "):
        flush(); add_runs(doc.add_paragraph(style="List Bullet"), s[2:]); i += 1; continue
    if re.match(r"^\d+\. ", s):
        flush(); add_runs(doc.add_paragraph(style="List Number"), re.sub(r"^\d+\. ", "", s)); i += 1; continue
    para.append(s); i += 1
flush()

import win32com.client  # noqa: E402  (Windows only)

with tempfile.TemporaryDirectory() as tmp:
    docx_path = Path(tmp) / "report.docx"
    doc.save(docx_path)
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    try:
        d = word.Documents.Open(str(docx_path), False, True)
        d.SaveAs2(str(PDF), 17)   # 17 = PDF
        pages = d.ComputeStatistics(2)
        d.Close(False)
    finally:
        word.Quit()
print(f"saved {PDF.name} ({pages} pages)")
