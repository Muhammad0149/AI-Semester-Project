"""Small IEEE-conference layout helper on top of python-docx (US Letter, Times 10 pt, two columns).

Used by make_report.py.  Wide tables and figures are placed in a one-column band (continuous section
break), the way IEEE templates place figure* / table* floats.
"""
import csv
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

FONT = "Times New Roman"
COL_W = 3.5       # inches, one column
PAGE_W = 7.25     # inches, text width


def _roman(n):
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


def _set_cols(section, n, space_in=0.25):
    sp = section._sectPr
    for c in sp.findall(qn("w:cols")):
        sp.remove(c)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(int(space_in * 1440)))
    sp.append(cols)


def _font(run, size=10, bold=False, italic=False, smallcaps=False, color=None):
    if run.text and "\uE000" in run.text:
        run.text = run.text.replace("\uE000", "*")
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.small_caps = smallcaps
    if color:
        run.font.color.rgb = RGBColor(*color)


def _protect(text):
    """A literal asterisk is written \\* ; 'A*', 'C*' and 'h*' are kept literal automatically."""
    text = text.replace("\\*", "\x00")
    return re.sub(r"\b([ACh])\*", "\\1\x00", text)


def _rich(par, text, size=10, base_italic=False):
    """Very small markup: **bold**, *italic*, `code`."""
    text = _protect(text)
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not tok:
            continue
        tok = tok.replace("\x00", "\uE000")
        if tok.startswith("**"):
            _font(par.add_run(tok[2:-2]), size, bold=True, italic=base_italic)
        elif tok.startswith("*"):
            _font(par.add_run(tok[1:-1]), size, italic=not base_italic)
        elif tok.startswith("`"):
            r = par.add_run(tok[1:-1])
            _font(r, size - 1, italic=base_italic)
            r.font.name = "Consolas"
        else:
            _font(par.add_run(tok), size, italic=base_italic)


def _cell_border(cell, **edges):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for edge, sz in edges.items():
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), str(sz))
        e.set(qn("w:color"), "000000")
        b.append(e)
    tcPr.append(b)


class IEEEDoc:
    def __init__(self, stamp):
        self.doc = Document()
        self.stamp = stamp
        self.sec_no = 0
        self.sub_no = 0
        self.tab_no = 0
        self.fig_no = 0
        st = self.doc.styles["Normal"]
        st.font.name = FONT
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        st.font.size = Pt(10)
        pf = st.paragraph_format
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing = 1.0
        s = self.doc.sections[0]
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        s.top_margin, s.bottom_margin = Inches(0.75), Inches(1.0)
        s.left_margin = s.right_margin = Inches(0.625)
        s.footer_distance = Inches(0.45)
        self._footer(s)

    # ------------------------------------------------------------------ page furniture
    def _footer(self, section):
        p = section.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _font(p.add_run(self.stamp + "   |   page "), 8, color=(80, 80, 80))
        r = p.add_run()
        _font(r, 8, color=(80, 80, 80))
        for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
            if kind:
                fc = OxmlElement("w:fldChar")
                fc.set(qn("w:fldCharType"), kind)
                r._r.append(fc)
            else:
                it = OxmlElement("w:instrText")
                it.set(qn("xml:space"), "preserve")
                it.text = txt
                r._r.append(it)

    def title(self, title, authors_lines, stamp_line=True):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(10)
        _font(p.add_run(title), 22)
        for i, line in enumerate(authors_lines):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _font(p.add_run(line), 11 if i == 0 else 10, italic=(i > 0))
        if stamp_line:
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            _font(p.add_run(self.stamp), 8, color=(80, 80, 80))
        p.paragraph_format.space_after = Pt(12)
        self._columns(2)

    def _columns(self, n):
        sec = self.doc.add_section(WD_SECTION.CONTINUOUS)
        _set_cols(sec, n)
        return sec

    # ------------------------------------------------------------------ text
    def abstract(self, text, keywords):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        _font(p.add_run("Abstract—"), 9, bold=True, italic=True)
        _rich_bold(p, text, 9)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(6)
        _font(p.add_run("Index Terms—"), 9, bold=True, italic=True)
        _font(p.add_run(keywords), 9, bold=True)

    def section(self, name):
        self.sec_no += 1
        self.sub_no = 0
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        _font(p.add_run(f"{_roman(self.sec_no)}. "), 10, smallcaps=True)
        _font(p.add_run(name), 10, smallcaps=True)

    def unnumbered(self, name):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        _font(p.add_run(name), 10, smallcaps=True)

    def sub(self, name):
        self.sub_no += 1
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        _font(p.add_run(f"{chr(64 + self.sub_no)}. {name}"), 10, italic=True)

    def para(self, text, indent=True, size=10, align="justify"):
        p = self.doc.add_paragraph()
        p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
                       "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
        if indent:
            p.paragraph_format.first_line_indent = Inches(0.14)
        _rich(p, text, size)
        return p

    def bullets(self, items, size=10):
        for it in items:
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.first_line_indent = Inches(-0.12)
            _font(p.add_run("•  "), size)
            _rich(p, it, size)

    def equation(self, text, number=None):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        _font(p.add_run(text), 10, italic=True)
        if number is not None:
            _font(p.add_run(f"     ({number})"), 10)

    # ------------------------------------------------------------------ floats
    def table(self, header, rows, caption, widths=None, wide=False, size=7.5, note=None):
        if wide:
            self._columns(1)
        self.tab_no += 1
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.keep_with_next = True
        _font(p.add_run(f"TABLE {_roman(self.tab_no)}"), 8)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        _font(p.add_run(caption), 8, smallcaps=True)
        total = PAGE_W if wide else COL_W
        n = len(header)
        if widths is None:
            widths = [total / n] * n
        else:
            s = sum(widths)
            widths = [w * total / s for w in widths]
        t = self.doc.add_table(rows=1 + len(rows), cols=n)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        tblPr = t._tbl.tblPr
        lay = OxmlElement("w:tblLayout")
        lay.set(qn("w:type"), "fixed")
        tblPr.append(lay)
        for ri, row in enumerate([header] + rows):
            for ci, val in enumerate(row):
                c = t.cell(ri, ci)
                c.width = Inches(widths[ci])
                cp = c.paragraphs[0]
                cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                _font(cp.add_run(str(val)), size, bold=(ri == 0))
                if ri == 0:
                    _cell_border(c, top=8, bottom=4)
                elif ri == len(rows):
                    _cell_border(c, bottom=8)
                if ri < len(rows):
                    trPr = t.rows[ri]._tr.get_or_add_trPr()
                    ks = OxmlElement("w:cantSplit")
                    trPr.append(ks)
                    for par in c.paragraphs:
                        par.paragraph_format.keep_with_next = True
        for ci, w in enumerate(widths):
            t.columns[ci].width = Inches(w)
        if note:
            p = self.doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            _rich(p, note, 7.5)
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)
        if wide:
            self._columns(2)

    def figure(self, path, caption, width=None, wide=False):
        if wide:
            self._columns(1)
        self.fig_no += 1
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Inches(width or (6.9 if wide else 3.4)))
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(6)
        _font(p.add_run(f"Fig. {self.fig_no}.  "), 8)
        _rich(p, caption, 8)
        if wide:
            self._columns(2)

    def references(self, refs):
        self.unnumbered("References")
        for i, r in enumerate(refs, 1):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.3)
            p.paragraph_format.first_line_indent = Inches(-0.3)
            _font(p.add_run(f"[{i}]\t"), 8)
            _rich(p, r, 8)

    def save(self, path):
        self.doc.save(str(path))


def _rich_bold(par, text, size):
    text = _protect(text).replace("\x00", "\uE000")
    for tok in re.split(r"(\*[^*]+\*)", text):
        if tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            _font(par.add_run(tok[1:-1]), size, bold=True, italic=True)
        elif tok:
            _font(par.add_run(tok), size, bold=True)


def read_csv(path, cols=None, rename=None):
    """Read a stamped results CSV (first line is '# stamp'); return header, rows (optionally selected)."""
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.startswith("# ")]   # the stamp line; a "#" column header stays
    rd = list(csv.reader(lines))
    head, body = rd[0], rd[1:]
    if cols:
        idx = [head.index(c) for c in cols]
        head = [head[i] for i in idx]
        body = [[r[i] for i in idx] for r in body]
    if rename:
        head = [rename.get(h, h) for h in head]
    return head, body


def to_pdf(docx_path):
    """Convert with Microsoft Word (COM through PowerShell). Returns the PDF path and the page count."""
    docx_path = Path(docx_path).resolve()
    pdf = docx_path.with_suffix(".pdf")
    ps = (f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
          f"$d = $w.Documents.Open('{docx_path}'); $d.Repaginate(); $n = $d.ComputeStatistics(2); "
          f"$d.SaveAs([ref]'{pdf}', [ref]17); $d.Close([ref]0); $w.Quit(); Write-Output $n")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stderr, file=sys.stderr)
        return None, None
    return pdf, int(out.stdout.strip().splitlines()[-1])
