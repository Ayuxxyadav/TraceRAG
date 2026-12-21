"""
MODULE 4: STRUCTURE-AWARE PARSING
Raw .md/.txt ko clean PDF banata hai aur tooti/wrapped table rows ko wapas jodta hai.
"""

import re

from fpdf import FPDF
from pypdf import PdfReader

from .helpers import clean_for_pdf

CHAPTER_RE = re.compile(
    r"^(?:CHAPTER\s+\d+:|APPENDIX\s+[A-Z]:|SECTION\s+\d+:|TABLE OF CONTENTS\b)",
    re.IGNORECASE,
)
SECTION_RE = re.compile(r"^\d+\.\d+\s+[A-Z]")
SEP_ROW_RE = re.compile(r"^\|[\s:\-|]+\|$")


def convert_raw_to_clean_pdf(raw_path, pdf_path=None):
    """Raw .md ya .txt file ko readable clean A4 PDF me convert karta hai."""
    if pdf_path is None:
        out_pdf = raw_path.with_suffix(".pdf")
    else:
        out_pdf = pdf_path

    raw_lines = raw_path.read_text(encoding="utf-8").splitlines()

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.set_margins(14, 14, 14)
    pdf.add_page()

    for raw_line in raw_lines:
        line = clean_for_pdf(raw_line.strip())

        if not line:
            pdf.ln(2.5)
        elif line == "---":
            y = pdf.get_y()
            pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
            pdf.ln(3.5)
        elif line.startswith("# "):
            pdf.set_font("Helvetica", "B", 15)
            pdf.multi_cell(pdf.epw, 7.5, line[2:].strip(), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 12)
            pdf.multi_cell(pdf.epw, 6.5, line[3:].strip().upper(), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif line.startswith("### "):
            pdf.ln(1)
            pdf.set_font("Helvetica", "B", 10.5)
            pdf.multi_cell(pdf.epw, 5.8, line[4:].strip(), new_x="LMARGIN", new_y="NEXT")
        elif line.startswith("|"):
            pdf.set_font("Helvetica", "", 7.5)
            pdf.multi_cell(pdf.epw, 4.2, line, new_x="LMARGIN", new_y="NEXT")
        else:
            display_line = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", line)
            pdf.set_font("Helvetica", "", 9.2)
            pdf.multi_cell(pdf.epw, 4.8, display_line, new_x="LMARGIN", new_y="NEXT")

    pdf.output(str(out_pdf))
    print(f"Step 1/4: Converted {raw_path.name} -> {out_pdf.name} ({pdf.page_no()} pages)")
    return out_pdf


def _is_all_caps_heading(line):
    """Check karta hai ki line koi chhoti ALL-CAPS heading hai ya nahi."""
    if len(line) < 3 or len(line) > 85:
        return False
    if "|" in line or line.startswith("-") or line.startswith("*") or line.endswith("."):
        return False
    has_letter = any(ch.isalpha() for ch in line)
    return has_letter and (line == line.upper())


def parse_pdf_lines(pdf_path):
    """PDF ke har page se clean lines list banata hai."""
    reader = PdfReader(str(pdf_path))
    all_lines = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        for line in page_text.splitlines():
            all_lines.append(line.strip())
    return len(reader.pages), all_lines


def reconstruct_sections(lines):
    """
    Lines ko (chapter, section, blocks) me baant-ta hai.
    Main kaam: PDF me jo table rows toot kar 2-3 lines me wrap ho gayi hain, unhe wapas jodna!
    """
    # Part A: Pehle lines ko Chapter aur Section ke hisaab se group karte hain
    raw_sections = []
    current_chapter = "Document Header"
    current_section = "Overview"
    buffer = []

    def save_section():
        has_text = any(item.strip() for item in buffer)
        if has_text:
            raw_sections.append((current_chapter, current_section, list(buffer)))
        buffer.clear()

    for line in lines:
        s = line.strip()
        if not s:
            buffer.append(s)
            continue

        is_chapter = CHAPTER_RE.match(s) and len(s) < 110 and not s.startswith("- ")
        if is_chapter or _is_all_caps_heading(s):
            save_section()
            current_chapter = s
            current_section = s
        elif SECTION_RE.match(s) and len(s) < 120 and "|" not in s:
            save_section()
            current_section = s
        else:
            buffer.append(s)

    save_section()

    # Part B: Har section ke andar 'prose' aur 'table' blocks alag karte hain
    parsed_sections = []

    for chap, sec, sec_lines in raw_sections:
        blocks = []
        para_lines = []
        table_lines = []

        in_table = False
        expected_pipes = 0
        row_acc = ""

        def save_para():
            parts = []
            for pl in para_lines:
                if not pl or pl == "---":
                    continue
                is_bullet = pl.startswith("- ") or pl.startswith("* ")
                is_numbered = bool(re.match(r"^\d+\.\s", pl))
                if is_bullet or is_numbered:
                    parts.append("\n" + pl)
                elif parts:
                    parts.append(" " + pl)
                else:
                    parts.append(pl)

            text = "".join(parts).strip()
            if text:
                blocks.append(("prose", text))
            para_lines.clear()

        def save_table():
            if not table_lines:
                return

            # Separator row (|---|---|) se pata chalta hai table me kitne '|' hone chahiye
            sep_pipes = 0
            for tl in table_lines:
                if SEP_ROW_RE.match(tl):
                    sep_pipes = tl.count("|")
                    break

            if sep_pipes >= 3:
                target_pipes = sep_pipes
            else:
                target_pipes = table_lines[0].count("|")

            # Wrapped lines ko tab tak jodo jab tak poori row complete na ho jaye
            joined_rows = []
            cur_row = ""
            for tl in table_lines:
                if SEP_ROW_RE.match(tl):
                    if cur_row:
                        joined_rows.append(cur_row)
                        cur_row = ""
                    joined_rows.append(tl)
                    continue

                if not cur_row:
                    cur_row = tl
                else:
                    cur_row = f"{cur_row} {tl}".strip()

                if cur_row.endswith("|") and cur_row.count("|") >= target_pipes:
                    joined_rows.append(cur_row)
                    cur_row = ""

            if cur_row:
                joined_rows.append(cur_row)

            # Valid markdown table ko (headers, header_line, sep_line, data_rows) me store karo
            if len(joined_rows) >= 2 and SEP_ROW_RE.match(joined_rows[1]):
                headers = []
                for col in joined_rows[0].strip("|").split("|"):
                    headers.append(col.strip())

                data_rows = []
                for r in joined_rows[2:]:
                    if r.strip():
                        data_rows.append(r)

                blocks.append(("table", (headers, joined_rows[0], joined_rows[1], data_rows)))
            else:
                blocks.append(("prose", "\n".join(joined_rows)))

            table_lines.clear()

        for s in sec_lines:
            if not s or s == "---":
                if not in_table:
                    save_para()
                elif row_acc == "":
                    save_table()
                    in_table = False
                continue

            if s.startswith("|"):
                if not in_table:
                    save_para()
                    in_table = True
                    expected_pipes = s.count("|")

                table_lines.append(s)

                if SEP_ROW_RE.match(s) and s.count("|") >= 3:
                    expected_pipes = s.count("|")
                    row_acc = ""
                else:
                    if not row_acc:
                        row_acc = s
                    else:
                        row_acc = f"{row_acc} {s}".strip()

                    if row_acc.endswith("|") and row_acc.count("|") >= expected_pipes:
                        row_acc = ""
            elif in_table:
                if row_acc == "":
                    save_table()
                    in_table = False
                    para_lines.append(s)
                else:
                    # Tooti hui table row ka agla hissa hai -> table me hi jodo
                    table_lines.append(s)
                    row_acc = f"{row_acc} {s}".strip()
                    if row_acc.endswith("|") and row_acc.count("|") >= expected_pipes:
                        row_acc = ""
            else:
                para_lines.append(s)

        save_table()
        save_para()

        if blocks:
            parsed_sections.append((chap, sec, blocks))

    return parsed_sections
