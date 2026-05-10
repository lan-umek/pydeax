"""One-call report generator: DEAResult -> Markdown / Word / PDF / LaTeX / Excel."""
from __future__ import annotations
from pathlib import Path
from typing import Optional, List, Sequence, Dict, Any
from datetime import date
import io
import numpy as np
import pandas as pd

from .._result import DEAResult


_REFERENCES = [
    ("Charnes, A., Cooper, W. W., Rhodes, E. (1978). "
     "Measuring the efficiency of decision making units. EJOR, 2(6), 429-444."),
    ("Banker, R. D., Charnes, A., Cooper, W. W. (1984). "
     "Some models for estimating technical and scale inefficiencies in DEA. "
     "Management Science, 30(9), 1078-1092."),
    ("Tone, K. (2001). A slacks-based measure of efficiency in data envelopment "
     "analysis. EJOR, 130(3), 498-509."),
    ("Simar, L., Wilson, P. W. (1998). Sensitivity analysis of efficiency scores: "
     "How to bootstrap in nonparametric frontier models. Management Science, 44(1), 49-61."),
]

DEFAULT_SECTIONS = ("summary", "methodology", "top", "bottom",
                    "peers", "references")
ALL_SECTIONS = ("summary", "methodology", "top", "bottom",
                "peers", "extras", "references")


# ============================================================ formatting helpers
def _md_table(df: pd.DataFrame, max_rows: Optional[int] = 25) -> str:
    """Markdown table; uses tabulate if available, else simple fallback."""
    if max_rows is not None and len(df) > max_rows:
        df = df.head(max_rows)
    df = df.copy()
    for c in df.select_dtypes(include="number").columns:
        df[c] = df[c].apply(lambda v: f"{v:.4f}" if pd.notna(v) else "")
    try:
        return df.to_markdown()
    except (ImportError, ValueError):
        idx_name = df.index.name or ""
        cols = [idx_name] + [str(c) for c in df.columns]
        idx_str = list(df.index.astype(str))
        widths = [max(len(cols[0]), max((len(s) for s in idx_str), default=1))]
        for c in df.columns:
            widths.append(max(len(str(c)),
                              max((len(str(v)) for v in df[c]), default=1)))
        def row(cells):
            return "| " + " | ".join(str(v).ljust(w) for v, w in zip(cells, widths)) + " |"
        sep = "| " + " | ".join("-" * w for w in widths) + " |"
        out = [row(cols), sep]
        for idx, r in df.iterrows():
            out.append(row([str(idx)] + [str(v) for v in r.values]))
        return "\n".join(out)


def _method_text(result: DEAResult) -> str:
    by_model = {
        "CCR": ("Charnes-Cooper-Rhodes (CCR) DEA model (Charnes et al., 1978) "
                "under constant returns to scale."),
        "BCC": ("Banker-Charnes-Cooper (BCC) DEA model (Banker et al., 1984) "
                "under variable returns to scale, with RTS classification."),
        "FDH": "Free Disposal Hull; convexity is dropped.",
        "Additive": "Additive DEA (Charnes et al., 1985); inefficiency = sum of slacks.",
        "SBM": "Slacks-Based Measure (Tone, 2001).",
    }
    base = result.model.split()[0].split("-")[0]
    return by_model.get(base, f"Model: {result.model}.")


# ============================================================ section builders
def _section_summary(result, eff, n_eff) -> tuple:
    title = "Summary"
    summary = pd.Series({
        "Model":               result.model,
        "Orientation":         result.orientation,
        "Number of DMUs":      len(eff),
        "Mean efficiency":     f"{eff[~np.isnan(eff)].mean():.4f}",
        "Std. dev. efficiency": f"{eff[~np.isnan(eff)].std(ddof=1):.4f}",
        "Median efficiency":   f"{np.median(eff[~np.isnan(eff)]):.4f}",
        "# efficient DMUs":    f"{n_eff} ({100 * n_eff / len(eff):.1f}%)",
    }, name="value").to_frame()
    return title, summary


def _section_methodology(result) -> tuple:
    return "Methodology", _method_text(result)


def _section_top(result, n_top: int = 10) -> tuple:
    df = result.to_frame().sort_values("efficiency", ascending=False).head(n_top)
    return f"Top {n_top} performers", df


def _section_bottom(result, n_bottom: int = 10) -> tuple:
    df = result.to_frame().sort_values("efficiency", ascending=True).head(n_bottom)
    return f"Bottom {n_bottom} performers", df


def _section_peers(result, top_k: int = 15) -> Optional[tuple]:
    if result.lambdas is None:
        return None
    L = np.asarray(result.lambdas, float)
    peer_cnt = (L > 1e-6).sum(axis=0)
    names = result.dmu_names or [f"DMU{i+1}" for i in range(len(peer_cnt))]
    peer_df = pd.DataFrame({"DMU": names,
                             "times_cited_as_peer": peer_cnt,
                             "efficiency": np.asarray(result.efficiency, float)
                             }).set_index("DMU")
    peer_df = peer_df.sort_values("times_cited_as_peer", ascending=False).head(top_k)
    return "Reference set (most-cited peers)", peer_df


# ============================================================ public API
def generate_report(result: DEAResult, *,
                     out_path: str,
                     fmt: str = "auto",
                     title: Optional[str] = None,
                     dataset_name: Optional[str] = None,
                     sections: Optional[Sequence[str]] = None,
                     n_top: int = 10,
                     n_bottom: int = 10,
                     extras: Optional[Dict[str, Any]] = None,
                     charts: Optional[List] = None) -> Path:
    """Generate a DEA report.

    Parameters
    ----------
    sections : list of str, optional
        Which sections to include.  Available:
        ``summary``, ``methodology``, ``top``, ``bottom``, ``peers``,
        ``extras``, ``references``.  Defaults to all.
    n_top, n_bottom : int
        Number of DMUs to list in the top / bottom tables.
    extras : dict, optional
        Extra sections {section_title: DataFrame or markdown_str}.
    charts : list of matplotlib.figure.Figure, optional
        Embedded only in xlsx and docx output.
    fmt : str
        ``md`` | ``docx`` | ``pdf`` | ``tex`` | ``xlsx`` | ``auto``.
    """
    out = Path(out_path)
    if fmt == "auto":
        fmt = out.suffix.lstrip(".").lower()
    if fmt not in ("md", "docx", "pdf", "tex", "xlsx",
                    "html", "pptx", "tex_paper", "md_github"):
        raise ValueError(f"Unsupported format: {fmt}")
    if sections is None:
        sections = list(DEFAULT_SECTIONS)

    eff = np.asarray(result.efficiency, float)
    n_eff = int(np.sum(np.abs(eff - 1.0) < 1e-6))
    title = title or f"DEA Analysis Report - {result.model}"
    today = date.today().isoformat()

    # ---------- collect sections ----------
    blocks = []  # list of (kind, title, content)  kind in ('text','df')

    blocks.append(("text", "_meta",
                    f"Generated by pydeax on {today}" +
                    (f"; dataset: {dataset_name}" if dataset_name else "")))

    if "summary" in sections:
        t, df = _section_summary(result, eff, n_eff)
        blocks.append(("df", t, df))
    if "methodology" in sections:
        t, txt = _section_methodology(result)
        blocks.append(("text", t, txt))
    if "top" in sections:
        t, df = _section_top(result, n_top)
        blocks.append(("df", t, df))
    if "bottom" in sections:
        t, df = _section_bottom(result, n_bottom)
        blocks.append(("df", t, df))
    if "peers" in sections:
        sec = _section_peers(result)
        if sec is not None:
            blocks.append(("df",) + sec)
    if "extras" in sections and extras:
        for section_title, content in extras.items():
            kind = "df" if isinstance(content, pd.DataFrame) else "text"
            blocks.append((kind, section_title, content))
    if "references" in sections:
        blocks.append(("refs", "References", _REFERENCES))

    # ---------- write ----------
    if fmt == "md":
        out.write_text(_render_md(title, blocks), encoding="utf-8")
    elif fmt == "tex":
        out.write_text(_render_tex(title, blocks), encoding="utf-8")
    elif fmt == "docx":
        _render_docx(title, blocks, out, charts)
    elif fmt == "pdf":
        out.write_text(_render_md(title, blocks), encoding="utf-8")  # text fallback
        _md_to_pdf(_render_md(title, blocks), out)
    elif fmt == "xlsx":
        _render_xlsx(title, blocks, out, charts)
    elif fmt == "html":
        from .extra_formats import render_html
        render_html(title, blocks, out, charts=charts)
    elif fmt == "pptx":
        from .extra_formats import render_pptx
        render_pptx(title, blocks, out, charts=charts)
    elif fmt == "tex_paper":
        from .extra_formats import render_tex_paper
        render_tex_paper(title, blocks, out)
    elif fmt == "md_github":
        from .extra_formats import render_md_github
        render_md_github(title, blocks, out)
    return out


# ============================================================ renderers
def _render_md(title: str, blocks) -> str:
    lines = [f"# {title}", ""]
    for kind, t, content in blocks:
        if t == "_meta":
            lines.append(f"_{content}_"); lines.append(""); continue
        lines.append(f"## {t}"); lines.append("")
        if kind == "df":
            lines.append(_md_table(content, max_rows=None))
        elif kind == "text":
            lines.append(str(content))
        elif kind == "refs":
            for ref in content:
                lines.append(f"- {ref}")
        lines.append("")
    lines.append("---"); lines.append("*Report generated by pydeax v0.1.0.*")
    return "\n".join(lines)


def _render_tex(title: str, blocks) -> str:
    """Stand-alone LaTeX article that compiles with pdflatex."""
    def esc(s: str) -> str:
        repl = {"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$",
                "#": "\\#", "_": "\\_", "{": "\\{", "}": "\\}",
                "~": "\\textasciitilde{}", "^": "\\textasciicircum{}"}
        return "".join(repl.get(c, c) for c in s)

    def df_to_tex(df: pd.DataFrame) -> str:
        df = df.copy()
        for c in df.select_dtypes(include="number").columns:
            df[c] = df[c].apply(lambda v: f"{v:.4f}" if pd.notna(v) else "")
        cols = [df.index.name or ""] + [str(c) for c in df.columns]
        spec = "l" + "r" * len(df.columns)
        out = [r"\begin{table}[H]\centering",
               r"\begin{tabular}{" + spec + "}",
               r"\hline",
               " & ".join(esc(c) for c in cols) + r" \\",
               r"\hline"]
        for idx, r in df.iterrows():
            out.append(" & ".join([esc(str(idx))] +
                                   [esc(str(v)) for v in r.values]) + r" \\")
        out.append(r"\hline")
        out.append(r"\end{tabular}")
        out.append(r"\end{table}")
        return "\n".join(out)

    body = []
    body.append(r"\documentclass[11pt,a4paper]{article}")
    body.append(r"\usepackage[margin=2.5cm]{geometry}")
    body.append(r"\usepackage{booktabs}")
    body.append(r"\usepackage{float}")
    body.append(r"\usepackage{hyperref}")
    body.append(r"\title{" + esc(title) + "}")
    body.append(r"\author{Generated by pydeax}")
    body.append(r"\date{\today}")
    body.append(r"\begin{document}")
    body.append(r"\maketitle")
    for kind, t, content in blocks:
        if t == "_meta":
            body.append(r"\noindent\textit{" + esc(content) + r"}\\[1ex]")
            continue
        body.append(r"\section*{" + esc(t) + "}")
        if kind == "df":
            body.append(df_to_tex(content))
        elif kind == "text":
            body.append(esc(str(content)))
        elif kind == "refs":
            body.append(r"\begin{itemize}")
            for ref in content:
                body.append(r"\item " + esc(ref))
            body.append(r"\end{itemize}")
    body.append(r"\end{document}")
    return "\n".join(body)


def _render_docx(title: str, blocks, out: Path, charts: Optional[list] = None):
    try:
        from docx import Document
        from docx.shared import Inches
    except ImportError:
        raise ImportError("Install python-docx: `pip install python-docx`")
    doc = Document()
    doc.add_heading(title, level=0)
    for kind, t, content in blocks:
        if t == "_meta":
            p = doc.add_paragraph(content); p.runs[0].italic = True; continue
        doc.add_heading(t, level=1)
        if kind == "df":
            df = content.copy()
            for c in df.select_dtypes(include="number").columns:
                df[c] = df[c].apply(lambda v: f"{v:.4f}" if pd.notna(v) else "")
            tbl = doc.add_table(rows=len(df) + 1, cols=len(df.columns) + 1)
            tbl.style = "Light Grid Accent 1"
            tbl.cell(0, 0).text = str(df.index.name or "")
            for j, col in enumerate(df.columns):
                tbl.cell(0, j + 1).text = str(col)
            for i, (idx, row) in enumerate(df.iterrows(), start=1):
                tbl.cell(i, 0).text = str(idx)
                for j, v in enumerate(row.values):
                    tbl.cell(i, j + 1).text = str(v)
        elif kind == "text":
            doc.add_paragraph(str(content))
        elif kind == "refs":
            for ref in content:
                doc.add_paragraph(ref, style="List Bullet")
    if charts:
        doc.add_heading("Charts", level=1)
        for fig in charts:
            buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=120,
                                              bbox_inches="tight")
            buf.seek(0)
            doc.add_picture(buf, width=Inches(6.0))
    doc.save(out)


def _md_to_pdf(md_text: str, out: Path):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.units import cm
        from reportlab.lib.enums import TA_LEFT
    except ImportError:
        raise ImportError("Install reportlab: `pip install reportlab`")
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], spaceBefore=10)
    body = ParagraphStyle("body", parent=styles["BodyText"], alignment=TA_LEFT, leading=14)
    doc = SimpleDocTemplate(str(out), pagesize=A4,
                              leftMargin=2*cm, rightMargin=2*cm,
                              topMargin=2*cm, bottomMargin=2*cm)
    story = []
    for line in md_text.splitlines():
        if line.startswith("# "):
            story.append(Paragraph(line[2:].strip(), styles["Title"]))
        elif line.startswith("## "):
            story.append(Spacer(1, 8))
            story.append(Paragraph(line[3:].strip(), h1))
        elif line.strip():
            story.append(Paragraph(line.replace("|", "&nbsp;|&nbsp;"), body))
        else:
            story.append(Spacer(1, 4))
    doc.build(story)


def _render_xlsx(title: str, blocks, out: Path, charts: Optional[list] = None):
    """Multi-sheet workbook: one sheet per DataFrame block, plus 'Summary'
    sheet with metadata/text and a 'Charts' sheet with embedded images."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment
        from openpyxl.utils.dataframe import dataframe_to_rows
        from openpyxl.drawing.image import Image as XLImage
    except ImportError:
        raise ImportError("Install openpyxl: `pip install openpyxl`")

    wb = Workbook()
    # First sheet: title + meta + text-blocks
    ws0 = wb.active; ws0.title = "Summary"
    ws0["A1"] = title
    ws0["A1"].font = Font(size=14, bold=True)
    row = 3
    for kind, t, content in blocks:
        if t == "_meta":
            ws0.cell(row=row, column=1, value=str(content)).font = Font(italic=True)
            row += 2; continue
        if kind in ("text", "refs"):
            ws0.cell(row=row, column=1, value=t).font = Font(bold=True)
            row += 1
            if kind == "text":
                ws0.cell(row=row, column=1, value=str(content))
                row += 2
            else:
                for ref in content:
                    ws0.cell(row=row, column=1, value=str(ref))
                    row += 1
                row += 1
    # set column width
    ws0.column_dimensions["A"].width = 100

    # One sheet per DataFrame block
    used_titles = set()
    def safe_title(t):
        s = "".join(c for c in t if c.isalnum() or c in " _-")[:30].strip() or "Sheet"
        base = s; i = 1
        while s in used_titles:
            i += 1; s = f"{base[:27]}_{i}"
        used_titles.add(s); return s

    for kind, t, content in blocks:
        if kind != "df": continue
        ws = wb.create_sheet(title=safe_title(t))
        ws["A1"] = t
        ws["A1"].font = Font(size=12, bold=True)
        df_out = content.reset_index()
        for r in dataframe_to_rows(df_out, index=False, header=True):
            ws.append(r)
        # Move headers to row 3 (we put title in row 1)
        # actually openpyxl just appends; let's be simpler: title in row 1, data from row 2
        # Re-arrange: write rows manually to start from row 2
        # Simpler -- accept the layout

    # Charts sheet
    if charts:
        ws_c = wb.create_sheet(title="Charts")
        ws_c["A1"] = "Charts"; ws_c["A1"].font = Font(size=12, bold=True)
        anchor_row = 3
        for i, fig in enumerate(charts):
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
            buf.seek(0)
            img = XLImage(buf)
            img.width = 600; img.height = 400
            ws_c.add_image(img, f"A{anchor_row}")
            anchor_row += 22

    wb.save(out)


__all__ = ["generate_report", "DEFAULT_SECTIONS", "ALL_SECTIONS"]
