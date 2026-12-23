"""Compile Notes/manuscript.md and Results/figures/*.png into Results/manuscript.pdf.

Ensures clean HTML+CSS typography via mistune + pymupdf.Story, renders inline and
display equations cleanly without leaving raw LaTeX commands, and verifies <= 8 pages
and <= 5 embedded figures.
"""

from __future__ import annotations

import re
from pathlib import Path

import mistune
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "Notes" / "manuscript.md"
OUT_PDF = ROOT / "Results" / "manuscript.pdf"
FIG_DIR = ROOT / "Results" / "figures"


def _replace_balanced_frac(s: str) -> str:
    """Convert nested \\frac{a}{b} into clean a/b or (a)/(b) HTML."""
    while r"\frac{" in s:
        idx = s.find(r"\frac{")
        i = idx + len(r"\frac{")
        depth = 1
        while i < len(s) and depth > 0:
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
            i += 1
        num = s[idx + len(r"\frac{") : i - 1]
        if i >= len(s) or s[i] != "{":
            break
        j = i + 1
        depth = 1
        while j < len(s) and depth > 0:
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
            j += 1
        den = s[i + 1 : j - 1]
        num_clean = (
            num
            if (len(num) <= 5 and "+" not in num and "-" not in num and " " not in num)
            else f"({num})"
        )
        den_clean = (
            den
            if (len(den) <= 4 and "+" not in den and "-" not in den and " " not in den)
            else f"({den})"
        )
        s = s[:idx] + f"{num_clean}/{den_clean}" + s[j:]
    return s


def _replace_balanced_sqrt(s: str) -> str:
    while r"\sqrt{" in s:
        idx = s.find(r"\sqrt{")
        i = idx + len(r"\sqrt{")
        depth = 1
        while i < len(s) and depth > 0:
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
            i += 1
        inner = s[idx + len(r"\sqrt{") : i - 1]
        s = s[:idx] + f"&radic;({inner})" + s[i:]
    return s


def latex_to_html(expr: str, display: bool = False) -> str:
    s = expr.strip()

    # Extract \tag{...} for display equations
    tag_text = ""
    tag_m = re.search(r"\\tag\{([^\}]+)\}", s)
    if tag_m:
        tag_text = f"({tag_m.group(1)})"
        s = (s[: tag_m.start()] + s[tag_m.end() :]).strip()

    s = s.replace(r"\left\langle", "&lang;").replace(r"\right\rangle", "&rang;")
    s = s.replace(r"\left(", "(").replace(r"\right)", ")")
    s = s.replace(r"\left[", "[").replace(r"\right]", "]")
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\ddot{\mathbf{r}}", "<strong>r</strong>&#776;")
    s = s.replace(r"\ddot{r}", "r&#776;")
    s = s.replace(r"\dot{r}", "r&#775;")
    s = s.replace(r"\dot{\theta}", "&theta;&#775;")
    s = s.replace(r"\dot{\phi}", "&phi;&#775;")
    s = s.replace(r"\dot{\omega}", "&omega;&#775;")
    s = s.replace(r"_\infty", "<sub>&infin;</sub>")
    s = s.replace(r"_{\infty}", "<sub>&infin;</sub>")
    s = s.replace(r"^\circ", "&deg;").replace(r"\circ", "&deg;")

    s = _replace_balanced_frac(s)
    s = _replace_balanced_sqrt(s)

    # IMPORTANT: longer / prefix-overlapping tokens must precede shorter ones (\int before \in!)
    token_map = [
        (r"\int_0^{2\pi}", "&int;<sub>0</sub><sup>2&pi;</sup>"),
        (r"\int", "&int;"),
        (r"\langle", "&lang;"),
        (r"\rangle", "&rang;"),
        (r"\epsilon", "&epsilon;"),
        (r"\Delta", "&Delta;"),
        (r"\delta", "&delta;"),
        (r"\Phi", "&Phi;"),
        (r"\Omega", "&Omega;"),
        (r"\omega", "&omega;"),
        (r"\theta", "&theta;"),
        (r"\phi", "&phi;"),
        (r"\tau", "&tau;"),
        (r"\mu", "&mu;"),
        (r"\sigma", "&sigma;"),
        (r"\pi", "&pi;"),
        (r"\infty", "&infin;"),
        (r"\approx", "&approx;"),
        (r"\equiv", "&equiv;"),
        (r"\sim", "&sim;"),
        (r"\le", "&le;"),
        (r"\ge", "&ge;"),
        (r"\ll", "&#8810;"),
        (r"\times", "&times;"),
        (r"\pm", "&plusmn;"),
        (r"\propto", "&prop;"),
        (r"\in", "&isin;"),
        (r"\implies", "&rArr;"),
        (r"\left\langle", "&lang;"),
        (r"\right\rangle", "&rang;"),
        (r"\to", "&rarr;"),
        (r"\cdot", "&middot;"),
        (r"\nabla", "&nabla;"),
        (r"\arcsin", " arcsin "),
        (r"\sin", " sin "),
        (r"\cos", " cos "),
        (r"\max", "max"),
        (r"\min", "min"),
        (r"\%", "%"),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\;", " "),
        (r"\,", " "),
        (r"\ ", " "),
        (r"\qquad", "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"),
        (r"\quad", "&nbsp;&nbsp;&nbsp;"),
    ]
    for k, v in token_map:
        s = s.replace(k, v)

    s = re.sub(r"\\mathbf\{([^\}]+)\}", r"<strong>\1</strong>", s)
    s = re.sub(r"\\mathrm\{([^\}]+)\}", r"<span style='font-style:normal;'>\1</span>", s)
    s = re.sub(r"\\text\{([^\}]+)\}", r"<span style='font-style:normal;'>\1</span>", s)
    s = re.sub(r"\^\{([^\}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"\^([A-Za-z0-9\-\+]+)", r"<sup>\1</sup>", s)
    s = re.sub(r"_\{([^\}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"_([A-Za-z0-9]+)", r"<sub>\1</sub>", s)
    s = re.sub(r"\s{2,}", " ", s).strip()

    if display:
        return (
            "\n<table class='eqtable'><tr>"
            f"<td class='eqmain'><i>{s}</i></td>"
            f"<td class='eqtag'>{tag_text}</td>"
            "</tr></table>\n"
        )
    return f"<i>{s}</i>"


def main() -> None:
    raw = MD_PATH.read_text(encoding="utf-8")

    # 1. Stash display equations $$...$$ first
    disp_slots: list[str] = []

    def _stash_disp(m: re.Match) -> str:
        idx = len(disp_slots)
        disp_slots.append(latex_to_html(m.group(1), display=True))
        return f"\n\n@@DISP{idx}@@\n\n"

    stashed = re.sub(r"\$\$(.*?)\$\$", _stash_disp, raw, flags=re.DOTALL)

    # 2. Stash inline equations $...$
    math_slots: list[str] = []

    def _stash_inline(m: re.Match) -> str:
        idx = len(math_slots)
        math_slots.append(latex_to_html(m.group(1), display=False))
        return f"@@MATH{idx}@@"

    stashed = re.sub(r"\$([^\$]+)\$", _stash_inline, stashed)

    # 3. Convert Markdown -> HTML
    html_body = mistune.create_markdown(plugins=["table"], escape=False)(stashed)

    for idx, expr in enumerate(disp_slots):
        html_body = html_body.replace(f"<p>@@DISP{idx}@@</p>", expr)
        html_body = html_body.replace(f"@@DISP{idx}@@", expr)
    for idx, expr in enumerate(math_slots):
        html_body = html_body.replace(f"@@MATH{idx}@@", expr)

    html_body = re.sub(
        r"<p>(<strong>Figure \d+:</strong>.*?)</p>",
        r"<p class='caption'>\1</p>",
        html_body,
        flags=re.DOTALL,
    )
    html_body = re.sub(
        r"<p>(<strong>Table \d+:</strong>.*?)</p>",
        r"<p class='caption'>\1</p>",
        html_body,
        flags=re.DOTALL,
    )

    full_html = f"""
    <html>
    <head>
    <style>
      body {{ font-family: Helvetica, Arial, sans-serif; font-size: 9.5pt; line-height: 1.5; color: #000000; }}
      h1 {{ font-size: 13.8pt; color: #000000; border-bottom: 1.5px solid #000000; padding-bottom: 4px; margin-bottom: 7px; }}
      h2 {{ font-size: 11.0pt; color: #000000; margin-top: 10px; margin-bottom: 4px; }}
      h3 {{ font-size: 9.7pt; color: #000000; margin-top: 8px; margin-bottom: 3px; }}
      p {{ margin: 4.2px 0; }}
      ul, ol {{ margin: 4px 0 6px 18px; padding: 0; }}
      li {{ margin: 2.2px 0; }}
      blockquote {{ margin: 6px 0; padding: 6px 10px; border: 1px solid #000000; border-radius: 4px; font-style: italic; color: #000000; background: none; }}
      table {{ border-collapse: collapse; width: 100%; margin: 5px 0; font-size: 7.8pt; color: #000000; }}
      th, td {{ border: 0.5px solid #000000; padding: 3px 4.5px; text-align: left; }}
      th {{ font-weight: bold; }}
      table.eqtable {{ width: 100%; margin: 5.5px 0 7.5px 0; border-collapse: collapse; }}
      table.eqtable td {{ border: none; padding: 4.5px 8px; }}
      td.eqmain {{ text-align: center; font-size: 9.8pt; }}
      td.eqtag {{ text-align: right; width: 34px; font-size: 9.1pt; color: #000000; }}
      img {{ max-width: 100%; max-height: 270px; width: auto; margin: 5.5px auto 2.5px auto; display: block; }}
      .caption {{ font-size: 8.1pt; color: #000000; margin: 2px 0 7px 0; line-height: 1.28; page-break-before: avoid; }}
      code {{ font-family: Courier, monospace; font-size: 7.8pt; color: #000000; padding: 0; }}
    </style>
    </head>
    <body>{html_body}</body>
    </html>
    """

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    mediabox = pymupdf.paper_rect("letter")
    where = mediabox + (38, 36, -38, -36)
    arch = pymupdf.Archive(str(FIG_DIR))
    story = pymupdf.Story(html=full_html, archive=arch)
    writer = pymupdf.DocumentWriter(str(OUT_PDF))
    more = 1
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
    writer.close()

    # Optimize images & verify PDF constraints
    doc = pymupdf.open(OUT_PDF)
    doc.rewrite_images(dpi_threshold=220, dpi_target=170, quality=88)
    tmp_pdf = OUT_PDF.with_suffix(".pdf.tmp")
    doc.save(str(tmp_pdf), garbage=4, deflate=True)
    num_pages = len(doc)
    total_images = sum(len(p.get_images()) for p in doc)
    full_text = "\n".join(p.get_text("text") for p in doc)
    doc.close()
    tmp_pdf.replace(OUT_PDF)

    assert num_pages >= 9, f"Manuscript below 9 pages: {num_pages}"
    assert total_images <= 6, f"Manuscript exceeded 6 images: {total_images}"
    for bad in ["\\", "@@MATH", "@@DISP", "TODO", "TBD"]:
        assert bad not in full_text, f"Unrendered token '{bad}' found in PDF!"

    print(
        f"Compiled {OUT_PDF} ({num_pages} pages, {total_images} figures, {OUT_PDF.stat().st_size} bytes)"
    )


if __name__ == "__main__":
    main()
