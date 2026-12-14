"""Typeset report.md. Install markdown, reportlab and pypdf alongside matplotlib."""

from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape, quoteattr

import markdown
import matplotlib
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

from make_figure import make_figure


HERE = Path(__file__).resolve().parent
REPO = "https://github.com/heliapmn/labor-causal-ml"
SOURCE = f"{REPO}/blob/main/reports/research/report.md"
PAGE_W, PAGE_H = A4
LEFT, TOP, BOTTOM = 49, PAGE_H - 61, 43
WIDTH = PAGE_W - 2 * LEFT
INK, MUTED, TEAL = "#192f39", "#475e68", "#08696c"


def register_fonts():
    directory = Path(matplotlib.get_data_path()) / "fonts/ttf"
    pdfmetrics.registerFont(TTFont("Mono", str(directory / "DejaVuSansMono.ttf")))
    for family, italic in (("Serif", "Italic"), ("Sans", "Oblique")):
        faces = [("", ""), ("B", "-Bold"), ("I", "-" + italic), ("BI", "-Bold" + italic)]
        for key, suffix in faces:
            path = directory / f"DejaVu{family}{suffix}.ttf"
            pdfmetrics.registerFont(TTFont(family + key, str(path)))
        pdfmetrics.registerFontFamily(family, family, family + "B", family + "I", family + "BI")


def inline(node):
    """Translate the report's inline Markdown markup for a ReportLab paragraph."""
    content = escape(node.text or "")
    for item in node:
        inside = inline(item)
        if item.tag == "a":
            href = quoteattr(urljoin(SOURCE, item.attrib["href"]))
            content += f'<a href={href} color="{TEAL}"><u>{inside}</u></a>'
        elif item.tag in ("strong", "em", "code", "br"):
            tags = {"strong": ("<b>", "</b>"), "em": ("<i>", "</i>"),
                    "code": ('<font name="Mono">', "</font>"), "br": ("<br/>", "")}
            opening, closing = tags[item.tag]
            content += opening + inside + closing
        else:
            raise ValueError(f"Unsupported inline element: {item.tag}")
        content += escape(item.tail or "")
    return content


def style(font, size, leading, color=INK, **options):
    return ParagraphStyle("body", fontName=font, fontSize=size, leading=leading,
                          textColor=colors.HexColor(color), **options)


def table(node, scale):
    rows = node.findall("./thead/tr") + node.findall("./tbody/tr")
    values = [[inline(cell) for cell in row] for row in rows]
    weights = [max(7, min(43, max(len("".join(c.itertext())) for c in col))) ** 0.7
               for col in zip(*rows)]
    widths = [WIDTH * w / sum(weights) for w in weights]
    cells = []
    for index, row in enumerate(values):
        face, color = ("SansB", "#ffffff") if index == 0 else ("Sans", INK)
        cell_style = style(face, 8.5 * scale, 11.4 * scale, color)
        cells.append([Paragraph(value, cell_style) for value in row])
    return Table(cells, colWidths=widths, style=TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eff4f4")]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.65, colors.HexColor("#91a9ac")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5 * scale),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5 * scale),
    ]))


def lay_out(section, canvas, scale):
    """Measure one Markdown section. Use its explicit print break as the page boundary."""
    blocks = []
    y = TOP
    for node in section:
        tag = node.tag
        indent = 0
        before, after = 0, 8
        if tag in ("h1", "h2", "h3"):
            font, size, leading = {"h1": ("SerifB", 24, 29), "h2": ("SansB", 17, 21),
                                   "h3": ("SansB", 12, 16)}[tag]
            flow = Paragraph(inline(node), style(font, size*scale, leading*scale))
            before, after = (7 if blocks else 0), (12 if tag == "h1" else 7)
        elif tag == "p" and node.find("img") is not None:
            if len(node) != 1 or node[0].get("src") != "earnings-comparisons.svg":
                raise ValueError("Unrecognized figure or inline image")
            flow = Spacer(WIDTH, WIDTH * 7.4 / 9.4)
        elif tag == "p":
            flow = Paragraph(inline(node), style("Serif", 10.6*scale, 15*scale))
        elif tag in ("ul", "ol"):
            lines = []
            for n, item in enumerate(node, 1):
                marker = "•" if tag == "ul" else f"{n}."
                lines.append(Paragraph(inline(item), style("Serif", 10.4*scale, 14.5*scale,
                                       leftIndent=14, bulletIndent=0, bulletFontName="Sans"),
                                       bulletText=marker))
            flow = Table([[line] for line in lines], colWidths=[WIDTH], style=TableStyle([
                ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
        elif tag == "table":
            flow = table(node, scale)
        elif tag == "pre":
            commands = escape("".join(node.itertext()).rstrip()).replace("\n", "<br/>")
            flow = Paragraph(commands, style("Mono", 8.8*scale, 12.2*scale,
                             backColor=colors.HexColor("#eef3f3"), borderPadding=6))
            indent, before, after = 6, 4, 12
        else:
            raise ValueError(f"Unsupported Markdown block: {tag}")
        y -= before * scale
        _, height = flow.wrapOn(canvas, WIDTH - 2*indent, y - BOTTOM)
        y -= height
        blocks.append((flow, LEFT + indent, y))
        y -= after * scale
    return blocks


def main():
    register_fonts()
    source = (HERE / "report.md").read_text(encoding="utf-8")
    pages = [ET.fromstring("<document>" + markdown.markdown(section, extensions=["tables", "fenced_code"])
                           + "</document>") for section in source.split("<!-- pagebreak -->")]
    body, chart = BytesIO(), BytesIO()
    writer_canvas = Canvas(body, pagesize=A4, invariant=True, pageCompression=True)
    title = "".join(pages[0].find("h1").itertext())
    figure_placements = []
    for number, page in enumerate(pages, 1):
        for scale in (1, 0.97, 0.94, 0.91, 0.88):
            blocks = lay_out(page, writer_canvas, scale)
            if blocks[-1][2] >= BOTTOM:
                break
        else:
            raise ValueError(f"Page {number} is too long. Adjust the Markdown page break.")
        writer_canvas.setFont("SansB", 8)
        writer_canvas.setFillColor(colors.HexColor(TEAL))
        writer_canvas.drawString(LEFT, PAGE_H-33, "NATIONAL SUPPORTED WORK")
        writer_canvas.setFillColor(colors.HexColor(MUTED))
        writer_canvas.setFont("Sans", 8)
        writer_canvas.drawRightString(PAGE_W-LEFT, PAGE_H-33, "Labor economics  /  Research report")
        writer_canvas.setStrokeColor(colors.HexColor("#c1cfd1"))
        writer_canvas.line(LEFT, PAGE_H-42, PAGE_W-LEFT, PAGE_H-42)
        writer_canvas.drawString(LEFT, 24, "github.com/heliapmn/labor-causal-ml")
        writer_canvas.linkURL(REPO, (LEFT, 21, LEFT+168, 34))
        writer_canvas.drawRightString(PAGE_W-LEFT, 24, f"{number} / {len(pages)}")
        for flow, x, y in blocks:
            if isinstance(flow, Spacer):
                figure_placements.append((number-1, x, y))
            else:
                flow.drawOn(writer_canvas, x, y)
        writer_canvas.showPage()
    writer_canvas.save()

    matplotlib.rcParams["pdf.fonttype"] = 42
    figure = make_figure()
    figure.savefig(chart, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    figure_page = PdfReader(chart).pages[0]
    writer = PdfWriter(clone_from=body)
    for index, x, y in figure_placements:
        position = Transformation().scale(WIDTH/float(figure_page.mediabox.width)).translate(x, y)
        writer.pages[index].merge_transformed_page(figure_page, position)
    for number, page in enumerate(pages):
        writer.add_outline_item("".join(page[0].itertext()), number)
    writer.metadata = None
    writer.add_metadata({"/Title": title, "/Subject": "National Supported Work and survey comparison groups",
                         "/Creator": "labor-causal-ml / reports/research/build_pdf.py"})
    with (HERE / "report.pdf").open("wb") as handle:
        writer.write(handle)


if __name__ == "__main__":
    main()
