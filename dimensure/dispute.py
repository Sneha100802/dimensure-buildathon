"""Build a courier claim PDF and export classified findings."""

from dataclasses import dataclass
from html import escape
from io import BytesIO
import json
from pathlib import Path
from typing import TypedDict

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import CondPageBreak, Flowable, LongTable, Paragraph, SimpleDocTemplate, Spacer, TableStyle

from .config import RateCard
from .formatting import DUPLICATE_CHARGE_NOTE, RATE_BASIS, format_rupees, format_weight


NAVY = "#0F1B33"
TEAL = "#14B8A6"
ORANGE = "#F59E0B"
INK = colors.HexColor(NAVY)
MUTED = colors.HexColor("#4C5F75")
RULE = colors.HexColor("#D5E0EA")
LIGHT = colors.HexColor("#F4F7FA")
MARGIN = 36
TABLE_COLUMNS = [
    ("AWB", 0.20),
    ("Date", 0.13),
    ("Declared / expected<br/>wt (kg)", 0.16),
    ("Charged<br/>wt (kg)", 0.12),
    ("Charged<br/>amount", 0.13),
    ("Expected<br/>amount", 0.13),
    ("Difference", 0.13),
]
EXPORT_BUCKETS = {"Recoverable": "RECOVERABLE", "Preventable": "PREVENTABLE"}


@dataclass(frozen=True)
class SellerDetails:
    """Optional prefilled values for the editable fields in the dispute PDF."""

    name: str = ""
    address: str = ""
    email: str = ""
    phone: str = ""


class ClaimRow(TypedDict):
    """One recoverable charge with amounts already computed by the engine."""

    awb: str
    date: str | None
    declared_weight_kg: float | None
    expected_weight_kg: float | None
    charged_weight_kg: float | None
    expected_amount: float | None
    charged_amount: float
    loss_rs: float
    duplicate_charge: bool


class ClaimSummary(TypedDict):
    """Shared data for PDF and plain-text dispute letters."""

    rows: list[ClaimRow]
    total_refund_rs: float


def _optional_float(value: object) -> float | None:
    """Convert a numeric dataframe scalar into a JSON-safe claim value."""
    return None if pd.isna(value) else float(value)


def summarise_recoverable_rows(results: pd.DataFrame) -> ClaimSummary:
    """Prepare quantified recoverable findings in original billing order.

    Carrier errors use carrier-measured expectations. Repeated charges have
    zero additional expected cost and no expected weight for an extra shipment.
    """
    claims = results.loc[results["bucket"].eq("RECOVERABLE") & results["loss_rs"].gt(0)]
    rows: list[ClaimRow] = []
    for row in claims.itertuples(index=False):
        duplicate = row.category == "DUPLICATE"
        rows.append(
            {
                "awb": str(row.awb).strip(),
                "date": None if pd.isna(row.date) else pd.Timestamp(row.date).date().isoformat(),
                "declared_weight_kg": _optional_float(row.expected_declared_kg),
                "expected_weight_kg": None if duplicate else _optional_float(row.expected_carrier_kg),
                "charged_weight_kg": _optional_float(row.charged_weight_kg),
                "expected_amount": 0.0 if duplicate else _optional_float(row.expected_carrier_cost),
                "charged_amount": float(row.loss_rs if duplicate else row.charged_amount),
                "loss_rs": float(row.loss_rs),
                "duplicate_charge": duplicate,
            }
        )
    return {"rows": rows, "total_refund_rs": round(float(claims["loss_rs"].sum()), 2)}


class _SellerForm(Flowable):
    """Lay out AcroForm widgets as part of the first-page letter content."""

    def __init__(self, seller: SellerDetails) -> None:
        super().__init__()
        self.seller = seller
        self.height = 112

    def wrap(self, availWidth: float, availHeight: float) -> tuple[float, float]:
        self.width = availWidth
        return self.width, self.height

    def draw(self) -> None:
        left = self.width * 0.55
        right = self.width - left - 16
        fields = (
            ("seller_name", "Seller or business name", self.seller.name, 0, 83, left, 23),
            ("seller_email", "Email", self.seller.email, left + 16, 83, right, 23),
            ("seller_address", "Postal address", self.seller.address, 0, 15, left, 45),
            ("seller_phone", "Phone", self.seller.phone, left + 16, 37, right, 23),
        )
        for name, label, value, x, y, width, height in fields:
            self.canv.setFont("Helvetica-Bold", 9)
            self.canv.setFillColor(MUTED)
            self.canv.drawString(x, y + height + 4, label)
            self.canv.acroForm.textfieldRelative(
                name=name,
                tooltip=label,
                value=value,
                x=x,
                y=y,
                width=width,
                height=height,
                fontName="Helvetica",
                fontSize=10,
                textColor=INK,
                fillColor=LIGHT,
                borderColor=RULE,
                borderWidth=0.75,
                fieldFlags="multiline" if name == "seller_address" else "",
                maxlen=240 if name == "seller_address" else 100,
            )


def _page_footer(canvas: Canvas, document: SimpleDocTemplate) -> None:
    """Draw running page numbers outside the letter content."""
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.line(MARGIN, 29, A4[0] - MARGIN, 29)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(MARGIN, 17, f"{RATE_BASIS} apply to all amounts")
    canvas.drawRightString(A4[0] - MARGIN, 17, f"Page {document.page}")
    canvas.restoreState()


def _weight_cell(weight: float | None) -> str:
    """Format a weight for a table that already specifies kilograms."""
    return format_weight(weight).removesuffix(" kg") if weight is not None else "-"


def _claim_table(rows: list[ClaimRow], width: float) -> LongTable:
    """Build the AWB schedule with a header repeated on continuation pages."""
    header = ParagraphStyle(
        "ClaimHeader", fontName="Helvetica-Bold", fontSize=8.5, leading=10.5, textColor=colors.white
    )
    header_number = ParagraphStyle("ClaimHeaderNumber", parent=header, alignment=TA_RIGHT)
    awb_style = ParagraphStyle("AWB", fontSize=8.5, leading=11, textColor=INK)
    cells = [
        [Paragraph(label, header if index < 2 else header_number)
         for index, (label, _) in enumerate(TABLE_COLUMNS)]
    ]
    for row in rows:
        expected_amount = row["expected_amount"]
        duplicate = row["duplicate_charge"]
        awb_text = escape(row["awb"])
        if duplicate:
            awb_text += f"<br/>{DUPLICATE_CHARGE_NOTE}"
        expected_weights = (
            "-" if duplicate else f"{_weight_cell(row['declared_weight_kg'])} / {_weight_cell(row['expected_weight_kg'])}"
        )
        cells.append(
            [
                Paragraph(awb_text, awb_style),
                row["date"] or "-",
                expected_weights,
                _weight_cell(row["charged_weight_kg"]),
                format_rupees(row["charged_amount"]),
                format_rupees(expected_amount) if not duplicate and expected_amount is not None else "-",
                format_rupees(row["loss_rs"]),
            ]
        )
    table = LongTable(
        cells, colWidths=[share * width for _, share in TABLE_COLUMNS],
        repeatRows=1, splitByRow=1, splitInRow=1, hAlign="LEFT",
    )
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("FONTNAME", (-1, 1), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (-1, -1), 8.5),
        ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
    ]))
    return table


def _deliver(content: bytes, destination: str | Path | None) -> bytes:
    """Return export bytes and optionally save them to an explicit path."""
    if destination is not None:
        Path(destination).write_bytes(content)
    return content


def generate_dispute_pdf(
    results: pd.DataFrame,
    *,
    seller_details: SellerDetails | None = None,
    explanation: str = "",
    draft: str = "",
    rate_card: RateCard | None = None,
    destination: str | Path | None = None,
) -> bytes:
    """Render an A4 claim, placing the supplied draft before its paginated AWB schedule."""
    claim = summarise_recoverable_rows(results)
    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=A4, title="Courier billing dispute", author="DimenSure",
        leftMargin=MARGIN - 6, rightMargin=MARGIN - 6, topMargin=35, bottomMargin=40,
    )
    title = ParagraphStyle("Title", fontName="Helvetica-Bold", fontSize=25, leading=30, textColor=INK)
    body = ParagraphStyle("Letter", fontName="Helvetica", fontSize=10.5, leading=15, textColor=INK)
    refund = ParagraphStyle(
        "Refund", parent=body, fontName="Helvetica-Bold", fontSize=13, leading=19,
        leftIndent=8, rightIndent=8, borderPadding=(5, 8, 5, 8), backColor=colors.HexColor("#E0F7F3"),
    )
    heading = ParagraphStyle(
        "Schedule", parent=body, fontName="Helvetica-Bold", fontSize=12, leading=16
    )
    story = [
        Paragraph("Courier billing dispute", title),
        Spacer(1, 16),
        _SellerForm(seller_details or SellerDetails()),
    ]
    if draft.strip():
        # The rendered draft has text rows for email. The PDF presents those same rows as a table.
        prose = "\n".join(
            line for line in draft.splitlines()
            if not (line.startswith("- AWB ") and " | Refund " in line)
        )
        for paragraph in prose.strip().split("\n\n"):
            if paragraph.strip():
                story.extend([Spacer(1, 7), Paragraph(escape(paragraph).replace("\n", "<br/>"), body)])
    else:
        story.extend([
            Paragraph("Dear Courier Billing Team,", body),
            Spacer(1, 7),
            Paragraph(
                "Please review the shipment charges below and apply a credit for the differences shown."
                if claim["rows"] else "The audit identified no recoverable charges.",
                body,
            ),
        ])
    story.extend([
        Spacer(1, 12),
        Paragraph(f"Total refund requested &nbsp; {format_rupees(claim['total_refund_rs'])}", refund),
    ])
    if rate_card is not None:
        story.extend([
            Spacer(1, 7),
            Paragraph(
                f"{RATE_BASIS} use a divisor of {rate_card.volumetric_divisor:g}, "
                f"{format_weight(rate_card.slab_kg)} slabs and {format_rupees(rate_card.rate_per_slab)} per slab.",
                body,
            ),
        ])
    if explanation.strip():
        for paragraph in explanation.strip().split("\n\n"):
            story.extend([Spacer(1, 9), Paragraph(escape(paragraph).replace("\n", "<br/>"), body)])
    if claim["rows"]:
        story.extend([
            CondPageBreak(93),
            Spacer(1, 15),
            Paragraph("Disputed shipments", heading),
            _claim_table(claim["rows"], document.width - 12),
        ])
    if not draft.strip():
        story.extend([Spacer(1, 12), Paragraph("Kind regards,<br/>The Seller", body)])
    document.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)
    return _deliver(output.getvalue(), destination)


def _findings_for_export(results: pd.DataFrame, rate_card: RateCard | None) -> pd.DataFrame:
    """Keep flagged rows and serialize machine-readable evidence as JSON."""
    findings = results.loc[results["bucket"].isin(EXPORT_BUCKETS.values())].copy()
    if rate_card is not None:
        findings = findings.assign(
            rate_basis=RATE_BASIS,
            assumed_volumetric_divisor=rate_card.volumetric_divisor,
            assumed_slab_kg=rate_card.slab_kg,
            assumed_rate_per_slab_rs=rate_card.rate_per_slab,
        )
    if "evidence" in findings:
        findings["evidence"] = findings["evidence"].map(
            lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
            if isinstance(value, dict) else value
        )
    return findings


def _csv_value(value: object) -> object:
    """Keep source text from being interpreted as a formula when opened in Excel."""
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def export_findings_csv(
    results: pd.DataFrame, destination: str | Path | None = None, *, rate_card: RateCard | None = None
) -> bytes:
    """Export recoverable and preventable findings in one UTF-8 CSV."""
    findings = _findings_for_export(results, rate_card)
    for column in findings.select_dtypes(include=["object", "string"]).columns:
        findings[column] = findings[column].map(_csv_value)
    findings.columns = [_csv_value(column) for column in findings.columns]
    return _deliver(findings.to_csv(index=False).encode("utf-8-sig"), destination)


def export_findings_excel(
    results: pd.DataFrame, destination: str | Path | None = None, *, rate_card: RateCard | None = None
) -> bytes:
    """Export findings into separate Recoverable and Preventable XLSX worksheets."""
    findings = _findings_for_export(results, rate_card)
    workbook = Workbook(write_only=True)
    money_columns = {
        "charged_amount", "expected_declared_cost", "expected_carrier_cost", "loss_rs", "assumed_rate_per_slab_rs",
    }
    header_fill = PatternFill("solid", fgColor=NAVY.removeprefix("#"))
    header_font = Font(color="FFFFFF", bold=True)
    header_alignment = Alignment(vertical="center")
    for (sheet_name, bucket), accent in zip(EXPORT_BUCKETS.items(), (TEAL, ORANGE), strict=True):
        sheet = workbook.create_sheet(sheet_name)
        sheet.sheet_properties.tabColor = accent.removeprefix("#")
        selection = findings.loc[findings["bucket"].eq(bucket)]
        for index, column in enumerate(findings.columns, start=1):
            length = selection[column].astype("string").str.len().max()
            width = max(len(column), int(length) if pd.notna(length) else 0) + 3
            sheet.column_dimensions[get_column_letter(index)].width = min(max(width, 13), 48)
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = f"A1:{get_column_letter(len(findings.columns))}{len(selection) + 1}"
        sheet.row_dimensions[1].height = 22
        headers = []
        for column in findings.columns:
            cell = WriteOnlyCell(sheet, value=column)
            cell.data_type = "s"
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = header_alignment
            headers.append(cell)
        sheet.append(headers)

        for row in selection.itertuples(index=False, name=None):
            cells = []
            for column, value in zip(selection.columns, row, strict=True):
                if pd.isna(value):
                    cells.append(None)
                    continue
                if column == "date":
                    value = pd.Timestamp(value).date()
                cell = WriteOnlyCell(sheet, value=value)
                if isinstance(value, str):
                    cell.data_type = "s"
                if column == "date":
                    cell.number_format = "yyyy-mm-dd"
                elif column in money_columns:
                    cell.number_format = '"Rs. "#,##0.00'
                elif column.endswith("_kg"):
                    cell.number_format = "0.0#####"
                cells.append(cell)
            sheet.append(cells)

    output = BytesIO()
    workbook.save(output)
    return _deliver(output.getvalue(), destination)
