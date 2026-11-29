"""Streamlit workspace for auditing courier bills and preparing disputes."""

from functools import partial
from hashlib import sha256
from html import escape
import logging
from math import isfinite
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dimensure.ai import ColumnMappingError, dispute_letter, explain_findings, map_columns
from dimensure.classify import (
    AuditSummary,
    CauseFinding,
    FindingsSummary,
    classify_shipments,
    summarise,
    summarise_findings,
)
from dimensure.config import RateCard, load_courier_presets, load_rate_card
from dimensure.dispute import (
    SellerDetails,
    export_findings_csv,
    export_findings_excel,
    generate_dispute_pdf,
    summarise_recoverable_rows,
)
from dimensure.engine import CARRIER_DIMENSIONS, DECLARED_DIMENSIONS
from dimensure.formatting import describe_divisor, format_dimensions, format_rupees, format_weight
from dimensure.inputs import MAX_ROWS, MAX_UPLOAD_MB, UploadError, read_upload
from dimensure.schema import (
    COMBINED_DIMENSIONS,
    STANDARD_BILLING_SCHEMA,
    STANDARD_CATALOGUE_SCHEMA,
    billing_mapping_fields,
    expand_billing_dimensions,
    split_weight_units,
    suggest_combined_dimensions,
    validate_dataframe,
)


ROOT = Path(__file__).resolve().parent
logger = logging.getLogger("dimensure.app")
PAGE_SIZE = 250
NAVY = "#0F1B33"
TEAL = "#14B8A6"
ORANGE = "#F59E0B"
RED = "#E11D48"
FONT = "Segoe UI, system-ui, sans-serif"
SCHEMAS = {"catalogue": STANDARD_CATALOGUE_SCHEMA, "billing": STANDARD_BILLING_SCHEMA}
BUCKETS = {"RECOVERABLE": "Recoverable", "PREVENTABLE": "Preventable", "NONE": "None"}
CAUSES = {
    "CARRIER_ERROR": "Carrier billing error",
    "DUPLICATE": "Duplicate AWB",
    "CATALOGUE_WRONG": "Catalogue dimensions",
    "OVERSIZED_BOX": "Oversized packaging",
    "OK": "No issue found",
}
CAUSE_COLORS = dict(zip(CAUSES, [TEAL, TEAL, ORANGE, ORANGE, "#CBD5E1"], strict=True))

STYLES = """
<style>
:root {
    --navy: #0F1B33; --teal: #14B8A6; --orange: #F59E0B; --red: #E11D48;
    --border: #DEE6F0; --muted: #51627B; --font: "Segoe UI", system-ui, sans-serif;
}
.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp button,
.stApp input, .stApp textarea, [data-baseweb="select"], [data-baseweb="popover"] {
    font-family: var(--font);
}
footer, [data-testid="stFooter"], #MainMenu,
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"] { display: none !important; }
[data-testid="stHeader"] { background: #F4F7FB; height: 2.85rem; }
[data-testid="stMainBlockContainer"] {
    max-width: 1376px; padding: 3.2rem 2.5rem 4.5rem;
}
[data-testid="stSidebar"] {
    background: #EAF0F8; border-right: 1px solid #DCE5F1;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { min-width: 0; }
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 2.25rem 1.15rem 1.4rem; }
.sidebar-brand { display: flex; gap: .6rem; align-items: center; font-size: 1.18rem; font-weight: 750; }
.brand-icon {
    display: inline-grid; place-items: center; width: 2rem; height: 2rem; border-radius: .58rem;
    background: var(--navy); color: #67E8DA; font-size: 1.16rem; flex-shrink: 0;
}
.sidebar-section { margin-top: 1.1rem; border-top: 1px solid #D4DFED; padding-top: 1.1rem; }
.sidebar-note {
    padding: .75rem .85rem; border-left: 3px solid var(--teal); background: #F6F9FD;
    color: #40536D; font-size: .82rem; border-radius: 0 .55rem .55rem 0;
}
.st-key-hero {
    position: relative; isolation: isolate; overflow: hidden; border-radius: 1.15rem;
    padding: 2.45rem 2.65rem 2.35rem; gap: 1.05rem;
    background: linear-gradient(110deg, #0F1B33 36%, #142741 75%, #123D48);
    box-shadow: 0 14px 36px #1527481A;
}
.hero-copy { position: relative; z-index: 1; max-width: 36rem; }
.hero-copy h1 {
    padding: 0; margin: 0; color: #FFF; font-size: clamp(2.75rem, 6vw, 4.25rem);
    line-height: 1; letter-spacing: -.07em; font-weight: 760;
}
.hero-tagline { color: #83F0E4; font-size: clamp(1.1rem, 3vw, 1.65rem); margin: .65rem 0 .65rem; font-weight: 620; }
.hero-description { color: #CFD9E7; line-height: 1.55; max-width: 30rem; margin: 0; font-size: .97rem; }
.st-key-hero [data-testid="stButton"] { position: relative; z-index: 1; }
.st-key-hero button[kind="primary"] {
    color: #092A30; background: #51DFCD; border: 1px solid #51DFCD;
    font-weight: 700; box-shadow: 0 4px 12px #0003;
}
.st-key-hero button[kind="primary"]:hover { color: #092A30; background: #89F3E5; border-color: #89F3E5; }
.hero-art {
    position: absolute; z-index: -1; right: 0; top: 0; bottom: 0; width: 43%;
    background-image: linear-gradient(#93E7DD15 1px, transparent 1px),
        linear-gradient(90deg,#93E7DD15 1px,transparent 1px);
    background-size: 26px 26px; mask-image: linear-gradient(90deg, transparent, black 22%);
}
.parcel {
    position: absolute; width: 220px; aspect-ratio: 1.2;
    left: 51%; top: 50%; transform: translate(-50%,-50%);
}
.parcel i { position: absolute; display: block; inset: 0; }
.parcel .top { clip-path: polygon(5% 28%,48% 6%,95% 26%,51% 51%); background: #66F2DF65; }
.parcel .left { clip-path: polygon(5% 29%,50% 52%,50% 96%,5% 71%); background: #1DDCC263; }
.parcel .right { clip-path: polygon(51% 52%,95% 27%,95% 70%,51% 96%); background: #349B9A84; }
.parcel .tape { clip-path: polygon(20% 21%,28% 17%,72% 40%,72% 60%,63% 65%,63% 46%); background: #A3FFF0A3; }
.parcel .label { clip-path: polygon(13% 46%,29% 54%,29% 65%,13% 57%); background: #B9FFF3C5; }
.parcel:before, .parcel:after {
    content: ""; position: absolute; border: 1px solid #93E7DD92;
    width: 15px; height: 15px;
}
.parcel:before { left: -13px; top: -8px; border-right: 0; border-bottom: 0; }
.parcel:after { right: -13px; bottom: -10px; border-left: 0; border-top: 0; }
.section-header { margin: 1.05rem 0 .15rem; }
.section-header h2 {
    display: flex; flex-wrap: wrap; align-items: center; column-gap: .7rem; row-gap: .35rem;
    font-size: 1.55rem; margin: 0; padding: 0; letter-spacing: -.035em; font-weight: 730;
}
.step-label { font-size: .68rem; letter-spacing: .13em; color: #49627E; font-weight: 750; margin-bottom: .25rem; }
.section-header p, .panel-copy { color: var(--muted); margin: .25rem 0 0; font-size: .91rem; line-height: 1.48; }
.panel-copy { white-space: pre-line; }
.panel-head { font-size: 1.02rem; font-weight: 700; margin: 0 0 .12rem; }
.upload-head { display: flex; gap: .68rem; align-items: center; }
.upload-icon {
    width: 2.1rem; height: 2.1rem; border-radius: .6rem; display: inline-grid; place-items: center;
    font-weight: 700; font-size: .9rem; background: #E4F9F5; color: #126B60; flex-shrink: 0;
}
.upload-icon.billing { background: #E8EEF9; color: #2E507E; }
.st-key-upload_catalogue, .st-key-upload_billing, .st-key-loss_mix,
.st-key-cause_chart, .st-key-top_skus, .st-key-shipments, .st-key-claim,
.st-key-shipment_detail, .st-key-packaging_advice, [class*="st-key-advice_"] {
    background: white; border: 1px solid var(--border); border-radius: .9rem;
    padding: 1.1rem 1.2rem; gap: .7rem; box-shadow: 0 3px 10px #14274708;
}
[data-testid="stFileUploaderDropzone"] { border: 1px dashed #B8C9DC; background: #F5F8FC; }
[data-testid="stForm"] { background: #fff; border-color: var(--border); border-radius: .9rem; }
.source, .bucket-pill {
    display: inline-flex; align-items: center; border-radius: 999px; padding: .24rem .52rem;
    background: #EDF2F8; color: #39506D; font-size: .72rem; font-weight: 650; letter-spacing: 0;
    white-space: nowrap; line-height: 1.15; vertical-align: middle;
}
.source.gemini, .bucket-pill.recoverable { background: #DAF7F1; color: #126456; }
.bucket-pill.preventable { background: #FFF0D0; color: #754600; }
.metric-grid {
    display: grid; grid-template-columns: 1fr .8fr 1.36fr 1.12fr 1.12fr; gap: .85rem;
}
.metric-card {
    min-width: 0; padding: 1rem; border: 1px solid var(--border); background: #fff;
    border-radius: .85rem; box-shadow: 0 3px 10px #14274708; border-top: 3px solid #A3B3C9;
}
.metric-card.loss { background: #FFF1F3; border-color: #F5CDD7; border-top-color: var(--red); }
.metric-card.recoverable { border-top-color: var(--teal); }
.metric-card.preventable { border-top-color: var(--orange); }
.metric-label { font-size: .79rem; font-weight: 630; color: var(--muted); }
.metric-value {
    display: block; font-size: clamp(1.12rem, 2vw, 1.72rem); font-weight: 760; line-height: 1.3;
    letter-spacing: -.05em; overflow-wrap: anywhere; margin-top: .28rem;
}
.metric-card.loss .metric-value { color: #B91438; font-size: clamp(1.38rem, 2.6vw, 2.1rem); margin-top: .05rem; }
.detail-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: .55rem; }
.detail-cell { border-radius: .65rem; background: #F4F7FB; padding: .65rem .74rem; }
.detail-cell strong { display: block; font-size: 1.05rem; margin-top: .18rem; }
.detail-cell.loss strong { color: #B91438; }
.advice-text { font-size: .87rem; line-height: 1.48; margin: 0 0 .45rem; }
.advice-text:last-child { margin-bottom: 0; }
.letter-preview {
    max-height: 235px; overflow: auto; margin: 0; padding: .9rem 1rem;
    white-space: pre-wrap; overflow-wrap: anywhere;
    font: .875rem/1.6 var(--font); color: var(--navy);
    background: #F7F9FC; border: 1px solid var(--border); border-radius: .65rem;
}
.muted-note { font-size: .82rem; color: var(--muted); margin: 0; }
.empty-panel { padding: .9rem 1rem; border: 1px dashed #C7D4E5; border-radius: .75rem; color: var(--muted); }
@media (max-width: 1120px) {
    [data-testid="stMainBlockContainer"] { padding-inline: 1.45rem; }
    .metric-grid { grid-template-columns: repeat(3, minmax(0,1fr)); }
}
@media (max-width: 720px) {
    [data-testid="stMainBlockContainer"] { padding-inline: .85rem; padding-top: 2.9rem; }
    .st-key-hero { padding: 1.55rem 1.3rem; }
    .hero-art { opacity: .23; width: 65%; }
    .parcel { width: 170px; }
    .hero-description { max-width: 22rem; }
    .metric-grid, .detail-grid { grid-template-columns: repeat(2, minmax(0,1fr)); gap: .55rem; }
    .metric-card.loss { grid-column: span 2; grid-row: 1; }
}
</style>
"""


@st.cache_data(show_spinner=False, scope="session", max_entries=4)
def read_input(content: bytes, suffix: str) -> pd.DataFrame:
    """Reuse the validated upload within the current browser session."""
    return read_upload(content, suffix)


@st.cache_data(show_spinner=False, scope="session", max_entries=4)
def clean_input(
    frame: pd.DataFrame, mapping: dict[str, str], kind: str, *, fingerprint: str = ""
) -> tuple[list[str], pd.DataFrame]:
    """Normalize known unit and currency markers before standard schema validation."""
    schema = SCHEMAS[kind]
    combined = kind == "billing" and COMBINED_DIMENSIONS in mapping
    fields = billing_mapping_fields(combined) if kind == "billing" else tuple(schema)
    missing = [field for field in fields if mapping.get(field) not in frame]
    if missing:
        return [f"Missing required column: {field}." for field in missing], pd.DataFrame(index=frame.index)
    selected = {field: mapping[field] for field in fields}
    if len(set(selected.values())) != len(selected):
        return ["Map each required field to a different source column."], pd.DataFrame(index=frame.index)
    data = frame[list(selected.values())].rename(columns={value: field for field, value in selected.items()})
    if combined:
        errors, dimensions = expand_billing_dimensions(data.pop(COMBINED_DIMENSIONS))
        if errors:
            return errors, pd.DataFrame(index=frame.index)
        data = pd.concat([data, dimensions], axis=1)
    rules = {
        "_cm": r"(?i)\s*cm$",
        "charged_amount": r"(?i)^(?:rs\.?|inr|₹)\s*",
    }
    grouped_number = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?:\.\d+)?"
    gram_weights = {}
    for field, spec in schema.items():
        if spec.dtype == "number" and field in data:
            values = data[field].astype("string").str.strip()
            if field.endswith("_kg"):
                values, gram_weights[field] = split_weight_units(values, selected[field])
            else:
                pattern = rules["charged_amount"] if field == "charged_amount" else rules[field[-3:]]
                values = values.str.replace(pattern, "", regex=True).str.strip()
            data[field] = values.mask(values.str.fullmatch(grouped_number).fillna(False), values.str.replace(",", ""))
    problems, cleaned = validate_dataframe(data, schema)
    for field, grams in gram_weights.items():
        cleaned[field] = cleaned[field].where(~grams, cleaned[field] / 1000)
    if kind == "catalogue" and "sku" in cleaned:
        duplicate = cleaned["sku"].notna() & cleaned["sku"].duplicated(keep=False)
        if duplicate.any():
            rows = ", ".join(map(str, cleaned.index[duplicate][:8]))
            problems.append(f"Each catalogue SKU needs a single row. Review file rows {rows}.")
    return problems, cleaned


@st.cache_data(show_spinner=False, scope="session", max_entries=2)
def audit_shipments(
    catalogue: pd.DataFrame, billing: pd.DataFrame, rates: RateCard, *, fingerprint: str = ""
) -> tuple[pd.DataFrame, AuditSummary, FindingsSummary]:
    """Join in billing order and calculate the audit using the selected rates."""
    joined = billing.merge(catalogue, how="left", on="sku", validate="many_to_one", sort=False)
    joined.index = billing.index
    results = classify_shipments(joined, rates)
    return results, summarise(results), summarise_findings(results)


def source_badge(source: str) -> str:
    """Render the provenance supplied by the AI functions."""
    if source == "gemini":
        return '<span class="source gemini">AI-assisted (Gemini)</span>'
    return '<span class="source">Offline mode</span>'


def section(title: str, description: str = "", *, step: str = "", anchor: str = "", source: str = "") -> None:
    """Render a section heading with optional workflow context and source."""
    eyebrow = f'<div class="step-label">{escape(step)}</div>' if step else ""
    badge = source_badge(source) if source else ""
    description_html = f"<p>{escape(description)}</p>" if description else ""
    anchor_attr = f' id="{escape(anchor)}"' if anchor else ""
    st.html(
        f'<div class="section-header"{anchor_attr}>{eyebrow}'
        f'<h2>{escape(title)}{badge}</h2>{description_html}</div>'
    )


def panel_heading(title: str, description: str = "") -> None:
    """Label a dashboard panel with a short description when needed."""
    st.html(f'<div><div class="panel-head">{escape(title)}</div>'
            f'<p class="panel-copy">{escape(description)}</p></div>')


def apply_courier_preset(choices: dict[str, RateCard]) -> None:
    """Copy the selected preset into the editable rate inputs before rendering them."""
    rates = choices[st.session_state.courier_preset]
    st.session_state.update(
        rate_divisor=rates.volumetric_divisor, rate_slab=rates.slab_kg, rate_amount=rates.rate_per_slab,
    )


def sidebar_rates(defaults: RateCard, presets: dict[str, RateCard]) -> RateCard:
    """Expose the illustrative rate-card assumptions for this audit."""
    with st.sidebar:
        st.html('<div class="sidebar-brand"><span class="brand-icon" aria-hidden="true">◇</span>DimenSure</div>'
                '<div class="sidebar-section"><div class="panel-head">Rate card</div>'
                '<p class="panel-copy">Applied to this audit</p></div>')
        choices = {"Default audit rates": defaults, **presets}
        st.session_state.setdefault("rate_divisor", defaults.volumetric_divisor)
        st.session_state.setdefault("rate_slab", defaults.slab_kg)
        st.session_state.setdefault("rate_amount", defaults.rate_per_slab)
        st.selectbox("Courier preset", choices, key="courier_preset", on_change=apply_courier_preset, args=(choices,))
        divisor = st.number_input("Volumetric divisor", min_value=0.0, step=100.0, format="%g", key="rate_divisor")
        slab = st.number_input("Slab size (kg)", min_value=0.0, step=0.05, format="%g", key="rate_slab")
        rate = st.number_input("Rate per slab (Rs.)", min_value=0.0, step=1.0, format="%g", key="rate_amount")
        st.html("<div class='sidebar-note'>Illustrative assumptions, not any carrier's actual terms.</div>")
    return RateCard(divisor, slab, rate, defaults.currency)


def activate_sample(billing_filename: str) -> None:
    """Switch to the complete synthetic pair and reset any previous uploads."""
    st.session_state.sample_billing_filename = billing_filename
    st.session_state.upload_version = st.session_state.get("upload_version", 0) + 1


def activate_uploads() -> None:
    """Keep user uploads separate from the sample files."""
    st.session_state.sample_billing_filename = None


def receive_files() -> dict[str, tuple[str, bytes]]:
    """Render the hero and return the selected file payloads."""
    with st.container(key="hero"):
        st.html("""
        <div class="hero-art" aria-hidden="true"><div class="parcel">
            <i class="top"></i><i class="left"></i><i class="right"></i>
            <i class="tape"></i><i class="label"></i>
        </div></div>
        <div class="hero-copy">
            <h1>DimenSure</h1>
            <p class="hero-tagline">You're paying couriers for air.</p>
            <p class="hero-description">Audit courier bills against product dimensions
            and see which charges you can reclaim or prevent.</p>
        </div>
        """)
        with st.container(horizontal=True):
            st.button("Load sample data", type="primary", on_click=activate_sample,
                      args=("billing_alt_format.csv",), key="load_sample")
            st.button("Load second sample", on_click=activate_sample,
                      args=("billing_alt_format_2.csv",), key="load_second_sample")
    section("Upload your files", "Upload both files, or use the included sample audit.",
            step="STEP 01", anchor="upload")
    st.caption(f"UTF-8 comma-separated CSV or XLSX · Up to {MAX_UPLOAD_MB} MB and {MAX_ROWS:,} rows per file")
    sample_billing = st.session_state.get("sample_billing_filename")
    uploads = {}
    panels = (
        ("catalogue", "Product catalogue", "SKUs, product dimensions and actual weights.", "C", "catalogue.csv"),
        ("billing", "Courier billing", "AWBs, carrier measurements and billed charges.", "B", sample_billing),
    )
    for column, (kind, title, description, letter, filename) in zip(st.columns(2), panels, strict=True):
        with column, st.container(key=f"upload_{kind}"):
            st.html(
                f'<div class="upload-head"><span class="upload-icon {kind}" aria-hidden="true">{letter}</span>'
                f'<div><div class="panel-head">{title}</div><p class="panel-copy">{description}</p></div></div>'
            )
            upload = st.file_uploader(
                title, type=["csv", "xlsx"], label_visibility="collapsed",
                key=f"file_{kind}_{st.session_state.get('upload_version', 0)}", on_change=activate_uploads,
            )
            if sample_billing and filename is not None:
                st.caption(f"Sample loaded · {filename}")
                path = ROOT / "data" / filename
                uploads[kind] = (path.suffix, path.read_bytes())
            elif upload is not None:
                uploads[kind] = (Path(upload.name).suffix.lower(), upload.getvalue())
    return uploads


def mapping_proposals(
    frames: dict[str, pd.DataFrame], tokens: dict[str, str], combined: bool,
) -> dict[str, dict]:
    """Suggest mappings once per source file in the current session."""
    saved = st.session_state.get("proposals", {})
    refreshed = {}
    if any(saved.get(kind, (None,))[0] != tokens[kind] for kind in frames):
        with st.spinner("Matching the uploaded columns…"):
            for kind, frame in frames.items():
                if saved.get(kind, (None,))[0] == tokens[kind]:
                    refreshed[kind] = saved[kind]
                    continue
                try:
                    proposal = map_columns(frame.head(3), kind, combined_dimensions=combined)
                except ColumnMappingError:
                    fields = billing_mapping_fields(combined) if kind == "billing" else tuple(SCHEMAS[kind])
                    exact = {field: field for field in fields if field in frame.columns}
                    proposal = {
                        "mapping": exact, "confidence": dict.fromkeys(exact, 1.0),
                        "source": "offline", "needs_review": True,
                    }
                refreshed[kind] = (tokens[kind], proposal)
        st.session_state.proposals = refreshed
        saved = refreshed
    return {kind: saved[kind][1] for kind in frames}


def mapping_editor(
    kind: str, frame: pd.DataFrame, proposal: dict, batch: str, combined: bool,
) -> pd.DataFrame:
    """Show proposed mappings with read-only confidence badges and editable source columns."""
    st.html(f'<div class="panel-head">{kind.title()} {source_badge(proposal["source"])}</div>')
    if proposal.get("needs_review"):
        st.caption("Some headers could not be matched. Choose the source columns below.")
    fields = billing_mapping_fields(combined) if kind == "billing" else tuple(SCHEMAS[kind])
    table = pd.DataFrame({
        "Field": list(fields),
        "Source column": pd.Series([proposal["mapping"].get(field) for field in fields], dtype="string"),
        "Suggested confidence": [
            [f"{proposal['confidence'][field]:.0%}"] if field in proposal["confidence"] else ["Review"]
            for field in fields
        ],
    })
    confidence_labels = sorted({row[0] for row in table["Suggested confidence"]})
    confidence_colors = [
        "#F59E0B" if label == "Review" else "#14B8A6" if int(label[:-1]) >= 85 else "#F59E0B"
        for label in confidence_labels
    ]
    return st.data_editor(
        table, key=f"mapping_{kind}_{batch}", hide_index=True, row_height=31,
        alt=f"Column mapping for {kind}",
        disabled=["Field", "Suggested confidence"],
        column_config={
            "Field": st.column_config.TextColumn("Standard field", width="medium"),
            "Source column": st.column_config.SelectboxColumn("Source column", options=frame.columns.tolist(),
                                                              width="medium"),
            "Suggested confidence": st.column_config.MultiselectColumn(
                "Confidence", options=confidence_labels, color=confidence_colors, width="small",
                help="Confidence for the original suggestion.",
            ),
        },
    )


def confirm_mapping(frames: dict[str, pd.DataFrame], tokens: dict[str, str], batch: str) -> dict[str, dict] | None:
    """Validate edited mappings and retain only a confirmed mapping for this file pair."""
    layouts = ("Separate length, width and height columns", "Combined L × W × H column")
    layout = st.selectbox("Billing box dimensions", layouts,
                          index=int(suggest_combined_dimensions(frames["billing"].columns.tolist())),
                          key=f"billing_layout_{batch}")
    combined = layout == layouts[1]
    if combined:
        st.caption("Map the combined column in length × width × height order, in centimetres.")
    st.caption("Weight units come from each value or the column header. Unlabelled weights are in kg.")
    batch = f"{batch}_{int(combined)}"
    proposals = mapping_proposals(frames, {**tokens, "billing": f"{tokens['billing']}:{combined}"}, combined)
    if any(item["source"] == "offline" for item in proposals.values()):
        st.caption("Offline matching is available. Review the suggested columns before continuing.")
    if any(item["source"] == "gemini" for item in proposals.values()):
        st.caption("Gemini mapping used the column names and up to three sample rows per file.")
    with st.form(f"mapping_form_{batch}", border=True):
        tables = {}
        for column, kind in zip(st.columns(2), frames, strict=True):
            with column:
                tables[kind] = mapping_editor(kind, frames[kind], proposals[kind], batch, combined)
        submitted = st.form_submit_button("Confirm mapping and audit", type="primary")
    if submitted:
        errors = []
        mappings = {}
        for kind, table in tables.items():
            picks = table["Source column"]
            if picks.isna().any() or not picks.isin(frames[kind].columns).all():
                errors.append(f"{kind.title()} needs a source column for each standard field.")
            elif picks.duplicated().any():
                errors.append(f"Use each {kind} source column only once.")
            else:
                mappings[kind] = dict(zip(table["Field"], picks, strict=True))
        st.session_state.mapping_errors = (batch, errors)
        st.session_state.confirmed_mapping = (batch, mappings if not errors else None)
    errors_batch, errors = st.session_state.get("mapping_errors", (None, []))
    if errors_batch == batch and errors:
        for message in errors:
            st.warning(message)
    confirmed_batch, confirmed = st.session_state.get("confirmed_mapping", (None, None))
    return confirmed if confirmed_batch == batch else None


def metrics(summary: AuditSummary) -> None:
    """Render consistent KPI cards with the total loss emphasized."""
    values = (
        ("Shipments audited", f"{summary['shipments_audited']:,}", ""),
        ("Flagged", f"{summary['flagged_count']:,}", ""),
        ("Total loss", format_rupees(summary["total_loss_rs"]), "loss"),
        ("Recoverable", format_rupees(summary["recoverable_total_rs"]), "recoverable"),
        ("Preventable", format_rupees(summary["preventable_total_rs"]), "preventable"),
    )
    cards = "".join(
        f'<div class="metric-card {css}"><div class="metric-label">{label}</div>'
        f'<strong class="metric-value">{value}</strong></div>' for label, value, css in values
    )
    st.html(f'<div class="metric-grid">{cards}</div>')


def plot_style(fig: go.Figure) -> None:
    """Apply the dashboard typography and chart canvas treatment."""
    fig.update_layout(
        height=255, margin=dict(l=0, r=12, t=10, b=30), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font=dict(family=FONT, color=NAVY, size=12), dragmode=False,
    )
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, width="stretch")


def audit_charts(summary: AuditSummary, grouped: dict) -> None:
    """Show the loss split, ranked causes, and the SKUs with highest total loss."""
    if not grouped or not summary["total_loss_rs"]:
        st.info("The audit found no positive losses to chart.")
    else:
        split, causes = st.columns(2)
        with split, st.container(key="loss_mix"):
            panel_heading("Loss split", "What you can reclaim versus prevent")
            values = [summary["recoverable_total_rs"], summary["preventable_total_rs"]]
            ring = go.Figure(go.Pie(
                labels=["Recoverable", "Preventable"], values=values, hole=.70, sort=False,
                marker=dict(colors=[TEAL, ORANGE], line=dict(color="white", width=2)),
                textinfo="none", customdata=[format_rupees(value) for value in values],
                hovertemplate="%{label}<br>%{customdata}<extra></extra>",
            ))
            ring.update_layout(legend=dict(orientation="h", x=.5, xanchor="center", y=-.08))
            ring.add_annotation(
                x=.5, y=.5, showarrow=False, align="center",
                text=f"<b>{format_rupees(summary['total_loss_rs'])}</b><br>Total loss", font=dict(size=13),
            )
            plot_style(ring)
        with causes, st.container(key="cause_chart"):
            panel_heading("Loss by cause", "Ranked by total amount")
            ranked = sorted(grouped, key=lambda key: grouped[key]["loss_rs"])
            amounts = [grouped[key]["loss_rs"] for key in ranked]
            formatted = [format_rupees(value) for value in amounts]
            bars = go.Figure(go.Bar(
                x=amounts, y=[CAUSES[key] for key in ranked], orientation="h",
                marker=dict(color=[CAUSE_COLORS[key] for key in ranked], cornerradius=4),
                text=formatted, textposition="auto", cliponaxis=False,
                insidetextfont=dict(color=NAVY), outsidetextfont=dict(color=NAVY),
                customdata=formatted,
                hovertemplate="%{y}<br>%{customdata}<extra></extra>",
            ))
            bars.update_xaxes(tickprefix="Rs. ", tickformat=",.0f", gridcolor="#EAF0F7",
                              zeroline=False, range=[0, max(amounts) * 1.2])
            bars.update_yaxes(automargin=True, fixedrange=True)
            plot_style(bars)
    with st.container(key="top_skus"):
        panel_heading("Top-offending SKUs", "Ranked by total flagged loss")
        if summary["top_offending_skus"]:
            top = pd.DataFrame(summary["top_offending_skus"]).rename(
                columns={"sku": "SKU", "flagged_count": "Flagged shipments", "loss_rs": "Loss"}
            )
            st.dataframe(top.style.format({"Loss": format_rupees}), hide_index=True, row_height=34)
        else:
            st.caption("No SKUs have flagged losses in this audit.")


def display_weight(value: float | None) -> str:
    """Format a dataframe weight, including missing expectations."""
    return format_weight(None if pd.isna(value) else value)


def _box_figure(
    billed: tuple[float, ...], target: tuple[float, ...], target_label: str
) -> go.Figure:
    """Draw two isometric box outlines with a common centimetre scale."""
    figure = go.Figure()
    extent = max(*billed, *target)
    projected_span = max(.86 * l + .66 * w for l, w, _ in (billed, target))
    for dimensions, center, label, tones in (
        (billed, projected_span * .58, "Billed box", ("#536F8D", "#6F8CAB", "#B4C6DB")),
        (target, projected_span * 1.91, target_label, ("#149E91", "#21B9A8", "#88E1D5")),
    ):
        length, width, height = dimensions
        left, right = width * .66, length * .86
        origin = center + (left - right) / 2
        front = (origin, 0.0)
        side = (origin + right, length * .35)
        back = (origin + right - left, length * .35 + width * .31)
        other = (origin - left, width * .31)
        front_top, side_top, back_top, other_top = [
            (x, y + height) for x, y in (front, side, back, other)
        ]
        faces = [
            (other, front, front_top, other_top),
            (front, side, side_top, front_top),
            (front_top, side_top, back_top, other_top),
        ]
        for face, tone in zip(faces, tones, strict=True):
            points = (*face, face[0])
            x, y = zip(*points, strict=True)
            figure.add_trace(go.Scatter(
                x=x, y=y, mode="lines", fill="toself", fillcolor=tone,
                line=dict(color="#FFFFFF", width=1), hoverinfo="skip", showlegend=False,
            ))
        figure.add_annotation(
            x=center, y=-.16 * extent, text=f"<b>{label}</b><br>{format_dimensions(dimensions)}",
            showarrow=False, yanchor="top", font=dict(size=12), align="center",
        )
    top = max(.35 * l + .31 * w + h for l, w, h in (billed, target))
    figure.update_xaxes(visible=False, fixedrange=True, range=[0, projected_span * 2.49], scaleanchor="y")
    figure.update_yaxes(visible=False, fixedrange=True, range=[-.56 * extent, top + .08 * extent])
    return figure


def shipment_boxes(row: pd.Series, catalogue_finding: dict[str, float | None] | None) -> None:
    """Compare measured package dimensions with the appropriate reference for the row."""
    declared = tuple(row[axis] for axis in DECLARED_DIMENSIONS)
    billed = tuple(row[axis] for axis in CARRIER_DIMENSIONS)
    if row["category"] == "OVERSIZED_BOX":
        target, label = declared, "Right-sized box"
        caption = "The right-sized box uses the dimensions declared in the product catalogue."
    elif row["category"] == "CATALOGUE_WRONG" and catalogue_finding is not None:
        target = tuple(catalogue_finding[axis] for axis in DECLARED_DIMENSIONS)
        label = "Catalogue update target"
        caption = "The update target uses this SKU’s median carrier measurements."
    else:
        target, label = declared, "Catalogue reference"
        caption = "The catalogue dimensions provide a reference for this shipment."
    if not all(pd.notna(value) and isfinite(value) and value > 0 for value in (*billed, *target)):
        st.caption("Complete positive dimensions are needed to compare box sizes.")
        return
    plot_style(_box_figure(billed, target, label))
    st.caption(caption)


def shipment_detail(
    row: pd.Series, catalogue_finding: dict[str, float | None] | None, volumetric_divisor: float
) -> None:
    """Explain how the selected billing row was classified."""
    evidence = row["evidence"]
    bucket = BUCKETS[row["bucket"]]
    with st.container(key="shipment_detail"):
        st.html(
            f'<div class="panel-head">AWB {escape(str(row["awb"]))} '
            f'<span class="bucket-pill {bucket.lower()}">{bucket}</span></div>'
            f'<p class="muted-note">Row {row.name} · SKU {escape(str(row["sku"]))} · {CAUSES[row["category"]]}</p>'
        )
        values = {
            "Billed weight": display_weight(row["charged_weight_kg"]),
            "Expected from catalogue": display_weight(row["expected_declared_kg"]),
            "Expected from carrier": display_weight(row["expected_carrier_kg"]),
            "Loss on this row": format_rupees(row["loss_rs"]) if pd.notna(row["loss_rs"]) else "Unavailable",
        }
        cells = "".join(
            f'<div class="detail-cell {"loss" if label.startswith("Loss") else ""}">'
            f'<span class="metric-label">{label}</span><strong>{value}</strong></div>'
            for label, value in values.items()
        )
        st.html(f'<div class="detail-grid">{cells}</div>')
        if evidence["duplicate_awb"]:
            st.write("This AWB appears earlier in the bill, so the repeated charge is recoverable in full.")
        elif evidence["catalogue_missing"]:
            st.write("This SKU was absent from the catalogue, so expected rates could not be calculated.")
        elif row["category"] == "CARRIER_ERROR":
            expected = format_rupees(row["expected_carrier_cost"])
            charged = format_rupees(row["charged_amount"])
            st.write(f"The carrier charged {charged}. Its recorded dimensions support an expected charge of {expected}.")
        elif row["bucket"] == "PREVENTABLE":
            reason = ("Measurements are consistent across the SKU’s shipments."
                      if row["category"] == "CATALOGUE_WRONG" else
                      "Recorded package dimensions vary across the SKU’s shipments.")
            st.write(f"The bill matches the carrier measurements, which cost more than the catalogue dimensions. {reason}")
        else:
            st.write("The audit detected no billing overcharge on this row.")
        if evidence["implied_divisor"] is not None:
            lower = evidence["implied_divisor"]
            upper = evidence["implied_divisor_upper_exclusive"]
            st.caption(describe_divisor(lower, upper, volumetric_divisor))
        shipment_boxes(row, catalogue_finding)
        with st.expander("View calculation evidence"):
            st.json(evidence, expanded=True)


def shipment_findings(
    results: pd.DataFrame, audit_id: str, grouped: dict[str, CauseFinding], volumetric_divisor: float
) -> None:
    """Render filters and use the selected billing row as the detail key."""
    section("Shipment findings", "Select a row to compare billed weight, expected weight and audit evidence.")
    with st.container(key="shipments"):
        search, bucket_panel, cause_panel = st.columns([1.3, 1, 1])
        query = search.text_input("Search by AWB, order or SKU", placeholder="Search shipments", key="shipment_search")
        bucket = bucket_panel.selectbox("Bucket", ["Flagged only", "All shipments", "Recoverable", "Preventable"])
        cause = cause_panel.selectbox("Cause", ["All causes", *CAUSES], format_func=lambda key: CAUSES.get(key, key))
        rows = results
        if bucket == "Flagged only":
            rows = rows.loc[rows["bucket"].ne("NONE")]
        elif bucket != "All shipments":
            rows = rows.loc[rows["bucket"].eq(bucket.upper())]
        if cause != "All causes":
            rows = rows.loc[rows["category"].eq(cause)]
        if query.strip():
            match = rows[["awb", "sku", "order_id"]].apply(
                lambda col: col.astype("string").str.contains(query.strip(), case=False, regex=False, na=False)
            )
            rows = rows.loc[match.any(axis=1)]
        if rows.empty:
            st.info("No shipments match these filters. Try another search or choose All shipments.")
            return
        key = sha256(repr((audit_id, query, bucket, cause)).encode()).hexdigest()[:16]
        pages = (len(rows) + PAGE_SIZE - 1) // PAGE_SIZE
        page = st.selectbox("Page", range(1, pages + 1), key=f"shipment_page_{key}") if pages > 1 else 1
        start = (page - 1) * PAGE_SIZE
        visible = rows.iloc[start : start + PAGE_SIZE]
        table = visible[["awb", "sku", "date", "category", "bucket", "loss_rs"]].rename(columns={
            "awb": "AWB", "sku": "SKU", "date": "Date", "category": "Cause", "bucket": "Bucket", "loss_rs": "Loss",
        })
        table["Cause"] = table["Cause"].map(CAUSES)
        table["Bucket"] = [[BUCKETS[code]] for code in table["Bucket"]]
        selection = st.dataframe(
            table.style.format({"Loss": format_rupees}), hide_index=True, height=320, row_height=34,
            key=f"shipment_table_{key}_{page}", on_select="rerun", selection_mode="single-row",
            column_config={
                "Date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                "Bucket": st.column_config.MultiselectColumn(
                    "Bucket", options=list(BUCKETS.values()), color=[TEAL, ORANGE, "#CBD5E1"],
                ),
            },
        )
        selected = selection.selection.rows
        if pages > 1:
            st.caption(f"Showing matches {start + 1:,}–{start + len(visible):,} of {len(rows):,}")
        else:
            st.caption(f"Showing {len(rows):,} of {len(results):,} shipments")
    if selected:
        row = visible.iloc[selected[0]]
        catalogue_finding = next(
            (sku["carrier_dimensions_cm"] for sku in grouped.get("CATALOGUE_WRONG", {}).get("skus", [])
             if sku["sku"] == row["sku"]),
            None,
        )
        shipment_detail(row, catalogue_finding, volumetric_divisor)


def packaging_advice(grouped: dict[str, CauseFinding], period: pd.Series) -> None:
    """Present one action and the observed loss exposure for each preventable SKU."""
    section("Packaging and catalogue advice")
    with st.container(key="packaging_advice"):
        rows = []
        for cause in ("OVERSIZED_BOX", "CATALOGUE_WRONG"):
            for sku in grouped.get(cause, {}).get("skus", []):
                if cause == "OVERSIZED_BOX":
                    dimensions = format_dimensions(sku["declared_dimensions_cm"].values())
                    action = f"Use a {dimensions} right-sized box."
                else:
                    dimensions = format_dimensions(sku["carrier_dimensions_cm"].values())
                    action = f"Update catalogue dimensions to {dimensions}."
                rows.append({
                    "SKU": sku["sku"],
                    "Issue": CAUSES[cause],
                    "Recommended action": action,
                    "Saving per parcel": sku["average_loss_rs"],
                    "Estimated saving per month": sku["loss_rs"],
                })
        if not rows:
            st.info("No preventable packaging or catalogue issues were found.")
            return
        table = pd.DataFrame(rows).sort_values(["Estimated saving per month", "SKU"], ascending=[False, True])
        st.dataframe(
            table.style.format({"Saving per parcel": format_rupees, "Estimated saving per month": format_rupees}),
            hide_index=True, row_height=36,
            column_config={"Recommended action": st.column_config.TextColumn(width="large")},
        )
        dates = period.dropna()
        period_label = f" ({dates.min():%d %b %Y} to {dates.max():%d %b %Y})" if not dates.empty else ""
        st.caption(f"Monthly estimates use the observed loss in the uploaded billing period{period_label}. "
                   "For catalogue issues, the figures show cost exposure. Realising savings requires "
                   "a packaging or billing change.")


def show_explanations(aggregate: FindingsSummary, audit_id: str) -> list[dict]:
    """Render cause explanations and changes sellers can make to prevent losses."""
    if not aggregate["by_cause"]:
        section("Explanations & fixes")
        st.info("There are no flagged causes to explain for this audit.")
        return []
    saved_id, result = st.session_state.get("audit_explanations", (None, None))
    if saved_id != audit_id:
        with st.spinner("Preparing explanations and fixes…"):
            result = explain_findings(aggregate)
        st.session_state.audit_explanations = (audit_id, result)
    section("Explanations & fixes", "Review the likely cause and the next action for each finding.",
            source=result["source"])
    if result["source"] == "offline":
        st.caption("Showing offline explanations filled with this audit’s evidence.")
    for start in range(0, len(result["findings"]), 2):
        items = result["findings"][start:start + 2]
        for column, item in zip(st.columns(2), items):
            cause = item["cause"]
            with column, st.container(key=f"advice_{cause}"):
                lines = item["explanation"].splitlines()
                panel_heading(CAUSES[cause], "\n".join(lines[:8]))
                if len(lines) > 8:
                    st.caption("See the packaging and catalogue advice table for the remaining SKUs.")
                st.html(
                    f'<p class="advice-text"><strong>Likely reason</strong> {escape(item["likely_reason"])}</p>'
                    f'<p class="advice-text"><strong>Recommended fix</strong> {escape(item["recommended_fix"])}</p>'
                )
    return result["findings"]


def dispute_section(results: pd.DataFrame, findings: list[dict], audit_id: str, rates: RateCard) -> None:
    """Draft a dispute, preview its text, and offer the audit downloads."""
    section("Dispute & exports", "Prepare a carrier claim and download the audit findings.")
    eligible = results["bucket"].eq("RECOVERABLE") & results["loss_rs"].gt(0)
    with st.container(key="claim"):
        if not eligible.any():
            st.info("There are no recoverable charges to dispute in this audit.")
        else:
            refund = results.loc[eligible, "loss_rs"].sum()
            panel_heading("Carrier dispute", f"Estimated refund under illustrative assumptions · {format_rupees(refund)}")
            if st.button("Generate dispute letter", type="primary", key="generate_dispute"):
                with st.spinner("Drafting the dispute letter…"):
                    st.session_state.audit_letter = (audit_id, dispute_letter(summarise_recoverable_rows(results)))
            draft_id, letter = st.session_state.get("audit_letter", (None, None))
            if draft_id == audit_id:
                st.html(f'<div class="panel-head">Dispute letter preview {source_badge(letter["source"])}</div>')
                if letter["source"] == "offline":
                    st.caption("Drafted with the standard dispute template and this audit’s verified amounts.")
                draft = letter["letter"]
                preview = draft if len(draft) <= 20_000 else draft[:20_000].rsplit("\n", 1)[0]
                st.html(f'<pre class="letter-preview" tabindex="0" aria-label="Letter preview">{escape(preview)}</pre>')
                if preview != draft:
                    st.caption("The preview shows the start of the draft. The PDF includes all disputed shipments.")
                with st.expander("Seller details for the PDF"):
                    left, right = st.columns(2)
                    name = left.text_input("Seller or business name", key="seller_name", max_chars=100)
                    address = left.text_area("Postal address", key="seller_address", max_chars=240)
                    email = right.text_input("Email", key="seller_email", max_chars=100)
                    phone = right.text_input("Phone", key="seller_phone", max_chars=100)
                explanation = "\n\n".join(
                    item["explanation"] for item in findings if item["cause"] in {"CARRIER_ERROR", "DUPLICATE"}
                )
                seller = SellerDetails(name, address, email, phone)
                pdf_key = (audit_id, seller, explanation, letter["letter"])
                cached_key, pdf = st.session_state.get("claim_pdf", (None, None))
                pdf_builder = partial(
                    generate_dispute_pdf, results, seller_details=seller, explanation=explanation,
                    draft=draft, rate_card=rates,
                )
                if eligible.sum() > 1000:
                    st.caption("This PDF is generated when you download it.")
                    pdf = pdf_builder
                else:
                    try:
                        if cached_key != pdf_key:
                            pdf = pdf_builder()
                            st.session_state.claim_pdf = (pdf_key, pdf)
                    except ValueError as error:
                        logger.warning("Seller details could not be rendered in the claim PDF (%s)", type(error).__name__)
                        st.warning("The PDF could not use one of the seller details. Fill it in after downloading.")
                        pdf = generate_dispute_pdf(results, explanation=explanation, draft=draft, rate_card=rates)
                st.download_button("Download dispute PDF", pdf, "dimensure-dispute.pdf", "application/pdf",
                                   on_click="ignore", key="download_pdf")
        if results["bucket"].ne("NONE").any():
            with st.container(horizontal=True, gap="small"):
                st.download_button("Export findings CSV", partial(export_findings_csv, results, rate_card=rates),
                                   "dimensure-findings.csv", "text/csv",
                                   on_click="ignore", key="download_csv")
                st.download_button("Export findings Excel", partial(export_findings_excel, results, rate_card=rates),
                                   "dimensure-findings.xlsx",
                                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                   on_click="ignore", key="download_xlsx")
        else:
            st.caption("CSV and Excel exports appear when the audit has flagged findings.")


def main() -> None:
    """Run the upload, mapping, audit and dispute workflow."""
    st.set_page_config(page_title="DimenSure", page_icon="◇", layout="wide", initial_sidebar_state="auto")
    st.html(STYLES)
    try:
        rates = sidebar_rates(load_rate_card(ROOT / "config" / "rate_card.yaml"),
                              load_courier_presets(ROOT / "config" / "couriers.yaml"))
    except (OSError, ValueError) as error:
        logger.error("Illustrative rate configuration could not be loaded (%s)", type(error).__name__)
        st.error("Check config/rate_card.yaml and config/couriers.yaml, then restart the app.")
        return
    try:
        uploads = receive_files()
    except OSError:
        logger.error("Bundled sample files could not be read")
        st.error("The sample files could not be read. Try uploading your own catalogue and billing files.")
        return
    section("Confirm column mapping", "Review the suggestions and use the dropdowns to override any match.",
            step="STEP 02")
    if len(uploads) != len(SCHEMAS):
        st.html('<div class="empty-panel">Add both files to see suggested column matches.</div>')
        return
    frames = {}
    tokens = {}
    for kind, (suffix, content) in uploads.items():
        try:
            frame = read_input(content, suffix)
        except UploadError as error:
            logger.warning("Rejected %s upload (%d bytes): %s", kind, len(content), error)
            st.error(f"Could not read the {kind} file. {error}")
            return
        required = len(billing_mapping_fields(combined=True)) if kind == "billing" else len(SCHEMAS[kind])
        if len(frame.columns) < required:
            st.error(f"The {kind} file has {len(frame.columns)} columns. The audit needs at least {required}. "
                     f"Check for missing fields and use commas to separate CSV columns.")
            return
        frames[kind] = frame
        tokens[kind] = f"{suffix}:{sha256(content).hexdigest()}"
    batch = sha256(repr(tokens).encode()).hexdigest()[:16]
    assignments = confirm_mapping(frames, tokens, batch)
    if assignments is None:
        return

    cleaned = {}
    has_problems = False
    for kind, frame in frames.items():
        problems, cleaned[kind] = clean_input(frame, assignments[kind], kind, fingerprint=tokens[kind])
        if problems:
            has_problems = True
            logger.warning("%s input has %d validation problems", kind, len(problems))
            st.error(f"Please fix these {kind} values or check the column mapping, then confirm again.")
            for problem in problems[:8]:
                message = problem.replace(" at index ", " on file rows ")
                st.text(message if len(message) <= 180 else message[:177] + "…")
    if has_problems:
        return
    if not all(isfinite(value) and value > 0 for value in (rates.volumetric_divisor, rates.slab_kg, rates.rate_per_slab)):
        st.warning("Enter a positive divisor, slab size and rate in the sidebar to run the audit.")
        return
    audit_id = sha256(repr((batch, assignments, rates)).encode()).hexdigest()[:16]
    try:
        with st.spinner("Auditing shipments against the rate card…"):
            results, summary, aggregate = audit_shipments(
                cleaned["catalogue"], cleaned["billing"], rates, fingerprint=audit_id,
            )
    except (ValueError, OverflowError, FloatingPointError) as error:
        logger.warning("Could not calculate audit for %d billing rows (%s)", len(cleaned["billing"]), type(error).__name__)
        st.error("The audit could not calculate these charges. Check for extreme weight, dimension or rate values.")
        return
    section("Audit results", "All amounts use the illustrative rate assumptions shown in the sidebar.",
            step="STEP 03", anchor="results")
    metrics(summary)
    missing = sum(item["catalogue_missing"] for item in results["evidence"])
    if missing:
        st.warning(f"{missing:,} shipment rows have SKUs missing from the catalogue. Expected rates are unavailable for those rows.")
    audit_charts(summary, aggregate["by_cause"])
    shipment_findings(results, audit_id, aggregate["by_cause"], rates.volumetric_divisor)
    packaging_advice(aggregate["by_cause"], results["date"])
    findings = show_explanations(aggregate, audit_id)
    dispute_section(results, findings, audit_id, rates)


if __name__ == "__main__":
    main()
