"""Bounded CSV and XLSX ingestion for courier audits."""

import csv
from collections.abc import Iterable, Iterator
from io import BytesIO, StringIO
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException
import pandas as pd


MAX_UPLOAD_MB = 32
MAX_ROWS = 50_000
MAX_COLUMNS = 128
MAX_CELL_CHARS = 4096
MAX_XLSX_EXPANDED_BYTES = 128 * 1024**2


class UploadError(ValueError):
    """An input problem safe to show to the person who uploaded the file."""


def _csv_records(content: bytes) -> Iterator[tuple[int, list[str]]]:
    """Yield strict comma-delimited records with their starting line numbers."""
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise UploadError("Save the CSV as UTF-8 and upload it again.") from error
    if "\x00" in decoded:
        raise UploadError("This file contains binary data. Upload a UTF-8 CSV or XLSX workbook.")
    reader = csv.reader(StringIO(decoded, newline=""), strict=True)
    try:
        while True:
            line = reader.line_num + 1
            row = next(reader, None)
            if row is None:
                return
            yield line, row
    except csv.Error as error:
        raise UploadError(f"CSV row {max(reader.line_num, line)} is malformed. Check quoting and commas.") from error


def _xlsx_records(content: bytes) -> Iterator[tuple[int, list[str]]]:
    """Read the first worksheet without expanding an oversized workbook in memory."""
    try:
        with ZipFile(BytesIO(content)) as archive:
            entries = archive.infolist()
            if len(entries) > 1024 or sum(entry.file_size for entry in entries) > MAX_XLSX_EXPANDED_BYTES:
                raise UploadError("The XLSX is too large when opened. Split it into smaller workbooks.")
        workbook = load_workbook(BytesIO(content), read_only=True, data_only=True, keep_links=False)
        try:
            if not workbook.worksheets:
                raise UploadError("The workbook has no worksheets.")
            sheet = workbook.worksheets[0]
            sheet.reset_dimensions()
            for line, values in enumerate(sheet.iter_rows(values_only=True), start=1):
                if line > MAX_ROWS + 1:
                    raise UploadError(f"The first worksheet exceeds {MAX_ROWS:,} data rows. Split it into smaller files.")
                row = [str(value) if value is not None else "" for value in values]
                while row and not row[-1].strip():
                    row.pop()
                yield line, row
        finally:
            workbook.close()
    except UploadError:
        raise
    except (BadZipFile, InvalidFileException, KeyError, OSError, ParseError, RuntimeError, ValueError) as error:
        raise UploadError("Could not open this XLSX workbook. Save a fresh XLSX copy and try again.") from error


def _read_records(
    records: Iterable[tuple[int, list[str]]], *, spreadsheet: bool, allow_empty_rows: bool = False,
) -> pd.DataFrame:
    """Validate the header and row shapes before constructing a DataFrame."""
    records = iter(records)
    first = next(((line, row) for line, row in records if any(cell.strip() for cell in row)), None)
    if first is None:
        raise UploadError("The file is empty. Include a header and at least one data row.")
    _, raw_headers = first
    headers = [name.strip() for name in raw_headers]
    if not spreadsheet and len(headers) == 1 and any(sep in headers[0] for sep in (";", "\t", "|")):
        raise UploadError("Use a comma-separated CSV. This header appears to use a different delimiter.")
    if len(headers) > MAX_COLUMNS:
        raise UploadError(f"The file exceeds {MAX_COLUMNS} columns. Remove columns you do not need for the audit.")
    if any(not name or not name.isprintable() or len(name) > MAX_CELL_CHARS for name in headers):
        raise UploadError("Use non-blank, single-line column names.")
    if len({name.casefold() for name in headers}) != len(headers):
        raise UploadError("Column names must be unique. Rename duplicate headers and try again.")

    rows, line_numbers = [], []
    for line, row in records:
        if not any(cell.strip() for cell in row):
            continue
        if spreadsheet and len(row) < len(headers):
            row.extend([""] * (len(headers) - len(row)))
        if len(row) != len(headers):
            raise UploadError(f"Row {line} has {len(row)} fields but the header has {len(headers)}. "
                              "Check for extra or missing columns.")
        if any(len(cell) > MAX_CELL_CHARS for cell in row):
            raise UploadError(f"Row {line} contains a value longer than {MAX_CELL_CHARS:,} characters.")
        if len(rows) >= MAX_ROWS:
            raise UploadError(f"The file exceeds {MAX_ROWS:,} data rows. Split it into smaller files.")
        rows.append(row)
        line_numbers.append(line)
    if not rows and not allow_empty_rows:
        raise UploadError("The file has a header but no data rows.")
    return pd.DataFrame(rows, columns=headers, index=line_numbers, dtype="string")


def read_upload(content: bytes, suffix: str, *, allow_empty_rows: bool = False) -> pd.DataFrame:
    """Load a supported upload, preserving text identifiers and source row numbers."""
    if len(content) > MAX_UPLOAD_MB * 1024**2:
        raise UploadError(f"The file exceeds {MAX_UPLOAD_MB} MB. Split it into smaller files.")
    if not content:
        raise UploadError("The file is empty. Include a header and at least one data row.")
    if suffix.lower() == ".csv":
        return _read_records(_csv_records(content), spreadsheet=False, allow_empty_rows=allow_empty_rows)
    if suffix.lower() == ".xlsx":
        records = _xlsx_records(content)
        try:
            return _read_records(records, spreadsheet=True, allow_empty_rows=allow_empty_rows)
        finally:
            records.close()
    raise UploadError("Upload a comma-separated CSV or an XLSX workbook.")
