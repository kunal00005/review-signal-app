"""Bounded, in-memory review imports shared by preview and inference."""

import csv
import json
import re
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

from fastapi import HTTPException

from app.files import MAX_ROWS, MAX_TEXT
from ml.data import normalize

FORMATS = {"csv", "tsv", "json", "jsonl", "ndjson", "txt", "xlsx", "docx"}
NAMES = (
    "sentence",
    "review",
    "reviewtext",
    "verifiedreviews",
    "text",
    "feedback",
    "comment",
    "comments",
    "content",
    "message",
    "body",
    "description",
)


def invalid(reason):
    raise HTTPException(400, reason)


def office(raw, kind):
    # Never extract files or follow document links. Bound XML before loading a workbook.
    with ZipFile(BytesIO(raw)) as z:
        if (
            len(z.infolist()) > 250
            or sum(i.file_size for i in z.infolist()) > 8_000_000
        ):
            raise HTTPException(413, "Office document too large. Export a smaller CSV.")
        if any(
            i.flag_bits & 1 or i.filename.endswith("vbaProject.bin")
            for i in z.infolist()
        ):
            invalid("Use a document without passwords or macros.")
        if kind == "docx":
            from defusedxml.ElementTree import iterparse

            ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
            yield ["Sentence"]
            with z.open("word/document.xml") as source:
                for _, item in iterparse(source, events=("end",), forbid_dtd=True):
                    if item.tag == ns + "p":
                        text = "".join(
                            t.text or "" for t in item.iter(ns + "t")
                        ).strip()
                        if text:
                            yield [text]
                        item.clear()
            return
    from openpyxl import load_workbook

    book = load_workbook(BytesIO(raw), read_only=True, data_only=True, keep_links=False)
    try:
        sheet = book.worksheets[0]
        if sheet.max_column and sheet.max_column > 40:
            invalid("Use up to 40 columns in the first worksheet.")
        sheet.reset_dimensions()
        for i, row in enumerate(sheet.iter_rows(values_only=True, max_col=41)):
            if i > 10000:
                raise HTTPException(
                    413, "Remove unused rows or export a smaller worksheet."
                )
            if any(v is not None for v in row):
                yield list(row)
    finally:
        book.close()


def json_records(records):
    keys = None
    for record in records:
        if isinstance(record, str):
            record = {"Sentence": record}
        if (
            not isinstance(record, dict)
            or not record
            or any(isinstance(v, (dict, list)) for v in record.values())
        ):
            invalid("Use a list of strings or flat JSON records.")
        if keys is None:
            keys = list(record)
            yield keys
        if record.keys() != set(keys):
            invalid("Each JSON record needs the same fields.")
        yield [record[k] for k in keys]


def parse(raw, kind):
    if kind in ("docx", "xlsx"):
        yield from office(raw, kind)
        return
    text = raw.decode(
        "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    )
    if "\x00" in text:
        invalid("Use UTF-8 text or a supported Office document.")
    if kind == "txt":
        yield ["Sentence"]
        for line in StringIO(text):
            if line.strip():
                yield [line.strip()]
    elif kind == "json":
        records = json.loads(text)
        if isinstance(records, dict):
            records = records.get("reviews", [records])
        if not isinstance(records, list):
            invalid("Use a JSON array of reviews.")
        yield from json_records(records)
    elif kind in ("jsonl", "ndjson"):
        yield from json_records(
            json.loads(line) for line in StringIO(text) if line.strip()
        )
    else:
        delimiter = "\t" if kind == "tsv" else ","
        if kind == "csv":
            try:
                delimiter = (
                    csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
                )
            except csv.Error:
                pass
        yield from csv.reader(
            StringIO(text, newline=""), delimiter=delimiter, strict=True
        )


def table(upload):
    kind = Path(upload.filename or "").suffix.lower().lstrip(".")
    if kind not in FORMATS:
        raise HTTPException(415, "Choose CSV, TSV, XLSX, TXT, DOCX, JSON or JSONL.")
    raw = upload.file.read(1_000_001)
    if len(raw) > 1_000_000:
        raise HTTPException(413, "Choose a file under 1 MB.")
    rows = []
    fields = None
    size = 0
    try:
        for row in parse(raw, kind):
            if not row:
                continue
            if kind == "xlsx":
                while row and row[-1] is None:
                    row.pop()
                if fields and len(row) < len(fields):
                    row.extend([None] * (len(fields) - len(row)))
            values = ["" if x is None else str(x) for x in row]
            if kind in ("json", "ndjson", "jsonl"):
                for value in values:
                    value.encode("utf-8")
            if fields is None:
                fields = [v.strip() for v in values]
                if (
                    len(fields) > 40
                    or len(set(fields)) != len(fields)
                    or any(not f or len(f) > 128 for f in fields)
                ):
                    invalid(
                        "Use up to 40 unique, nonempty column names under 129 characters."
                    )
                if "Predicted sentiment" in fields or (
                    "Score" in fields and "Model score" in fields
                ):
                    invalid("Remove existing prediction columns before analyzing.")
                continue
            if len(values) != len(fields):
                invalid(f"Check the column count in data row {len(rows) + 1}.")
            size += sum(map(len, values))
            if size > 2_000_000 or len(rows) >= MAX_ROWS:
                raise HTTPException(
                    413, "Split the file into smaller batches of up to 5,000 reviews."
                )
            rows.append(values)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            400, f"Cannot read this {kind.upper()} file. Check the format and encoding."
        ) from exc
    if not rows:
        invalid("The file contains no reviews.")
    keys = [re.sub("[^a-z]", "", k.lower()) for k in fields]
    suggested = next((fields[keys.index(n)] for n in NAMES if n in keys), None)
    return fields, rows, suggested or (fields[0] if len(fields) == 1 else None)


def reviews(upload, column):
    fields, values, suggested = table(upload)
    column = column or suggested
    if column not in fields:
        invalid("Choose a review column from the file preview.")
    texts = [r[fields.index(column)] for r in values]
    for i, text in enumerate(texts, 1):
        if len(text) > MAX_TEXT or not normalize(text):
            invalid(f"Data row {i} needs review text between 1 and 5,000 characters.")
    return [dict(zip(fields, row)) for row in values], texts
