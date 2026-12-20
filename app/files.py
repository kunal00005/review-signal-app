import csv
from collections import Counter
from io import BytesIO, StringIO

from fastapi import HTTPException, Response
from reportlab.pdfgen.canvas import Canvas

from ml.data import normalize

MAX_ROWS = 5000
MAX_TEXT = 5000


def read_csv(upload):
    try:
        reader = csv.DictReader(
            StringIO(upload.file.read().decode("utf-8-sig")), strict=True
        )
        fields = reader.fieldnames or []
        if (
            len(fields) > 40
            or len(set(fields)) != len(fields)
            or not "Sentence" in fields
        ):
            raise HTTPException(
                400, "Use unique column names including Sentence (up to 40 columns)."
            )
        if {"Predicted sentiment", "Score"} & set(fields):
            raise HTTPException(400, "Remove existing result columns before analyzing.")
        rows = []
        for line, row in enumerate(reader, 2):
            if len(rows) >= MAX_ROWS:
                raise HTTPException(413, "Limit uploads to 5,000 reviews.")
            if (
                None in row
                or None in row.values()
                or not normalize(row["Sentence"])
                or len(row["Sentence"]) > MAX_TEXT
            ):
                raise HTTPException(
                    400, f"Check fields and review length at record {line}."
                )
            rows.append(row)
        if not rows:
            raise HTTPException(400, "The CSV has no reviews.")
        return rows
    except (UnicodeError, csv.Error) as exc:
        raise HTTPException(400, "Upload a valid UTF-8 CSV.") from exc


def safe(cell):
    return "'" + cell if cell.lstrip().startswith(("=", "+", "-", "@")) else cell


def export_csv(rows, results):
    stream = StringIO()
    writer = csv.writer(stream)
    writer.writerow([safe(k) for k in rows[0]] + ["Predicted sentiment", "Score"])
    for row, result in zip(rows, results):
        writer.writerow(
            [safe(v) for v in row.values()]
            + [result["sentiment"], result["confidence"]]
        )
    return Response(
        stream.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="Predictions.csv"'},
    )


def report(labels, version):
    stream = BytesIO()
    pdf = Canvas(stream, pagesize=(595, 842))
    pdf.setFillColorRGB(0.06, 0.17, 0.2)
    pdf.rect(0, 680, 595, 162, fill=1, stroke=0)
    pdf.setFillColorRGB(1, 1, 1)
    pdf.setFont("Helvetica-Bold", 26)
    pdf.drawString(48, 755, "Review sentiment")
    pdf.setFont("Helvetica", 12)
    pdf.drawString(48, 716, f"{len(labels):,} reviews   /   Model {version}")
    for i, (label, count) in enumerate(Counter(labels).most_common()):
        y = 610 - 75 * i
        pdf.setFillColorRGB(0.06, 0.17, 0.2)
        pdf.drawString(48, y, label)
        pdf.drawRightString(547, y, f"{count:,}  ({count / len(labels):.1%})")
        pdf.setFillColorRGB(0.08, 0.55, 0.46)
        pdf.rect(48, y - 24, 499 * count / len(labels), 10, fill=1, stroke=0)
    pdf.setFillColorRGB(0.1, 0.2, 0.24)
    pdf.drawString(
        48, 210, "Summary of submitted predictions. Ratings are proxies for sentiment."
    )
    pdf.drawString(
        48, 190, "Unknown indicates that no vocabulary terms matched the review."
    )
    pdf.save()
    return Response(
        stream.getvalue(),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="Sentiment.pdf"'},
    )
