import csv
from collections import Counter
from io import BytesIO, StringIO

from fastapi import Response
from reportlab.pdfgen.canvas import Canvas

MAX_ROWS = 5000
MAX_TEXT = 5000


def safe(cell):
    return "'" + cell if cell.lstrip().startswith(("=", "+", "-", "@")) else cell


def export_csv(rows, results):
    stream = StringIO()
    writer = csv.writer(stream)
    score = "Model score" if "Score" in rows[0] else "Score"
    writer.writerow([safe(k) for k in rows[0]] + ["Predicted sentiment", score])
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
    counts = Counter(labels)
    total = sum(counts.values())
    stream = BytesIO()
    pdf = Canvas(stream, pagesize=(595, 842))
    pdf.setFillColorRGB(0.06, 0.17, 0.2)
    pdf.rect(0, 680, 595, 162, fill=1, stroke=0)
    pdf.setFillColorRGB(1, 1, 1)
    pdf.setFont("Helvetica-Bold", 26)
    pdf.drawString(48, 755, "Review sentiment")
    pdf.setFont("Helvetica", 12)
    pdf.drawString(48, 716, f"{total:,} reviews   /   Model {version}")
    for i, (label, count) in enumerate(counts.most_common()):
        y = 610 - 75 * i
        pdf.setFillColorRGB(0.06, 0.17, 0.2)
        pdf.drawString(48, y, label)
        pdf.drawRightString(547, y, f"{count:,}  ({count / total:.1%})")
        pdf.setFillColorRGB(0.08, 0.55, 0.46)
        pdf.rect(48, y - 24, 499 * count / total, 10, fill=1, stroke=0)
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
