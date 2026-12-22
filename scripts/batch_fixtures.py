"""Generate synthetic files for the optional browser capacity test. No production data."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import Workbook


def write_batch(directory: Path) -> None:
    directory.mkdir(exist_ok=True, parents=True)
    book = Workbook(write_only=True)
    sheet = book.create_sheet("Reviews")
    sheet.append(["id", "review"])
    for i in range(6200):
        sheet.append([i, "The speaker sounds really good" if i % 2 else "Bad speaker"])
    book.save(directory / "test.xlsx")
    with ZipFile(directory / "test.docx", "w", compression=ZIP_DEFLATED) as z:
        z.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            + ("<w:p><w:r><w:t>Excellent speaker</w:t></w:r></w:p>" * 6200)
            + "</w:body></w:document>",
        )
    with (directory / "test.csv").open("xb") as f:
        header = b"id,review,note\n"
        f.write(header)
        for i in range(1_000_000):
            text = "Great sound quality" if i % 2 else "Very bad sound quality"
            width = 249 - (len(header) if i == 0 else 0)
            f.write(
                f"{i},{text} for unit {i},synthetic metadata".ljust(width).encode()
                + b"\n"
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "directory", type=Path, help="New directory for 250 MB of local test data"
    )
    args = cli.parse_args()
    if args.directory.exists():
        cli.error("Use a new directory to avoid replacing files")
    write_batch(args.directory)
