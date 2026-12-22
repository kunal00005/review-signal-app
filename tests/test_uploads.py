from io import BytesIO
from zipfile import ZipFile
import pytest
from openpyxl import Workbook
from fastapi.testclient import TestClient
from api import app


def excel():
    out = BytesIO()
    book = Workbook()
    book.active.append(["id", "Review Text"])
    book.active.append([1, "Excellent sound"])
    book.active.append([2, "Terrible sound"])
    book.save(out)
    return out.getvalue()


def word():
    out = BytesIO()
    with ZipFile(out, "w") as doc:
        doc.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Excellent sound</w:t></w:r></w:p><w:p><w:r><w:t>Terrible sound</w:t></w:r></w:p></w:body></w:document>',
        )
    return out.getvalue()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    with pytest.MonkeyPatch.context() as env:
        env.setenv(
            "DATABASE_URL", f"sqlite:///{tmp_path_factory.mktemp('files') / 'test.db'}"
        )
        with TestClient(app) as c:
            yield c


@pytest.mark.parametrize(
    ("extension", "data"),
    [
        ("csv", b"id;Feedback\n1;Excellent sound\n2;Terrible sound"),
        ("tsv", b"id\tText\n1\tExcellent sound\n2\tTerrible sound"),
        ("txt", b"Excellent sound\n\nTerrible sound"),
        ("json", b'["Excellent sound","Terrible sound"]'),
        ("jsonl", b'{"comment":"Excellent sound"}\n{"comment":"Terrible sound"}'),
        ("ndjson", b'{"review":"Excellent sound"}\n{"review":"Terrible sound"}'),
        ("xlsx", excel()),
        ("docx", word()),
    ],
)
def test_formats(client, extension, data):
    files = {"file": ("reviews." + extension, data)}
    before = client.get("/api/v1/model/info").json()["monitor"]["size"]
    preview = client.post("/api/v1/files/preview", files=files).json()
    assert preview["size"] == 2 and preview["column"]
    assert client.get("/api/v1/model/info").json()["monitor"]["size"] == before
    result = client.post("/api/v1/predict/bulk", files=files).json()
    assert [r["text"] for r in result["rows"]] == ["Excellent sound", "Terrible sound"]
    assert sum(result["counts"].values()) == 2


def test_user_column(client):
    files = {"file": ("reviews.csv", b"ID,Customer note\n17,Great product")}
    assert client.post("/api/v1/files/preview", files=files).json()["column"] is None
    result = client.post(
        "/api/v1/predict/bulk", params={"column": "Customer note"}, files=files
    ).json()
    assert result["rows"][0]["text"] == "Great product"
    assert result["original"] == [["17", "Great product"]]


@pytest.mark.parametrize(
    ("name", "data", "status"),
    [
        ("unknown.bin", b"invalid", 415),
        ("bad.xlsx", b"bad", 400),
        ("empty.txt", b"", 400),
        ("empty.json", b"[]", 400),
        ("bad.json", b'[{"review":{"nested":1}}]', 400),
        ("large.txt", b"a" * 1000001, 413),
    ],
)
def test_bad_files(client, name, data, status):
    assert (
        client.post("/api/v1/files/preview", files={"file": (name, data)}).status_code
        == status
    )


def test_counts_report(client):
    def generate(counts):
        return client.post(
            "/api/v1/report/counts", json={"version": "batch-test", "counts": counts}
        )

    assert generate({"Negative": 300000, "Positive": 700000}).content.startswith(
        b"%PDF"
    )
    for counts in [
        {},
        {"Negative": -1},
        {"Positive": 0},
        {"Positive": 1000001},
        {"unexpected": 1},
    ]:
        assert generate(counts).status_code == 422
