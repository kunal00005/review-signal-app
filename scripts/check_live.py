"""Exercise the public demo with synthetic labels. Writes sample events and one correction."""

import httpx


def check():
    with httpx.Client(base_url="https://kunal-reviews.onrender.com", timeout=130) as c:

        def get(path):
            return c.get(path).raise_for_status()

        def post(path, **kwargs):
            return c.post("/api/v1/" + path, **kwargs).raise_for_status()

        assert get("/ready").json()["status"] == "ready"
        assert "SwaggerUIBundle" in get("/docs").text
        assert "/api/v1/predict" in get("/openapi.json").json()["paths"]
        info = get("/api/v1/model/info").json()
        print("Storage", info["storage"])
        assert info["multilingual"] and info["hybrid_available"]
        result = post("predict", json={"text": "The sound is excellent."}).json()
        assert result["sentiment"] == "Positive"
        assert result["explanation"]
        after = get("/api/v1/model/info").json()["monitor"]
        assert after["size"] >= min(500, info["monitor"]["size"] + 1)
        assert post(
            "feedback",
            json={
                "version": result["model_version"],
                "label": "Positive",
                "correction": "Positive",
            },
        ).json()["saved"]
        assert (
            post(
                "predict",
                json={
                    "text": "Me encanta la calidad del sonido",
                    "mode": "multilingual",
                },
            ).json()["sentiment"]
            == "Positive"
        )
        mixed = post(
            "predict",
            json={
                "text": "Excellent sound but awful setup",
                "mode": "three",
                "compare": True,
                "engine": "hybrid",
            },
        ).json()
        assert len(mixed["comparison"]) == 4
        sample = get("/sample.csv").content
        csv = post(
            "predict/bulk?output=csv", files={"file": ("demo.csv", sample, "text/csv")}
        )
        assert "Predicted sentiment" in csv.text
        pdf = post(
            "report",
            json={
                "labels": ["Positive", "Negative"],
                "version": result["model_version"],
            },
        )
        assert pdf.content.startswith(b"%PDF")
        assert c.post("/api/v1/predict", json={"text": " "}).status_code == 422
        print(
            "Predictions, monitoring, corrections, Swagger, CSV, PDF and validation passed."
        )


if __name__ == "__main__":
    check()
