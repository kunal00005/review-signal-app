# Review Signal

[Live application](https://kunal-reviews.onrender.com/) · [Interactive case study](https://kunal00005.github.io/review-signal/) · [API reference](https://kunal-reviews.onrender.com/docs) · [Evaluation tables](docs/results.md)

Review Signal classifies product reviews and shows where models disagree. Try “Great sound but the microphone keeps failing” in three-class mode and turn on the BERT comparison. The dashboard separates audio and microphone feedback, so the overall sentiment doesn't hide a specific complaint. The free service can take a minute to wake up.

## Try a file

On the [live dashboard](https://kunal-reviews.onrender.com/), select **Upload file** and **Try sample data**. Check the preview, select a review column, then choose **Analyze file**. Filter predictions by sentiment, search for a phrase or download a CSV, JSON file or PDF summary. CSV exports retain the original columns.

| File | Layout |
| --- | --- |
| CSV, TSV, XLSX | Unique column names on the first row. Excel uses the first worksheet. |
| TXT, DOCX | One review per nonempty line or paragraph. |
| JSON, JSONL, NDJSON | Strings or flat records with matching fields. JSON uses an array. |

Use English reviews with up to 40 columns and 5,000 characters per review. The website supports **up to 250 MB or 1,000,000 rows**, whichever comes first. DOCX and XLSX allow 50 MB compressed with additional expansion limits. Use a desktop browser and keep the tab open until you export. Split the batch if device memory is limited.

Files over 1 MB stay in the browser. Smaller files normally go to [FastAPI](app/uploads.py) for preview and switch to browser processing if they exceed server limits. Check **Always process files on this device** before choosing a file to skip that upload. The [worker](frontend/batch.worker.js) reads slices, scores the selected column with the exported TF-IDF classifiers and pages through results. Browser batches do not populate the server monitor. CSV and JSON are generated locally. A PDF request sends counts and a model version only.

The [API](https://kunal-reviews.onrender.com/docs) stays limited to 1 MB and 5,000 reviews per request on free compute. Use multipart uploads at `/api/v1/files/preview` and `/api/v1/predict/bulk`. Pass `column` to override detection and `mode=three` to include neutral predictions.

After retraining, regenerate browser weights with `python -m scripts.browser_models`, verify predictions with `python -m pytest tests/test_browser_models.py`, then rebuild the frontend. To repeat the optional browser capacity test, run `python -m scripts.batch_fixtures scratch-batch` and set BATCH_FIXTURES to the absolute output directory when running frontend/large.spec.js. The synthetic CSV uses about 250 MB of local disk space.

## What changed when the training set grew?

On 448 held-out Alexa reviews, expanded training and richer features increased binary logistic regression macro F1 from **72.1% to 81.5%**. The classifier found 29 of 41 negative reviews, up from 23. Frozen BERT reached 84.7% macro F1.

Neutral feedback was harder. Using three stars as a proxy, the first hybrid lost recall. On a fresh 500-review sample, the second hybrid raised precision from 40.82% to 41.06% and recall from 60% to 62%. Both paired confidence intervals include zero. The hybrid remains experimental. See the [decision rule](ml/neutral.py) and [paired evaluation](ml/precision.py).

## Explore the implementation

| Area | Code |
| --- | --- |
| Training and evaluation | [Feature extraction](ml/representation.py), [benchmark](ml/benchmark.py), [experiment design](docs/benchmark.md) |
| Inference | [Memory-mapped BERT](app/compact.py), [classifiers and explanations](app/predict.py) |
| Service | [FastAPI](api.py), [PostgreSQL](app/store.py), [request limits](app/runtime.py) |
| React interface | [Dashboard](frontend/main.jsx), [model comparison](frontend/Comparison.jsx), [queue simulator](frontend/Queue.jsx) |
| Verification | [Experiment tests](tests/test_precision.py), [browser tests](frontend/dashboard.spec.js) |

## Run locally

From the repository root, with Docker installed, run

```sh
docker build -f Dockerfile.render -t review-signal .
docker run --rm -p 127.0.0.1:10000:10000 review-signal
```

Open [localhost](http://127.0.0.1:10000/). The build downloads and verifies the [nlptown BERT checkpoint](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment). The expanded scikit-learn bundles and compiled dashboard are included. Only load model files from a trusted checkout. For UI changes, use Node 24 and run `npm --prefix frontend ci` and `npm --prefix frontend run build` before rebuilding the image.

The public demo stores prediction labels, model versions and voluntary corrections. Review history stays in the browser and retention is opt-in. Use non-sensitive examples. Render provides the database URL at runtime. Without PostgreSQL the demo uses temporary SQLite. The raw training corpora, uploaded files and database contents are excluded.


## Browser capacity check

A desktop Edge test opened the hosted app and processed a 250,000,000-byte CSV with 1,000,000 distinct synthetic reviews in about 85 seconds. The fixture varies unit IDs on two short review patterns and pads a metadata column to exercise file size. Three separate health and prediction checks succeeded during processing. This measures one device and workload. Long reviews and smaller devices can take longer or require smaller batches.

The [browser tests](frontend/large.spec.js) separately verify filtering and CSV, JSON and PDF export on 34,000 rows. The [fixture generator](scripts/batch_fixtures.py) and [Python parity tests](tests/test_browser_models.py) support local reproduction.
