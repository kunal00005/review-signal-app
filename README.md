# Review Signal

[Live application](https://kunal-reviews.onrender.com/) · [Interactive case study](https://kunal00005.github.io/review-signal/) · [API reference](https://kunal-reviews.onrender.com/docs) · [Evaluation tables](docs/results.md)

Review Signal classifies product reviews and shows where models disagree. Try “Great sound but the microphone keeps failing” in three-class mode and turn on the BERT comparison. The dashboard separates audio and microphone feedback, so the overall sentiment doesn't hide a specific complaint. The free service can take a minute to wake up.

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

