# Reproduce the review benchmark

The expanded workflow uses the original Alexa holdouts for continuity and a second Electronics sample for comparison. Positive, neutral and negative are derived from ratings. They are imperfect proxies for the wording of each review. Neither dataset establishes performance on a new language, on other retailers or on reviews an outside model may have seen during pretraining.

## Data and evaluation

- The source is [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) from the McAuley Lab, Electronics category. See Hou et al., [Bridging Language and Items for Retrieval and Recommendation](https://arxiv.org/abs/2403.03952). The script reads a prefix of the compressed data stream. It keeps up to 3,000 verified purchases per star rating dated January 2021 or later, with at least four normalized tokens, a Latin letter and at most 1,100 characters. It stores only star ratings and text. The sample is deliberately balanced and may contain non-English text.
- Each accepted reviewer contributes at most one review. Normalized text is unique. Conflicting duplicate keys seen in the scanned prefix are excluded. A normalized match against any raw Alexa text is rejected. Similar paraphrases and product overlap can remain.
- Electronics uses 50 held-out reviews per rating with seed 42. This gives 100 negative, 50 neutral and 100 positive examples for three classes. Binary combines the last two groups. The remaining Electronics examples enter only classical training. No decision thresholds are tuned on the Electronics test rows.
- Alexa retains the old 80/20 splits separately for binary and three-class tasks. Do not compare those two modes as if they contained identical reviews. Both test sets have been inspected in earlier iterations. Use a fresh evaluation set for a release decision.
- Classical models use a sparse union of word unigrams/bigrams and within-word character fragments of lengths 3–5. Each of three folds learns its own vocabulary from Electronics training rows and the corresponding Alexa training portion. Random forest and XGBoost additionally use the 3,000 highest chi-square features fitted on each training fold.
- For each algorithm, a logistic calibration layer learns from out-of-fold Alexa training scores. A grid search over class weights maximizes 55% macro F1 plus 45% balanced accuracy, with twice the shortfall from 88% positive recall subtracted. The 88% reference is a soft penalty. Calibration and weight selection share the same training predictions. The validation objective serves only to choose a model. The dashboard reports separate held-out results.
- BERT is the frozen [nlptown multilingual star classifier](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment). Both variants use the same cached star scores. The default takes the largest grouped probability. The second variant fits decision weights on the Alexa training portion only. The weights shift decisions without changing the probabilities shown. We did not fine-tune the transformer. Its training overlap with Alexa is unknown.
- Model metrics use classifier decisions. At runtime the English API can separately abstain with Unknown if there are no matching features. Precision describes how often a predicted label was correct. Recall describes how many examples of a true label were found. The matrix shows actual classes in rows.
- Topic evaluation is a small diagnostic. The assistant manually annotated selected examples from the three-class Alexa holdout in Data/aspect_check.csv. The script checks the first predicted clause for each annotated topic and counts absent topics as misses. The set is subjective, deliberately selected and too small to estimate generalization.

## Commands

Training requires a separate copy of the Alexa review corpus at Data/amazon_alexa.tsv. Use the [Docker quickstart](../README.md) for inference without the training data.

Run inside the prepared Python 3.12 environment from the project root, with the original models already built by python -m ml.train. Use the same environment to train and serve. This is CPU-intensive. The Electronics download streams part of a large archive. The BERT download requires approximately 670 MB.

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="2"
.\.runtime\Scripts\python.exe -m pip install -r requirements-optional.txt
.\.runtime\Scripts\python.exe -m ml.download_bert
.\.runtime\Scripts\python.exe -m ml.expand
.\.runtime\Scripts\python.exe -m ml.bert_scores
.\.runtime\Scripts\python.exe -m ml.benchmark
.\.runtime\Scripts\python.exe -m ml.report
.\.runtime\Scripts\python.exe -m ml.aspect_check
.\.runtime\Scripts\python.exe -m ml.track
.\.runtime\Scripts\python.exe -m pytest tests -q
.\.runtime\Scripts\python.exe run.py
```

Inspect the Models tab and choose Alexa or Electronics. Rank models by any displayed metric. Click a row for its precision, recall and confusion matrix. For inference select the class mode and then the engine in Analyze. Enable **Compare predictions with BERT** to see both BERT variants beside the selected classical pipeline for the same text. Bulk scoring always uses the English model.

```json
{"text":"Great audio but the microphone keeps failing","mode":"three","engine":"bert-tuned","compare":true}
```

POST this JSON to /api/v1/predict. The engine field accepts classic, bert or bert-tuned. The optional comparison uses one transformer pass. The main sentiment, feedback and model version correspond to the selected engine. The two BERT variants have identical decisions in binary mode for this run. For three classes, the tuned rule multiplies the negative score by 0.4, neutral by 1.25 and positive by 1 before choosing the largest score. The displayed probabilities remain unweighted.

The tree classifiers use a training-only chi-square filter for the top 3,000 features. The other classical classifiers use all available features. No external rows inform the threshold search apart from learning the base classifiers on the training portion of Electronics.

The launcher reads models/expanded when available. Set USE_BASELINE=1 before starting to restore the original model behavior. Clear the optional local score cache models/bert-scores.json if you change transformer weights or tokenization. The cache maps hashes to five probabilities. Keep it and the downloaded data private. The dashboard downloads only aggregate metrics. The optional MLflow command logs aggregate reports locally under mlruns unless MLFLOW_TRACKING_URI is set.



The 33 annotated topic cases also served as development examples for improving setup phrase detection and the sentiment lexicon. Interpret this check as a regression diagnostic. No topic labels entered the global classifier's target or decision rule.

The initial topic check matched 20 labels, missed 4 topic mentions and disagreed on 9. After the model and heuristic updates, it matched 27 labels and disagreed on 6, with all mentions detected. See [per-case results](../models/aspect-check.json).

