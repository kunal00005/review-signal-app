# Review Signal evaluation

Each table uses the same held-out reviews for every row. The bold model serves English predictions. BERT is available for single reviews. Training and evaluation details are in the [benchmark guide](benchmark.md).

Recall cells show the percentage and the number of correct labels out of the actual class count. The intervals below each table are approximate 95% Wilson intervals for recall. They illustrate sampling variability within a set and do not account for dataset shift or model selection.

## Three classes

Training used 1,789 Alexa reviews and 14,750 Electronics reviews. The selected model is Linear SVM C=1 (version `d6f27fa0fef8`).

### Alexa

| Model | Macro F1 | Accuracy | Balanced accuracy | Negative recall | Neutral recall | Positive recall |
|---|---:|---:|---:|---:|---:|---:|
| BERT · recall tuned | 70.4% | 90.0% | 76.3% | 58.5% (24/41) | 76.2% (16/21) | 94.0% (363/386) |
| Multilingual BERT | 65.3% | 90.8% | 68.8% | 87.8% (36/41) | 23.8% (5/21) | 94.8% (366/386) |
| Original logistic regression | 61.9% | 88.6% | 60.0% | 56.1% (23/41) | 28.6% (6/21) | 95.3% (368/386) |
| Random forest | 60.8% | 87.1% | 62.5% | 46.3% (19/41) | 47.6% (10/21) | 93.5% (361/386) |
| XGBoost | 59.2% | 86.6% | 60.9% | 41.5% (17/41) | 47.6% (10/21) | 93.5% (361/386) |
| **Linear SVM C=1** | 59.2% | 85.7% | 62.6% | 63.4% (26/41) | 33.3% (7/21) | 90.9% (351/386) |
| Logistic regression C=1 | 59.0% | 86.8% | 58.5% | 58.5% (24/41) | 23.8% (5/21) | 93.3% (360/386) |
| Multinomial NB | 58.9% | 85.3% | 59.5% | 53.7% (22/41) | 33.3% (7/21) | 91.5% (353/386) |
| Complement NB | 56.8% | 85.7% | 56.7% | 48.8% (20/41) | 28.6% (6/21) | 92.7% (358/386) |

| Model | Class | Precision | Recall interval |
|---|---|---:|---:|
| Linear SVM C=1 | Negative | 57.8% | 48.1%–76.4% |
| Linear SVM C=1 | Neutral | 18.4% | 17.2%–54.6% |
| Multilingual BERT | Negative | 65.5% | 74.5%–94.7% |
| Multilingual BERT | Neutral | 25.0% | 10.6%–45.1% |
| BERT · recall tuned | Negative | 88.9% | 43.4%–72.2% |
| BERT · recall tuned | Neutral | 31.4% | 54.9%–89.4% |

### Electronics

| Model | Macro F1 | Accuracy | Balanced accuracy | Negative recall | Neutral recall | Positive recall |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression C=1 | 65.7% | 68.8% | 66.0% | 70.0% (70/100) | 52.0% (26/50) | 76.0% (76/100) |
| Multilingual BERT | 64.9% | 72.8% | 65.3% | 93.0% (93/100) | 28.0% (14/50) | 75.0% (75/100) |
| BERT · recall tuned | 63.9% | 67.2% | 64.0% | 70.0% (70/100) | 48.0% (24/50) | 74.0% (74/100) |
| **Linear SVM C=1** | 61.5% | 66.4% | 61.3% | 77.0% (77/100) | 36.0% (18/50) | 71.0% (71/100) |
| Complement NB | 58.8% | 61.6% | 58.7% | 71.0% (71/100) | 44.0% (22/50) | 61.0% (61/100) |
| Multinomial NB | 57.4% | 59.2% | 57.7% | 68.0% (68/100) | 50.0% (25/50) | 55.0% (55/100) |
| XGBoost | 55.7% | 58.0% | 56.0% | 55.0% (55/100) | 46.0% (23/50) | 67.0% (67/100) |
| Random forest | 52.2% | 56.0% | 52.7% | 48.0% (48/100) | 36.0% (18/50) | 74.0% (74/100) |
| Original logistic regression | 48.5% | 60.4% | 51.3% | 71.0% (71/100) | 6.0% (3/50) | 77.0% (77/100) |

| Model | Class | Precision | Recall interval |
|---|---|---:|---:|
| Linear SVM C=1 | Negative | 68.1% | 67.8%–84.2% |
| Linear SVM C=1 | Neutral | 32.7% | 24.1%–49.9% |
| Multilingual BERT | Negative | 73.8% | 86.3%–96.6% |
| Multilingual BERT | Neutral | 38.9% | 17.5%–41.7% |
| BERT · recall tuned | Negative | 78.7% | 60.4%–78.1% |
| BERT · recall tuned | Neutral | 33.8% | 34.8%–61.5% |

## Binary

Training used 1,790 Alexa reviews and 14,750 Electronics reviews. The selected model is Logistic regression C=1 (version `b61917d82364`).

### Alexa

| Model | Macro F1 | Accuracy | Balanced accuracy | Negative recall | Positive recall |
|---|---:|---:|---:|---:|---:|
| Multilingual BERT | 84.7% | 94.4% | 88.2% | 80.5% (33/41) | 95.8% (390/407) |
| BERT · recall tuned | 84.7% | 94.4% | 88.2% | 80.5% (33/41) | 95.8% (390/407) |
| **Logistic regression C=1** | 81.5% | 93.5% | 83.3% | 70.7% (29/41) | 95.8% (390/407) |
| Complement NB | 79.0% | 92.9% | 79.6% | 63.4% (26/41) | 95.8% (390/407) |
| Multinomial NB | 79.0% | 92.9% | 79.6% | 63.4% (26/41) | 95.8% (390/407) |
| XGBoost | 78.5% | 93.1% | 77.5% | 58.5% (24/41) | 96.6% (393/407) |
| Linear SVM C=1 | 75.4% | 90.8% | 78.5% | 63.4% (26/41) | 93.6% (381/407) |
| Random forest | 74.6% | 89.7% | 80.1% | 68.3% (28/41) | 91.9% (374/407) |
| Original logistic regression | 72.1% | 89.7% | 74.6% | 56.1% (23/41) | 93.1% (379/407) |

| Model | Class | Precision | Recall interval |
|---|---|---:|---:|
| Logistic regression C=1 | Negative | 63.0% | 55.5%–82.4% |
| Multilingual BERT | Negative | 66.0% | 66.0%–89.8% |
| BERT · recall tuned | Negative | 66.0% | 66.0%–89.8% |

### Electronics

| Model | Macro F1 | Accuracy | Balanced accuracy | Negative recall | Positive recall |
|---|---:|---:|---:|---:|---:|
| Multilingual BERT | 81.6% | 82.0% | 82.5% | 85.0% (85/100) | 80.0% (120/150) |
| BERT · recall tuned | 81.6% | 82.0% | 82.5% | 85.0% (85/100) | 80.0% (120/150) |
| **Logistic regression C=1** | 78.9% | 79.2% | 80.2% | 85.0% (85/100) | 75.3% (113/150) |
| Complement NB | 78.1% | 78.4% | 79.2% | 83.0% (83/100) | 75.3% (113/150) |
| Multinomial NB | 78.1% | 78.4% | 79.2% | 83.0% (83/100) | 75.3% (113/150) |
| Random forest | 74.2% | 74.4% | 75.8% | 83.0% (83/100) | 68.7% (103/150) |
| XGBoost | 74.0% | 74.8% | 74.2% | 71.0% (71/100) | 77.3% (116/150) |
| Linear SVM C=1 | 73.0% | 73.2% | 74.5% | 81.0% (81/100) | 68.0% (102/150) |
| Original logistic regression | 71.3% | 72.0% | 71.7% | 70.0% (70/100) | 73.3% (110/150) |

| Model | Class | Precision | Recall interval |
|---|---|---:|---:|
| Logistic regression C=1 | Negative | 69.7% | 76.7%–90.7% |
| Multilingual BERT | Negative | 73.9% | 76.7%–90.7% |
| BERT · recall tuned | Negative | 73.9% | 76.7%–90.7% |
