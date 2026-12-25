# How should missing values be filled in?

[![CI](https://github.com/piotr-druzdzel/Horse-Colic-KNN-Imputation/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Horse-Colic-KNN-Imputation/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

**A study of k-nearest-neighbours (KNN) imputation on the veterinary records of 344 horses with colic: what the gaps mean, how well hidden values can be recovered, and whether better guesses lead to better predictions.**

The analysis is in [one notebook](horse_colic_imputation.ipynb) that runs in about a minute.

![Three panels with 95% intervals against filling gaps with the mean or most frequent category. KNN with 20 neighbours reduces the error on hidden measurements by 6.1% and recovers 8.5 points more hidden findings, chained regression 8.2% and 8.8 points; the change in ROC AUC when predicting survival is indistinguishable from zero for all.](images/better-guesses-same-predictions.png)

## In short

- **Dropping incomplete records is not an option.** 28.1% of the examination values are missing, and only 6 of 344 horses have a complete record.
- **Codes must vote, not be averaged.** If KNN averages category codes, it recovers 42% of the hidden findings, less than always answering the most frequent category (44%). If the neighbours vote, it recovers 52%.
- **Five neighbours, the default of scikit-learn, are too few here.** For measurements they are no better than the plain mean. Twenty neighbours reduce the error by 6.1%; a regression model per variable gets to 8.2%.
- **Better guesses do not give better predictions.** Whether a horse lives is predicted with a ROC AUC between 0.80 and 0.81 after every imputer, and by a random forest that is given the gaps as they are. The differences cannot be told apart from zero.

## Findings

### 1. Almost every record has gaps, and some gaps have no answer

![Map of the gaps: 19 examination columns by 344 horses, sorted by the number of gaps; the share missing runs from 7% for the pulse to 82% for the reflux pH.](images/gaps.png)

The share of missing values runs from 7% for the pulse to 82% for the pH of the nasogastric reflux. That last column shows why a gap needs a look before it is filled. The pH can only be measured when there is reflux: it is recorded for 61% of the horses with reflux and for 5% of those without. Of its 281 gaps, 123 belong to horses that had no reflux, so there was nothing to measure. An imputer fills them with a plausible number all the same.

### 2. The gaps say a little about the outcome

![Dumbbell chart: share of horses that lived with the value recorded and missing, for 19 columns; the largest difference is rectal temperature, 66% against 46%, with an adjusted p-value of 0.08.](images/gaps-and-outcome.png)

Of the horses without a recorded rectal temperature 46% lived, of the others 66%. That is the largest of 19 differences, and once their number is accounted for none is significant (adjusted p = 0.08 for the temperature). All gaps together do carry a weak signal: a model that sees only *which* values are missing predicts survival with a ROC AUC of 0.59, where guessing gives 0.50 (permutation test: p = 0.02). Telling a model about the gaps in addition to the values does not help it (difference -0.017, 95% interval -0.038 to +0.004).

### 3. Codes must vote, not be averaged

![Left: for the peripheral pulse, KNN on averaged codes fills 50% of the gaps with "increased", a finding of 2% of the horses. Right: hidden findings recovered, from 31% for the mean of the codes to 52% for KNN with votes.](images/codes.png)

Twelve of the 19 columns are codes. For the peripheral pulse, 1 is normal, 2 is increased and 3 is reduced, so the average of a normal and a reduced pulse is "increased". KNN on averaged codes puts that into 50% of the gaps, although only 5 of 262 horses have it. The remedy is one 0/1 column per category: the average over the neighbours is then their vote. How the table is prepared decides whether KNN is worse or better than the simplest guess:

| Hidden values recovered by | Findings recovered | Error on measurements |
|:--|--:|--:|
| Mean / most frequent category | 43.9% | 1.003 |
| KNN, codes averaged | 41.6% | 0.941 |
| KNN, codes sorted into clinical order, averaged | 46.2% | 0.943 |
| KNN, votes, measurements not scaled | 47.1% | 0.967 |
| **KNN, votes, measurements scaled** | **52.4%** | **0.942** |

*k = 20. Findings: mean over 12 columns. Error: root mean squared error in standard deviations, mean over 7 columns.*

### 4. More neighbours give better guesses, but more uniform ones

![Three curves against k from 1 to 80: measurements get better than the mean only above five neighbours, findings improve up to 20, and the spread of the guesses falls from 100% to 19% of the true spread.](images/neighbours.png)

A single neighbour is a bad guide: its error on measurements is 32% larger than that of the plain mean. Five neighbours match the mean, and between 20 and 40 the curves are flat. The price is in the third panel. With 20 neighbours the guesses vary only 31% as much as the true values. That is right for a single best guess, and wrong for everything that depends on the spread, such as a correlation or a confidence interval.

### 5. Some columns can be filled in, others cannot

![Gain per column for KNN and chained regression with 95% intervals: about 20% for pulse and packed cell volume, 23 points for the peripheral pulse, and nothing for reflux pH, abdominal fluid protein and nasogastric gas.](images/columns.png)

The error falls by 20% for the pulse and by 18% for the packed cell volume, and 23 points more of the peripheral pulse findings are recovered. All three describe the circulation, so they can stand in for each other. For the reflux pH and the protein in the abdominal fluid, the two columns with the most gaps, no method beats the mean.

The rival of KNN here is chained regression: each variable is predicted from all the others, in rounds. It recovers as many findings as KNN (+0.3 points, interval -0.6 to +1.2) and has a slightly smaller error on measurements (by 2.2%, interval 1.0% to 3.3%). One trap: scikit-learn's `IterativeImputer` works column by column, and on 0/1 columns it recovers no more than the most frequent category (43.7% against 43.9%), because each column is predicted from its own siblings. The `ChainedImputer` in this repository predicts all columns of a finding together, from the other variables only.

### 6. The prediction does not care

![ROC AUC on 50 test folds: logistic regression and random forest between 0.80 and 0.81 after every imputer, the same forest with the gaps left in at 0.80, gradient boosting at 0.80, only the gaps at 0.59.](images/prediction.png)

| Gaps handled by | Logistic regression | Difference to the mean | Random forest | Difference to the mean |
|:--|--:|--:|--:|--:|
| Mean / most frequent | 0.807 | | 0.804 | |
| KNN, k = 5 | 0.809 | +0.002 (-0.014 to +0.018) | 0.802 | -0.002 (-0.029 to +0.026) |
| KNN, k = 20 | 0.810 | +0.004 (-0.008 to +0.016) | 0.811 | +0.007 (-0.019 to +0.033) |
| Chained regression | 0.807 | 0.000 (-0.011 to +0.011) | 0.805 | +0.001 (-0.022 to +0.024) |
| Gaps left in | | | 0.804 | 0.000 (-0.012 to +0.012) |

*ROC AUC, mean of 5-fold cross-validation repeated 10 times, with 95% intervals of the paired differences.*

Every interval contains zero, so on this data the imputers cannot be ranked by their predictions. The logistic regression with KNN (k = 20) is right for 75.1% of the horses, against 62.5% for always answering "lived". If the goal is the prediction, the simplest imputation is enough here, or a model that accepts gaps. If the goal is the filled-in table itself, the method matters, and its preparation matters more.

## Method

```mermaid
flowchart LR
    A["UCI archive<br/>SHA-256 checked"] --> B["Cleaning: one record per horse,<br/>one unit, documented codes<br/>344 horses"]
    B --> C["Hide every known value once,<br/>a tenth at a time, 10 rounds"]
    C --> D["Fill in: mean, KNN,<br/>chained regression"]
    D --> E["Compare with the truth,<br/>bootstrap over horses"]
    B --> F["5-fold cross-validation, 10 times,<br/>imputer fitted inside each fold"]
    F --> G["Predict survival:<br/>paired differences in ROC AUC"]
```

| | |
|:---|:---|
| Records | The two files (300 and 68 records) are pooled. 22 horses have two records, 19 of them with practically the same examination; each horse keeps its first. Two horses without an outcome are left out. |
| Units | Total protein is recorded in g/dl for 227 horses and in g/l for 98. All become g/dl; as it stands, the column has a mean of 24.8, a value between 13 and 36, where no horse is. |
| Features | The 19 columns of the examination. The lesion columns and `cp_data` are known only after an operation or autopsy, and surgery is a later decision. With the lesion known, the ROC AUC would rise by 0.027. |
| Imputers | Mean / most frequent, `KNNImputer`, and chained ridge regression. Measurements are scaled, categories are 0/1 columns. The number of neighbours and the ridge penalty are the ones that recover hidden values best. |
| Realistic gaps | As a check, horses take over the complete gap pattern of another horse. The gains are smaller (KNN: 4.4% and 6.4 points; chained regression: 5.0% and 7.3 points) and the order stays. |
| Models | Logistic regression, a random forest after each imputer and with the gaps left in, and gradient boosting with the gaps left in. Died and euthanised are one class. |
| Uncertainty | 95% intervals: 2,000 bootstrap samples of horses for the recovery, and the correction of Nadeau and Bengio (2003) for the overlapping folds of the cross-validation. |

## Limits

- **344 horses.** For the logistic regression with KNN (k = 20), a gain of up to about 0.016 in ROC AUC is still compatible with the data; for the random forest, 0.033.
- **Only recorded values can be hidden.** If the values that are really missing differ from the recorded ones, no test of this kind can see it.
- **The settings of KNN and of chained regression are chosen on the same hidden values that score them.** With curves this flat the effect is small, and it is the same for both.
- **Single imputation.** Filling each gap once hides the uncertainty of the guess; multiple imputation is the tool when the spread matters.
- **Records from before 1990, from one source.** The conclusions are about imputation on a small, mixed table, not about treating horses.

## Data

The [Horse Colic dataset](https://archive.ics.uci.edu/dataset/47/horse+colic) of the UCI Machine Learning Repository, created by Mary McLeish and Matt Cecile at the University of Guelph. It is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Citation, as the repository asks:

> McLeish, M. & Cecile, M. (1989). Horse Colic [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58W23

The data are not part of this repository. The notebook downloads the archive (14 KB) from UCI on its first run, checks `horse-colic.data` and `horse-colic.test` against their SHA-256 checksums, and keeps them in `data/`, which git ignores.

The starting point of this study was the tutorial [kNN Imputation for Missing Values in Machine Learning](https://machinelearningmastery.com/knn-imputation-for-missing-values-in-machine-learning/) by Jason Brownlee; the analysis and the code here are independent of it.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
make setup        # install the locked dependencies
make notebook     # download the data, run the notebook, rewrite the charts and results/summary.json
make ci           # lint (the notebook included), types and tests
```

Every chart in this README is written by the notebook, and a test checks that the README quotes `results/summary.json` correctly.

## Project structure

```
horse_colic_imputation.ipynb    the analysis
src/horse_colic/data.py         download with checksums, codebook, cleaning
src/horse_colic/impute.py       votes instead of averaged codes, chained imputer
src/horse_colic/evaluate.py     hiding known values, bootstrap over horses, corrected intervals
tests/                          tests of the helpers, and of the numbers in this README
results/summary.json            the numbers quoted above, written by the notebook
images/                         the charts above, written by the notebook
```

## License

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The Horse Colic dataset is not covered by it: it is downloaded from the UCI Machine Learning Repository and keeps its own licence (CC BY 4.0).
