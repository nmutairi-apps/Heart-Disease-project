# Predicting Heart Disease from Routine Clinical Data

**Group members:** nasser ·adeeb · saad

## Problem

Can routine measurements (age, sex, chest pain type, blood pressure, cholesterol, exercise-test results) predict
whether a patient has heart disease, and which of them matter most?

## Data

UCI Heart Disease database ([UCI dataset 45](https://archive.ics.uci.edu/dataset/45/heart+disease)), two hospitals:

| File | Hospital | Rows | Columns |
|---|---|---|---|
| `data/raw/heart_disease_cleveland.tsv.gz` | Cleveland Clinic Foundation, USA | 303 | 14 |
| `data/raw/heart_disease_hungarian.tsv.gz` | Hungarian Institute of Cardiology, Budapest | 294 | 14 |

The files come from the [PMLB](https://github.com/EpistasisLab/pmlb) mirror of the UCI data
(same records; category codes start at 0). Target: `1` = heart disease, `0` = no heart disease.

## How to run

1. Install [R](https://cran.r-project.org/) and [RStudio](https://posit.co/download/rstudio-desktop/).
2. Install the packages once (in the RStudio console):
   ```r
   install.packages(c("readr", "dplyr", "tidyr", "ggplot2", "caret", "recipes",
                      "glmnet", "kernlab", "randomForest", "gbm", "pROC", "rstudioapi"))
   ```

