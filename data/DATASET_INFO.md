# LAPD RIPA Dataset Information

## Dataset Overview

**Dataset Name:** LAPD RIPA (AB 953) STOP Person Detail

**Original Dataset Size:** Approximately 2.8 GB

**Data Source:** Los Angeles Open Data Portal

**Official Dataset URL:** https://data.lacity.org/Public-Safety/LAPD-RIPA-AB-953-STOP-Person-Detail-from-7-1-2018-/bwdf-y5fe/about_data

## Dataset Description

This dataset contains LAPD police stop information collected under California's Racial and Identity Profiling Act (RIPA), AB 953.

Our project uses Apache Spark and PySpark to predict whether a police stop results in a custodial arrest.

## Dataset Used for Modeling

Due to computing and processing limitations in Databricks Free Edition, our machine learning experiments use a smaller sample of approximately 20,000 records.

**Sample File:** `LAPD_sample_20k.csv`

The original dataset contains approximately 2.8 GB of data. The full dataset is available through the official source linked above.

The 20,000-record sample is used for model development, training, testing, and evaluation.

## Prediction Target

The target variable is a binary classification label:

- `0` — No custodial arrest
- `1` — Custodial arrest

## Selected Features

The project uses the following predictors:

- Area Name
- Reporting District
- Perceived Gender
- Perceived Race Before Contact
- Reason for Stop
- Perceived Age

## Machine Learning Algorithms

The group compares five classification algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient-Boosted Tree
5. Naive Bayes

## Dataset Limitations

The sample dataset may not fully represent all records in the original LAPD dataset. Consequently, the results should not automatically be generalized to the entire population of LAPD stops.

The use of perceived demographic attributes also raises potential fairness and bias concerns. Feature importance does not establish causation.
