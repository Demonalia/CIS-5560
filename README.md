# LAPD Arrest Prediction Using Apache Spark ML

**Course:** CIS 5560 — Big Data Analytics  
**University:** California State University, Los Angeles  
**Project Type:** Group Machine Learning Project  
**Technology:** Apache Spark, PySpark, Spark ML, Databricks

## 1. Project Overview

This project analyzes the LAPD RIPA (AB 953) STOP Person Detail dataset to predict whether a person stop will result in a custodial arrest.

The dataset contains approximately 2.8 GB of police stop records. Apache Spark is used to process the data and implement five classification algorithms.

The objective is to compare machine learning models based on predictive performance, computational efficiency, and feature importance.

## 2. Team Members and Responsibilities

| Member | Responsibilities |
|---|---|
| Member 1 — McDonald Amaefule | Data preparation, Logistic Regression, Naive Bayes, CrossValidation, TrainValidationSplit, and feature importance |
| Member 2 — Zichen Xue | Data preparation, Decision Tree, and Random Forest |
| Member 3 — Vanessa Meraz | Data preparation, Gradient-Boosted Tree, model evaluation, and comparison |
| All Members | Collaboration on Naive Bayes, interpretation, project analysis, presentation, and term paper |

## 3. Dataset

**Dataset:** LAPD RIPA (AB 953) STOP Person Detail  
**Size:** Approximately 2.8 GB  
**Prediction Target:** Custodial Arrest (Yes/No)

The dataset includes information about police stops, including geographic information, perceived demographics, and reasons for stops.

The dataset is processed using PySpark for cleaning, feature engineering, and model preparation.

**Dataset download:** https://data.lacity.org/Public-Safety/LAPD-RIPA-AB-953-STOP-Person-Detail-from-7-1-2018-/bwdf-y5fe/about_data

## 4. Machine Learning Algorithms

Five classification algorithms are implemented using Apache Spark ML:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient-Boosted Tree
5. Naive Bayes

Models are evaluated using a held-out test dataset. Hyperparameter tuning is performed using CrossValidation and TrainValidationSplit.

## 5. Data Preparation

The data preparation process includes:

- Loading the LAPD dataset using PySpark
- Cleaning missing and inconsistent values
- Preparing the binary arrest prediction target
- Encoding categorical variables
- Assembling machine learning features
- Splitting data into training and testing sets
- Addressing class imbalance where applicable

## 6. Model Evaluation

Model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- Training Time

### Preliminary Model Results — Member 1

| Model | Accuracy | Arrest Recall | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 88.17% | 10.25% | 0.8174 |
| Naive Bayes | 86.00% | 21.87% | 0.5651 |
| Weighted Logistic Regression | 78.49% | 65.60% | 0.7599 |
| Logistic Regression + CrossValidation | 78.37% | 80.87% | 0.8200 |
| Logistic Regression + TrainValidationSplit | 78.37% | 80.87% | 0.8200 |

Results for Decision Tree, Random Forest, and Gradient-Boosted Tree will be incorporated into the final comparison.

### Computing Time

| Tuning Method | Training Time |
|---|---:|
| CrossValidation | 110.93 seconds |
| TrainValidationSplit | 48.26 seconds |

### Preliminary Model Results — Member 2

| Model | Accuracy | Arrest Recall | ROC-AUC |
|---|---:|---:|---:|
| Decision Tree | 89.66% | 10.48% | 0.7025 |
| Random Forest | 89.66% | 10.27% | 0.8275 |

| Model | Training Time |
|---|---:|
| Decision Tree | 361.19 seconds |
| Random Forest | 421.22 seconds |

### Preliminary Model Results — Member 3

| Model | PR AUC | ROC AUC | Accuracy | Precision | Recall | F1 Score | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gradient-Boosted Tree w/ Cross Validation | 0.646 | 0.8954 | 0.9235 | 0.7421 | 0.4615 | 0.5691 | 1821 | 31483 | 633 | 2125 |
| Gradient-Boosted Tree w/ Train Validation Split |  0.646 | 0.8954 | 0.9235 | 0.7421 | 0.4615 | 0.5691 | 1821 | 31483 | 633 | 2125 |
| Gradient-Boosted Tree w/o Demographic predictors | 0.6463 | 0.8932 | 0.924 | 0.7414 | 0.4686 | 0.5742 | 1849 | 31471 | 645 | 2097 |

| Model | Training Time on Hadoop|
|---|---:|
| Gradient-Boosted Tree w/ Cross Validation| 2 hrs 11 min |
| Gradient-Boosted Tree w/ Train Validation Split| 55 min |
| Gradient-Boosted Tree w/o demographic predictors | 1 min |

## 7. Permutation Feature Importance

Permutation Feature Importance is used to evaluate how individual features affect model prediction performance.

Preliminary results indicate that Reason for Stop and Reporting District are among the most influential predictors.

The feature-importance results will be finalized after verifying consistency with the model evaluation baseline.

## 8. Project Files

- `notebooks/` — PySpark machine learning implementations
- `data/` — Dataset information and download instructions
- `results/` — Evaluation tables and visualizations
- `presentation/` — Final group presentation
- `term_paper/` — Final research report

## 9. Running the Project

1. Download the LAPD RIPA dataset from the official source.
2. Import the project notebooks into Databricks.
3. Configure the dataset location and Spark environment.
4. Execute the preprocessing and machine learning notebooks.
5. Review the evaluation metrics and comparison tables.

## 10. Conclusion

The project compares five classification algorithms for predicting custodial arrests using Apache Spark ML.

Preliminary results from Member 1 demonstrate that tuned Logistic Regression can achieve higher arrest recall than the original model, although this comes with lower overall accuracy and precision.

The final model selection will be based on the complete comparison across all five algorithms, including performance, computing time, and limitations.
