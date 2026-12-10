# LAPD Arrest Prediction Using Apache Spark ML

**Course:** CIS 5560 — Big Data Analytics  
**University:** California State University, Los Angeles  
**Project Type:** Group Machine Learning Project  
**Technology:** Apache Spark, PySpark, Spark ML, Databricks

## 1. Project Overview

This project analyzes the LAPD RIPA (AB 953) STOP Person Detail dataset to predict whether a person stop resulted in a custodial arrest.

The dataset contains approximately 2.97 GB of police stop records, consisting of 3,574,409 records and 135 original attributes. Apache Spark is used to process the data and implement five classification algorithms.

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
**Size:** Approximately 2.97 GB  
**Total Records:** 3,574,409  
**Original Attributes:** 135  
**Prediction Target:** Custodial Arrest (Yes/No)

The dataset includes information about police stops, including geographic information, perceived demographics, and reasons for stops.

The dataset is processed using PySpark for cleaning, feature engineering, and model preparation.

Member 1 utilized the full dataset without random sampling, consisting of 399,859 custodial arrests and 3,174,550 non-arrest outcomes.

**Dataset download:** https://data.lacity.org/Public-Safety/LAPD-RIPA-AB-953-STOP-Person-Detail-from-7-1-2018-/bwdf-y5fe/about_data

## 4. Machine Learning Algorithms

Five classification algorithms are implemented using Apache Spark ML:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient-Boosted Tree
5. Naive Bayes

Models are evaluated using held-out test datasets. Hyperparameter tuning is performed using CrossValidation and TrainValidationSplit where applicable.

## 5. Data Preparation

The data preparation process includes:

- Loading the LAPD dataset using PySpark
- Cleaning missing and inconsistent values
- Preparing the binary arrest prediction target
- Encoding categorical variables
- Assembling machine learning features
- Splitting data into training and testing sets
- Addressing class imbalance where applicable
- Storing prepared data and feature vectors using Delta tables where applicable

## 6. Model Evaluation

Model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- PR AUC
- Confusion Matrix
- Training Time

### Model Results — Member 1 (Full Dataset)

The full-dataset experiment used 2,860,093 training records, 714,316 testing records, six original predictors, and 1,178 feature dimensions.

| Model | Accuracy | Arrest Recall | ROC AUC |
|---|---:|---:|---:|
| Logistic Regression | 89.47% | 9.02% | 0.8450 |
| Naive Bayes | 87.67% | 25.78% | 0.5820 |
| Weighted Logistic Regression | 79.04% | 82.28% | 0.8456 |
| Logistic Regression + CrossValidation | 79.18% | 82.14% | 0.8478 |
| Logistic Regression + TrainValidationSplit | 79.18% | 82.14% | 0.8478 |

### Computing Time — Member 1

| Model | Training Time |
|---|---:|
| Logistic Regression | 14.50 seconds |
| Naive Bayes | 3.66 seconds |
| Weighted Logistic Regression | 9.77 seconds |
| Logistic Regression + CrossValidation | 181.22 seconds |
| Logistic Regression + TrainValidationSplit | 71.74 seconds |

TrainValidationSplit reduced hyperparameter optimization time by approximately 60.41% compared with CrossValidation while achieving identical reported test performance.

### Model Results — Member 2

| Model | Accuracy | Arrest Recall | ROC AUC |
|---|---:|---:|---:|
| Decision Tree | 89.66% | 10.48% | 0.7025 |
| Random Forest | 89.66% | 10.27% | 0.8275 |

### Computing Time — Member 2

| Model | Training Time |
|---|---:|
| Decision Tree | 361.19 seconds |
| Random Forest | 421.22 seconds |

### Model Results — Member 3 (Full dataset - 3,630,085 records) 

| Model | PR AUC | ROC AUC | Accuracy | Precision | Recall | F1 Score | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gradient-Boosted Tree w/ Cross Validation | 0.6146 | 0.896 | 0.8303 | 0.3748 | 0.8241 | 0.5153 | 3252 | 26692 | 5424 | 694 |
| Gradient-Boosted Tree w/ Train Validation Split | 0.6146 | 0.896 | 0.8303 | 0.3748 | 0.8241 | 0.5153 | 3252 | 26692 | 5424 | 694 |
| Gradient-Boosted Tree w/o Demographic Predictors | 0.6127 | 0.8926 | 0.8333 | 0.3792 | 0.8211 | 0.5188 | 3240 | 26811 | 5305 | 706 |

### Computing Time — Member 3

| Model | Training Time |
|---|---:|
| Gradient-Boosted Tree w/ Cross Validation | 1463.61 sec |
| Gradient-Boosted Tree w/ Train Validation Split | 749.38 sec |
| Gradient-Boosted Tree w/o Demographic Predictors | 88.36 sec |

## 7. Permutation Feature Importance

Permutation Feature Importance is used to evaluate how individual predictors affect model performance by measuring the decrease in ROC AUC after randomly shuffling each predictor.

### Member 1 — Feature Importance Results

| Predictor | Logistic Regression + CV/TVS | Naive Bayes |
|---|---:|---:|
| Reason for Stop | 0.2787 | 0.0791 |
| Reporting District | 0.0227 | 0.0129 |
| Perceived Gender | 0.0027 | 0.0060 |
| Area Name | 0.0023 | 0.0001 |
| Perceived Race Before Contact | 0.0010 | -0.0181 |
| Perceived Age | 0.0002 | -0.0075 |

Reason for Stop and Reporting District were the most influential predictors across Member 1's evaluated models. These results represent predictive associations rather than causal relationships.

### Member 3 - Feature Importance Results (top 5)
| Feature | Mean Importance |
|---|---|
| Reason for Stop | 0.2786 |
| Basis of Reasonable Suspicion 2 | 0.1692 |
| Offense Type / Statute | .1272 |
| Basis of Reasonable Suspicion 1 | .0131 |
| Perceived Age | 0.0054 |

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

Member 1's full-dataset results demonstrate that class weighting and hyperparameter optimization substantially improve arrest detection. Optimized Logistic Regression achieved an arrest recall of 82.14% and a ROC AUC of 0.8478, while TrainValidationSplit reduced optimization time by approximately 60.41% compared with CrossValidation.

Naive Bayes demonstrated strong computational efficiency, while Gradient-Boosted Tree achieved the highest reported overall accuracy and ROC AUC across the team experiments.

Direct comparisons are limited by differences in dataset sizes, selected predictors, preprocessing procedures, and computing environments. Member 1's reported full-dataset results are also subject to verification following a correction to the training and testing split procedure.

The findings highlight the importance of balancing predictive performance, computational efficiency, and minority-class detection when analyzing imbalanced Big Data datasets. This project is intended for retrospective academic research rather than operational policing decisions.
