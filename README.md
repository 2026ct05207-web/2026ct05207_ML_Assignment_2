
# Machine Learning Classification using Spambase Dataset

## 1. Problem Statement

The objective of this assignment is to build and evaluate different machine learning classification models for detecting spam emails. The Spambase dataset is used to classify emails as spam or non-spam.

Five classification algorithms are implemented and compared using multiple evaluation metrics.

## 2. Dataset Description

The Spambase dataset is obtained from the UCI Machine Learning Repository.

The dataset contains 4,601 original instances and 57 input features. The target variable is `spam`.

- `0` = Non-spam email
- `1` = Spam email

After removing duplicate rows, the dataset contains 4,210 instances.

All 57 input features are numerical, so categorical encoding is not required.

## 3. Data Preprocessing

The following preprocessing steps were performed:

- Checked for missing values
- Checked and removed duplicate rows
- Separated input features and target variable
- Applied median imputation using a preprocessing pipeline
- Applied StandardScaler for feature scaling
- Performed an 80:20 stratified train-test split
- Used random_state = 42 for reproducibility

The final dataset was divided into:

- Training data: 3,368 instances
- Testing data: 842 instances

## 4. Machine Learning Models

The following classification models were implemented:

1. Logistic Regression
2. Decision Tree
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest

## 5. Evaluation Metrics

The models were evaluated using:

- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

## 6. Model Comparison

| Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9347 | 0.9768 | 0.9297 | 0.9048 | 0.9170 | 0.8634 |
| Decision Tree | 0.9074 | 0.9053 | 0.8817 | 0.8869 | 0.8843 | 0.8071 |
| KNN | 0.9133 | 0.9546 | 0.9148 | 0.8631 | 0.8882 | 0.8184 |
| Naive Bayes | 0.8290 | 0.9471 | 0.7143 | 0.9524 | 0.8163 | 0.6864 |
| Random Forest | 0.9454 | 0.9896 | 0.9367 | 0.9256 | 0.9311 | 0.8859 |

GRAPHS:

<img width="1017" height="500" alt="image" src="https://github.com/user-attachments/assets/820efd1c-11ef-439f-928a-a6824a5275c4" />

<img width="776" height="410" alt="image" src="https://github.com/user-attachments/assets/19a48caa-86ca-404c-a256-67d9ff0a278e" />


## 7. Model Observations

### Logistic Regression

Logistic Regression achieved 93.47% accuracy and an AUC of 0.9768. It provided a strong and balanced performance across the evaluation metrics.

### Decision Tree

Decision Tree achieved 90.74% accuracy and an AUC of 0.9053. Its performance was lower than Logistic Regression and Random Forest.

### KNN

KNN achieved 91.33% accuracy and an AUC of 0.9546. It showed good precision but comparatively lower recall.

### Gaussian Naive Bayes

Naive Bayes achieved the highest recall of 0.9524, meaning it identified a large proportion of spam emails. However, its precision and overall accuracy were lower than the other models.

### Random Forest

Random Forest achieved the best overall performance with 94.54% accuracy, 0.9896 AUC, 0.9367 precision, 0.9256 recall, 0.9311 F1 Score, and 0.8859 MCC.

## 8. Overall Winner

Random Forest is the overall best-performing model for this classification task.

It achieved the highest values for Accuracy, AUC, Precision, F1 Score, and MCC among the five models.

Although Gaussian Naive Bayes achieved the highest Recall, Random Forest provided the best overall balance across the evaluation metrics.

## 9. Project Files

The repository contains:

- `2026ct05207_ML_Assignment_2.ipynb` - Complete Jupyter/Google Colab notebook
- `requirements.txt` - Required Python libraries
- `test_data.csv` - Test dataset used for model evaluation
- `model/` - Python files for the five implemented classification models

## 10. GitHub Repository

GitHub repository link:

[GitHub Repository](https://github.com/2026ct05207-web/2026ct05207_ML_Assignment_2)

## 11. Graphs

The notebook contains graphs showing the comparison of all five classification models across the evaluation metrics.
