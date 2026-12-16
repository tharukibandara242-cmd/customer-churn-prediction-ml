# Customer Churn Prediction Using Machine Learning

## Project Overview

This project focuses on predicting customer churn using machine learning techniques. The main objective is to identify customers who are likely to leave a service and compare the predictive performance of two machine learning models: **XGBoost Classifier** and **Multilayer Perceptron (MLP)**.

The models were developed with hyperparameter optimization to improve predictive performance.

## Dataset Description

The Customer Churn Dataset contains **64,374 customer records** with 12 columns.

The dataset includes:
- Age
- Gender
- Tenure
- Usage Frequency
- Support Calls
- Payment Delay
- Subscription Type
- Contract Length
- Total Spend
- Last Interaction
- CustomerID
- Churn (Target Variable)

Target variable:
- 0 – Retained customers
- 1 – Churned customers

## Project Workflow

1. Data Loading and Exploration
2. Data Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Scaling
5. Train-Test Split (80:20)
6. Model Development
7. Hyperparameter Optimization
8. Model Evaluation and Comparison

## Machine Learning Models

### 1. XGBoost Classifier

- Hyperparameter optimization using RandomizedSearchCV.
- 25 candidate parameter combinations.
- 5-fold cross-validation.
- F1-score used as the optimization metric.

### 2. Multilayer Perceptron (MLP)

- Feed-forward neural network developed using Keras.
- Hyperparameter tuning using Keras Tuner RandomSearch.
- Early stopping to reduce overfitting.
- Model training with validation monitoring.

## Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| XGBoost | 0.9996 | 0.9995 | 0.9997 | 0.9996 |
| MLP | 0.9898 | 0.9886 | 0.9900 | 0.9893 |

**Best Performing Model:** XGBoost Classifier

XGBoost achieved the highest performance across all four evaluation metrics.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Keras Tuner
- Jupyter Notebook / Google Colab

## Repository Contents

- `Customer_Churn_Prediction.ipynb` – Machine learning implementation.
- `customer_churn_dataset.csv` – Dataset used for model development.
- `Project_Report.pdf` – Detailed project report.

## Conclusion

Both machine learning models demonstrated strong predictive performance. However, XGBoost outperformed the MLP model in accuracy, precision, recall, and F1-score.

This project demonstrates the application of machine learning, neural networks, hyperparameter optimization, and model evaluation techniques for customer churn prediction.

## Author

**Tharuki Bandara**

Statistics Undergraduate 

GitHub: [@buddhi20010406](https://github.com/tharukibandara242-cmd)
