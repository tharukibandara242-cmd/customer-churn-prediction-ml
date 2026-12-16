# Customer Churn Prediction Using Machine Learning

## Project Overview

Customer churn occurs when customers stop using a company's products or services. Predicting customer churn helps businesses identify customers who are likely to leave and develop effective customer retention strategies.

This project develops and compares two machine learning models:

- **XGBoost Classifier**
- **Multilayer Perceptron (MLP)**

Hyperparameter optimization is performed to improve model performance and identify the most effective model for customer churn prediction.

## Dataset Description

The Customer Churn Dataset contains **64,374 customer records** and 12 columns.

### Features

| Feature | Description |
|---|---|
| CustomerID | Unique customer identifier |
| Age | Customer age |
| Gender | Customer gender |
| Tenure | Duration of customer relationship |
| Usage Frequency | Frequency of service usage |
| Support Calls | Number of customer support calls |
| Payment Delay | Payment delay information |
| Subscription Type | Customer subscription category |
| Contract Length | Contract duration |
| Total Spend | Total customer spending |
| Last Interaction | Time since last interaction |
| Churn | Target variable (0 = Retained, 1 = Churned) |

**Dataset Summary:**
- Total records: 64,374
- Total features: 12
- Retained customers: 33,881
- Churned customers: 30,493
- Missing values: None

## Technologies and Libraries

The project uses Python and the following libraries:

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Keras Tuner

## Project Workflow

### 1. Data Preprocessing

The following preprocessing steps were performed:

- Removed the CustomerID column.
- Encoded categorical variables using Pandas `factorize()`.
- Split the dataset into training (80%) and testing (20%) sets.
- Used `random_state=123` for reproducibility.
- Applied StandardScaler to standardize numerical features.

Final dataset split:
- Training records: 51,499
- Testing records: 12,875
  
### Correlation Matrix
![Correlation Matrix](./images/correlation_matrix.png)

### 2. Exploratory Data Analysis (EDA)

Exploratory data analysis was conducted to understand customer characteristics and relationships between numerical features.

Visualizations include:
- Customer churn distribution.
- Correlation matrix of numerical features.

### 3. XGBoost Classifier

An XGBoost Classifier was developed and optimized using `RandomizedSearchCV`.

Hyperparameter optimization included:

- Number of estimators
- Learning rate
- Maximum depth
- Minimum child weight
- Subsample
- Column sampling
- Gamma
- L1 regularization
- L2 regularization

The optimization process evaluated 25 candidate combinations using 5-fold cross-validation and F1-score.

### XGBoost Confusion Matrix
![XGBoost Confusion Matrix](./images/xgboost_confusion_matrix.png)

### 4. Multilayer Perceptron (MLP)

The model architecture and learning rate were optimized using Keras Tuner's RandomSearch.

The following parameters were investigated:
- Number of hidden layers
- Units per layer
- Activation functions
- Dropout rate
- Learning rate

Early stopping was applied with a patience of 5 epochs to reduce unnecessary training.

### MLP Confusion Matrix

![MLP Confusion Matrix](./images/mlp_confusion_matrix.png)

## Model Performance Comparison

The optimized models were evaluated using accuracy, precision, recall, and F1-score.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| XGBoost | 99.96% | 99.95% | 99.97% | 99.96% |
| MLP | 98.98% | 98.86% | 99.00% | 98.93% |

### Results

XGBoost achieved the highest performance across all four evaluation metrics.

Compared with the MLP model, XGBoost demonstrated:
- Higher accuracy.
- Higher precision.
- Higher recall.
- Higher F1-score.

Based on the reported experimental results, XGBoost is the recommended model for this customer churn prediction task.

## Conclusion

This project demonstrates the application of machine learning and deep learning techniques to customer churn prediction.

Two different model architectures, XGBoost and Multilayer Perceptron, were developed and optimized. Based on the reported evaluation results, XGBoost outperformed MLP and achieved an F1-score of 99.96%.

The findings demonstrate the potential of machine learning models to support customer retention strategies and business decision-making.

## Author

**Tharuki Bandara**

Statistics Undergraduate

GitHub: [@tharukibandara242-cmd](https://github.com/tharukibandara242-cmd)

