# Credit Card Fraud Detection Using Machine Learning

## Project Overview

This project uses Machine Learning to detect fraudulent credit card transactions based on transaction details, customer information, spending patterns, and risk factors.

The trained model is integrated with FastAPI to provide real-time fraud predictions through a REST API.

## Project Objectives

- Identify fraudulent credit card transactions.
- Perform data cleaning and preprocessing.
- Implement multiple classification algorithms.
- Improve prediction performance using ensemble learning.
- Deploy the trained model using FastAPI.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- FastAPI
- Uvicorn
- Jupyter Notebook

## Machine Learning Algorithms

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Voting Classifier (Ensemble Learning)

## Data Preprocessing

- Duplicate removal
- Missing value handling
- SimpleImputer
- StandardScaler
- OneHotEncoder
- ColumnTransformer
- Train-test split
- Machine Learning Pipeline

## Project Workflow

1. Dataset collection
2. Exploratory Data Analysis (EDA)
3. Data cleaning
4. Feature preprocessing
5. Model training
6. Ensemble learning
7. Model evaluation
8. Model serialization using Joblib
9. FastAPI integration
10. Prediction through Swagger UI

## Model Evaluation

The classification model is evaluated using:

- Accuracy Score
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report

## Project Structure

```text
credit-card-fraud-detection/
│
├── fraud_detection.ipynb
├── dataset.csv
├── fraud_model.pkl
├── columns.pkl
├── app.py
├── requirements.txt
└── README.md
```

## Installation

Install the required Python libraries:

```bash
python -m pip install -r requirements.txt
```

## Run the FastAPI Application

```bash
python -m uvicorn app:app --reload
```

Open Swagger UI in your browser:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Check API status |
| GET | /features | Display required input features |
| POST | /predict | Predict transaction fraud |

## Prediction Results

- 0 - Legitimate Transaction
- 1 - Fraudulent Transaction

## Real-World Applications

- Banking fraud detection
- Online payment security
- Financial risk management
- E-commerce transaction monitoring
- Credit card transaction analysis

## Future Improvements

- Handle class imbalance using SMOTE or class weights.
- Implement hyperparameter tuning.
- Evaluate models using ROC-AUC and PR-AUC.
- Integrate real-time transaction monitoring.
- Deploy the API on a cloud platform.

## Conclusion

This project demonstrates an end-to-end Machine Learning
classification workflow using ensemble learning, preprocessing
pipelines, model evaluation, and FastAPI integration.

## Author

Nikhil Thalari

Aspiring AI/ML Engineer
