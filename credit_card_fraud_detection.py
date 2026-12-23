# Generated from: credit_card_fraud_detection.ipynb
# Converted at: 2026-12-23T10:52:01.821Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    RandomizedSearchCV,
    TimeSeriesSplit,
    StratifiedKFold
)

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    VotingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

import joblib
import json

df = pd.read_csv("credit_card_fraud_detection_2026.csv")
df

df.head()

df.shape

df.info()

df.describe()

df.isnull().sum()

df.duplicated().sum()

df = df.drop_duplicates()

df["is_fraud"].isnull().sum()

df = df.drop(columns=[
    "transaction_id",
    "customer_id",
    "card_number",
    "timestamp"
], errors="ignore")

df["is_fraud"].value_counts()

sns.countplot(data=df, x="is_fraud")
plt.title("Fraud vs Legitimate Transactions")
plt.show()

X = df.drop("is_fraud", axis=1)

y = df["is_fraud"]

X

y

y.value_counts()*100


num_cols = X.select_dtypes(include="number").columns


num_cols = X.select_dtypes(exclude="number").columns

num_cols

num_cols

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

preprocessor

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

lr = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

lr

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

print("Accuracy:", accuracy_score(y_test, lr_pred) * 100)

print(classification_report(y_test, lr_pred))

dt = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(
        max_depth=10,
        class_weight="balanced",
        random_state=42
    ))
])

dt

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

print("Accuracy:", accuracy_score(y_test, dt_pred) * 100)

print(classification_report(y_test, dt_pred))

rf = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

rf

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, rf_pred) * 100)

print(classification_report(y_test, rf_pred))

voting = VotingClassifier(
    estimators=[
        ("lr", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )),
        
        ("dt", DecisionTreeClassifier(
            max_depth=10,
            class_weight="balanced",
            random_state=42
        )),
        
        ("rf", RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ],
    voting="soft"
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", voting)
])

model

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

y_pred

print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

print(cm)

y_prob = model.predict_proba(X_test)[:, 1]

print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))

joblib.dump(model, "fraud_model.pkl")

joblib.dump(X.columns.tolist(), "columns.pkl")