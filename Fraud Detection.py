#Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

#Load the Dataset
df = pd.read_csv("creditcard.csv")

print("Dataset Shape:", df.shape)
print(df.head())

#Data Integrity Checks
print("\nMissing Values:\n", df.isnull().sum())

print("\nClass Distribution:")
print(df['Class'].value_counts())

#Feature Engineering
scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])

X = df.drop(['Class', 'Amount'], axis=1)
y = df['Class']

#Train–Test Split (Stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

#Anomaly Detection (Isolation Forest)
iso = IsolationForest(contamination=0.001, random_state=42)
df['anomaly'] = iso.fit_predict(X)

print("\nAnomaly Detection Results:")
print(df['anomaly'].value_counts())

#Logistic Regression Model
lr = LogisticRegression(max_iter=1000, class_weight='balanced')
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

print("\nLogistic Regression Report:")
print(classification_report(y_test, y_pred_lr))

#Decision Tree Model
dt = DecisionTreeClassifier(max_depth=6, class_weight='balanced', random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

print("\nDecision Tree Report:")
print(classification_report(y_test, y_pred_dt))

#Model Evaluation (ROC–AUC)
print("ROC-AUC (Logistic Regression):",
      roc_auc_score(y_test, lr.predict_proba(X_test)[:,1]))

print("ROC-AUC (Decision Tree):",
      roc_auc_score(y_test, dt.predict_proba(X_test)[:,1]))

#Confusion Matrix Visualization
plt.figure()
plt.matshow(confusion_matrix(y_test, y_pred_lr))
plt.title("Confusion Matrix – Logistic Regression")
plt.colorbar()
plt.show()

#Real-Time Fraud Detection (Simulation)
def real_time_fraud_detection(transaction_row):
    """
    transaction_row: pandas DataFrame with single transaction
    """
    transaction_row['Amount_scaled'] = scaler.transform(
        transaction_row[['Amount']]
    )
    transaction_row = transaction_row.drop('Amount', axis=1)
    
    prediction = lr.predict(transaction_row)
    return "Fraud Detected" if prediction[0] == 1 else "Transaction Safe"

#Scalability Design (Conceptual)
print("Scalability Strategies:\n - Apache Kafka for transaction streaming\n- Spark / Flink for real\n-time processing- REST APIs for model serving\n- Horizontal scaling using cloud platforms\n- Batch + Stream hybrid architecture")