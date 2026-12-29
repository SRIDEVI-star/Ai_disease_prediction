"""
Run this ONCE before starting the Flask app:
    python train.py

Trains models and saves:
- Models (.pkl)
- Evaluation metrics (stats.json)
- Confusion matrix heatmap (PNG)
"""

import os, pickle, json
import pandas as pd
import numpy as np

from sklearn.naive_bayes       import GaussianNB
from sklearn.tree              import DecisionTreeClassifier
from sklearn.ensemble          import RandomForestClassifier, VotingClassifier
from sklearn.model_selection   import train_test_split, cross_val_score
from sklearn.preprocessing     import LabelEncoder
from sklearn.metrics           import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# Paths
# -------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, 'dataset', 'Training.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

# -------------------------------
# Load Dataset
# -------------------------------
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
df.dropna(axis=1, how='all', inplace=True)
df.dropna(inplace=True)

X = df.drop('prognosis', axis=1)
y = df['prognosis']
symptom_columns = list(X.columns)

# Encode labels
le = LabelEncoder()
y_enc = le.fit_transform(y)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42
)

# -------------------------------
# Evaluation Function
# -------------------------------
def evaluate_model(name, model):
    y_pred = model.predict(X_test)

    acc  = round(accuracy_score(y_test, y_pred) * 100, 2)
    prec = round(precision_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2)
    rec  = round(recall_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2)
    f1   = round(f1_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2)

    cv = round(cross_val_score(model, X, y_enc, cv=5, scoring='accuracy').mean() * 100, 2)

    print(f"\n{name} Evaluation:")
    print(f"  Accuracy : {acc}%")
    print(f"  Precision: {prec}%")
    print(f"  Recall   : {rec}%")
    print(f"  F1 Score : {f1}%")
    print(f"  CV Score : {cv}%")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    return {
        'name': name,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'cv_accuracy': cv
    }

# -------------------------------
# Train Models
# -------------------------------
print("\nTraining Naive Bayes...")
nb = GaussianNB()
nb.fit(X_train, y_train)

print("Training Decision Tree...")
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

print("Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

print("Training Voting Classifier...")
voting = VotingClassifier(
    estimators=[('nb', nb), ('dt', dt), ('rf', rf)],
    voting='soft'
)
voting.fit(X_train, y_train)

# -------------------------------
# Evaluate Models
# -------------------------------
nb_metrics = evaluate_model("Naive Bayes", nb)
dt_metrics = evaluate_model("Decision Tree", dt)
rf_metrics = evaluate_model("Random Forest", rf)
vc_metrics = evaluate_model("Voting Classifier", voting)

# -------------------------------
# Confusion Matrix (Voting Model)
# -------------------------------
print("\nGenerating Confusion Matrix...")

y_pred_vc = voting.predict(X_test)
cm = confusion_matrix(y_test, y_pred_vc)

print("\nConfusion Matrix:")
print(cm)

# Class labels
class_names = list(le.inverse_transform(range(len(le.classes_))))

# -------------------------------
# Heatmap Visualization
# -------------------------------
plt.figure(figsize=(12, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Voting Classifier")

heatmap_path = os.path.join(MODELS_DIR, "confusion_matrix.png")
plt.savefig(heatmap_path)
plt.close()

print(f"Confusion matrix heatmap saved at: {heatmap_path}")

# -------------------------------
# Per-Class Accuracy
# -------------------------------
per_class_acc = cm.diagonal() / cm.sum(axis=1)

# -------------------------------
# Save Stats
# -------------------------------
stats = {
    'models': [
        nb_metrics,
        dt_metrics,
        rf_metrics,
        vc_metrics
    ],
    'confusion_matrix': cm.tolist(),
    'per_class': [
        {'disease': name, 'accuracy': round(float(acc)*100, 1)}
        for name, acc in zip(class_names, per_class_acc)
    ]
}

with open(os.path.join(MODELS_DIR, 'stats.json'), 'w') as f:
    json.dump(stats, f, indent=4)

# -------------------------------
# Save Models
# -------------------------------
def save(obj, name):
    with open(os.path.join(MODELS_DIR, name), 'wb') as f:
        pickle.dump(obj, f)
    print(f"Saved {name}")

print("\nSaving models...")
save(nb,              'naive_bayes.pkl')
save(dt,              'decision_tree.pkl')
save(rf,              'random_forest.pkl')
save(voting,          'voting_classifier.pkl')
save(le,              'label_encoder.pkl')
save(symptom_columns, 'symptom_columns.pkl')

print("\nDone! Run: python app.py")