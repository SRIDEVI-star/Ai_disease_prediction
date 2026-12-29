
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import cross_val_score

import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- PATHS ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, 'dataset', 'Training.csv')
TEST_PATH  = os.path.join(BASE_DIR, 'dataset', 'Testing.csv')

print("Loading datasets...\n")

train_df = pd.read_csv(TRAIN_PATH)
test_df  = pd.read_csv(TEST_PATH)

# ---------------- CLEANING ----------------
train_df.dropna(axis=1, how='all', inplace=True)
train_df.dropna(inplace=True)

test_df.dropna(axis=1, how='all', inplace=True)
test_df.dropna(inplace=True)

# ---------------- SPLIT ----------------
X_train = train_df.drop('prognosis', axis=1)
y_train = train_df['prognosis']

X_test = test_df.drop('prognosis', axis=1)
y_test = test_df['prognosis']

# ---------------- ENCODING ----------------
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc  = le.transform(y_test)

# ---------------- FUNCTION ----------------
def evaluate_model(name, model):
    print(f"\n===== {name} =====")

    model.fit(X_train, y_train_enc)
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test_enc, y_pred)
    prec = precision_score(y_test_enc, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_test_enc, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(y_test_enc, y_pred, average='weighted', zero_division=0)

    cv   = cross_val_score(model, X_train, y_train_enc, cv=5, scoring='accuracy').mean()

    print(f"Accuracy  : {round(acc*100,2)}%")
    print(f"Precision : {round(prec*100,2)}%")
    print(f"Recall    : {round(rec*100,2)}%")
    print(f"F1 Score  : {round(f1*100,2)}%")
    print(f"CV Score  : {round(cv*100,2)}%")

    return model, y_pred


# ---------------- MODELS ----------------
nb = GaussianNB()
dt = DecisionTreeClassifier(random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)

# Evaluate each model
nb_model, nb_pred = evaluate_model("Naive Bayes", nb)
dt_model, dt_pred = evaluate_model("Decision Tree", dt)
rf_model, rf_pred = evaluate_model("Random Forest", rf)

# ---------------- VOTING CLASSIFIER ----------------
voting = VotingClassifier(
    estimators=[('nb', nb), ('dt', dt), ('rf', rf)],
    voting='soft'
)

vc_model, vc_pred = evaluate_model("Voting Classifier", voting)

# ---------------- CONFUSION MATRIX ----------------
print("\n===== Confusion Matrix (Voting Classifier) =====")

cm = confusion_matrix(y_test_enc, vc_pred)

# Plot heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(
    cm,
    cmap='Blues',
    xticklabels=le.classes_,
    yticklabels=le.classes_
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Voting Classifier")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()

# ---------------- PER CLASS ACCURACY ----------------
print("\nPer-class Accuracy:")

per_class_acc = cm.diagonal() / cm.sum(axis=1)

for disease, acc in zip(le.classes_, per_class_acc):
    print(f"{disease}: {round(acc*100,2)}%")

print("\nDone!")