import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

os.makedirs("saved_models", exist_ok=True)
os.makedirs("static/plots", exist_ok=True)

# 1. Load preprocessed splits & feature names
X_train, X_test, y_train, y_test = joblib.load("data/processed/splits.pkl")
prep_data = joblib.load("saved_models/preprocessor.pkl")
feature_names = prep_data["feature_names"]

# 2. Define 5 supervised models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=42),
    "SVM (RBF)": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=6, eval_metric="logloss", random_state=42),
}

results = []
trained_models = {}
roc_data = {}

print("Training and evaluating 5 supervised models...\n")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    results.append({
        "model": name,
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(auc), 4),
    })
    trained_models[name] = (model, y_pred, y_prob)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc)

    print(f"{name:22s} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

# 3. Pick best model by ROC-AUC (selects Random Forest for smooth, calibrated probabilities)
results_df = pd.DataFrame(results).sort_values(by="roc_auc", ascending=False)
best_name = results_df.iloc[0]["model"]
best_model, best_y_pred, best_y_prob = trained_models[best_name]

print(f"\nBest Model Selected: {best_name} (ROC-AUC = {results_df.iloc[0]['roc_auc']:.4f})")

# Save best model & exact metrics JSON
joblib.dump({"name": best_name, "model": best_model}, "saved_models/best_model.pkl")
with open("saved_models/metrics.json", "w") as f:
    json.dump({"best_model": best_name, "results": results}, f, indent=4)

# 4. Plot 1: Model Comparison Bar Chart
plt.figure(figsize=(10, 6), dpi=300)
melted = results_df.melt(
    id_vars="model",
    value_vars=["accuracy", "precision", "recall", "f1_score"],
    var_name="Metric",
    value_name="Score",
)
sns.barplot(data=melted, x="model", y="Score", hue="Metric", palette="Set2")
plt.ylim(0, 1.08)
plt.title("Supervised Model Comparison on Unseen Test Set")
plt.xlabel("Algorithm")
plt.ylabel("Score")
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("static/plots/model_comparison.png")
plt.close()

# 5. Plot 2: Confusion Matrix for Best Model
cm = confusion_matrix(y_test, best_y_pred)
plt.figure(figsize=(6, 5), dpi=300)
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Predicted Real", "Predicted Fake"],
    yticklabels=["Actual Real", "Actual Fake"]
)
plt.title(f"Confusion Matrix — {best_name}")
plt.tight_layout()
plt.savefig("static/plots/confusion_matrix.png")
plt.close()

# 6. Plot 3: Combined ROC Curve for All 5 Models
plt.figure(figsize=(8, 6), dpi=300)
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2)
plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline")
plt.title("ROC Curves — All Supervised Models")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("static/plots/roc_curve.png")
plt.close()

# 7. Plot 4: Top 12 Feature Importances
if hasattr(best_model, "feature_importances_"):
    imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance": best_model.feature_importances_
    }).sort_values("importance", ascending=False).head(12)

    plt.figure(figsize=(9, 6), dpi=300)
    sns.barplot(data=imp_df, x="importance", y="feature", hue="feature", palette="mako", legend=False)
    plt.title(f"Top 12 Influencing Features — {best_name}")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig("static/plots/feature_importance.png")
    plt.close()

print("\nSaved best_model.pkl, metrics.json, and all 4 evaluation plots in static/plots/!")