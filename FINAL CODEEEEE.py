"""
============================================================
  ENDOMETRIOSIS RISK ANALYSIS USING DATA SCIENCE TECHNIQUES
  Student : Rimjhim  |  Roll No : 25SCS1003003074
  Guide   : Ms. Ishu K. Chaudhary  |  IILM University
============================================================
"""

# ─────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc
)

import joblib

# ─────────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────────
sns.set_theme(style="darkgrid", font_scale=1.1)

RISK_MAP = {0: "Low Risk", 1: "Moderate Risk", 2: "High Risk"}
RISK_CLR = {"Low Risk": "#4ECDC4", "Moderate Risk": "#FFE66D", "High Risk": "#FF6B6B"}
PALETTE  = ["#4ECDC4", "#FFE66D", "#FF6B6B"]

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
DATASET_PATH = r"C:\Users\Lenovo\Desktop\datascience project\cleaned_endometriosis_dataset.csv"

df = pd.read_csv(DATASET_PATH)
df.drop_duplicates(inplace=True)

# ═══════════════════════════════════════════════
# SECTION 1 : DATA COLLECTION
# ═══════════════════════════════════════════════
print("\n" + "="*60)
print("  SECTION 1 : DATA COLLECTION")
print("="*60)

print(f"\nDataset loaded: {df.shape[0]} rows x {df.shape[1]} columns")
print("\n-- Column info --")
print(df.dtypes)
print("\n-- First 5 rows --")
print(df.head())
print("\n-- Basic statistics --")
print(df.describe().round(2))

# ═══════════════════════════════════════════════
# SECTION 2 : DATA CLEANING & FEATURE ENGINEERING
# ═══════════════════════════════════════════════
print("\n" + "="*60)
print("  SECTION 2 : DATA CLEANING & FEATURE ENGINEERING")
print("="*60)

print("\nMissing Values:")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "  No missing values found")

label_remap = {v: i for i, v in enumerate(sorted(df["Endometriosis_Risk"].unique()))}
df["Risk_Label"] = df["Endometriosis_Risk"].map(label_remap)
CLASS_NAMES = [RISK_MAP[k] for k in sorted(label_remap.values())]

print(f"\n-- Target distribution --")
print(df["Endometriosis_Risk"].value_counts().rename(index=RISK_MAP))
print(f"\nClass names: {CLASS_NAMES}")

CONTINUOUS = ["Age", "BMI", "Height_cm", "Weight_kg", "Pelvic_Pain_Score", "Age_Menarche"]
print("\n-- Outlier capping (IQR x1.5) --")
for col in CONTINUOUS:
    if col not in df.columns:
        continue
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    lo, hi = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    n = ((df[col] < lo) | (df[col] > hi)).sum()
    df[col] = df[col].clip(lo, hi)
    print(f"  {col:<25} capped {n} values")

def bmi_cat(b):
    if b < 18.5: return 0
    elif b < 25: return 1
    elif b < 30: return 2
    else: return 3

def pain_cat(p):
    if p <= 3: return 0
    elif p <= 6: return 1
    else: return 2

df["BMI_Cat"]   = df["BMI"].apply(bmi_cat)
df["Pain_Cat"]  = df["Pelvic_Pain_Score"].apply(pain_cat)
df["Age_Group"] = pd.cut(df["Age"], [0,19,29,39,55], labels=[0,1,2,3]).astype(int)
print("  Created: BMI_Cat, Pain_Cat, Age_Group")

FEATURES = [
    "Age","BMI","Pelvic_Pain_Score","Family_History_Endometriosis",
    "Family_History_Gynecological","Smoking","Menstrual_Regularity_Code",
    "Alcohol_Code","Activity_Code","Stress_Code","Age_Menarche","Parity",
    "BMI_Cat","Pain_Cat","Age_Group"
]

X = df[FEATURES]
y = df["Risk_Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print("StandardScaler applied")

# ═══════════════════════════════════════════════
# SECTION 3 : VISUALIZATION
# ═══════════════════════════════════════════════
print("\n" + "="*60)
print("  SECTION 3 : VISUALIZATION")
print("="*60)

risk_labels_series = df["Endometriosis_Risk"].map(RISK_MAP)

# Chart 1: Risk class distribution
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Risk Class Distribution", fontsize=16, fontweight="bold")
counts = risk_labels_series.value_counts().reindex(list(RISK_MAP.values()), fill_value=0)
clrs   = [RISK_CLR[c] for c in counts.index]
axes[0].pie(counts, labels=counts.index, autopct="%1.1f%%", colors=clrs,
            startangle=140, wedgeprops={"edgecolor": "white", "linewidth": 2})
axes[0].set_title("Proportional View")
bars = axes[1].bar(counts.index, counts.values, color=clrs, edgecolor="white", linewidth=1.5)
for bar, val in zip(bars, counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                 str(val), ha="center", va="bottom", fontsize=11)
axes[1].set_ylabel("Number of Patients")
axes[1].set_title("Count View")
plt.tight_layout()
plt.show()

# Chart 2: Pelvic Pain Score
fig, ax = plt.subplots(figsize=(10, 5))
for label, grp in df.groupby("Endometriosis_Risk"):
    idx = list(sorted(df["Endometriosis_Risk"].unique())).index(label)
    ax.hist(grp["Pelvic_Pain_Score"], bins=12, alpha=0.7,
            label=RISK_MAP[label], color=PALETTE[idx], edgecolor="white")
ax.set_xlabel("Pelvic Pain Score (0-10)")
ax.set_ylabel("Count")
ax.set_title("Pelvic Pain Score Distribution by Risk Level", fontsize=14)
ax.legend()
plt.tight_layout()
plt.show()

# Chart 3: BMI distribution
fig, ax = plt.subplots(figsize=(10, 5))
for label, grp in df.groupby("Endometriosis_Risk"):
    idx = list(sorted(df["Endometriosis_Risk"].unique())).index(label)
    ax.hist(grp["BMI"], bins=15, alpha=0.7,
            label=RISK_MAP[label], color=PALETTE[idx], edgecolor="white")
ax.set_xlabel("BMI")
ax.set_ylabel("Count")
ax.set_title("BMI Distribution by Risk Level", fontsize=14)
ax.legend()
plt.tight_layout()
plt.show()

# Chart 4: Correlation heatmap
fig, ax = plt.subplots(figsize=(13, 9))
corr = df[FEATURES + ["Risk_Label"]].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.5, annot_kws={"size": 7}, ax=ax)
ax.set_title("Feature Correlation Heatmap", fontsize=15, pad=12)
plt.tight_layout()
plt.show()

# Chart 5: Box plots
KEY_FEATS = ["Age", "BMI", "Pelvic_Pain_Score", "Stress_Code", "Age_Menarche", "Parity"]
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()
fig.suptitle("Key Features vs Risk Level", fontsize=15, fontweight="bold")
for i, feat in enumerate(KEY_FEATS):
    data_groups = [df[df["Endometriosis_Risk"] == lbl][feat].values
                   for lbl in sorted(df["Endometriosis_Risk"].unique())]
    bp = axes[i].boxplot(data_groups, patch_artist=True,
                         medianprops={"color": "black", "linewidth": 2})
    for patch, c in zip(bp["boxes"], PALETTE[:len(data_groups)]):
        patch.set_facecolor(c)
        patch.set_alpha(0.8)
    axes[i].set_xticklabels(CLASS_NAMES, fontsize=9)
    axes[i].set_title(feat, fontsize=11)
    axes[i].set_ylabel("Value")
plt.tight_layout()
plt.show()

# Chart 6: Lifestyle flags
BINARY_FEATS = {
    "Smoking": "Smoker vs Non-smoker",
    "Alcohol_Code": "Alcohol Use",
    "Family_History_Endometriosis": "Family History (Endo.)",
    "Menstrual_Regularity_Code": "Irregular Periods"
}
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.suptitle("Lifestyle & Clinical Flags by Risk Level", fontsize=14, fontweight="bold")
for ax, (feat, title) in zip(axes, BINARY_FEATS.items()):
    grp = df.groupby(["Endometriosis_Risk", feat]).size().unstack(fill_value=0)
    grp.index = [RISK_MAP[i] for i in grp.index]
    grp.plot(kind="bar", ax=ax, color=["#4ECDC4","#FF6B6B"], edgecolor="white")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(["No (0)", "Yes (1)"], fontsize=8)
plt.tight_layout()
plt.show()

print("  All 6 visualization charts shown")

# ═══════════════════════════════════════════════
# SECTION 4 : MODELLING
# ═══════════════════════════════════════════════
print("\n" + "="*60)
print("  SECTION 4 : MODELLING")
print("="*60)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree"      : DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest"      : RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    "KNN"                : KNeighborsClassifier(n_neighbors=7, weights="distance"),
}

results  = {}
trained  = {}
best_model = None
best_acc   = 0

print(f"\n{'Model':<22} {'Accuracy':>10} {'Precision':>11} {'Recall':>9} {'F1':>8}")
print("-"*65)

for name, model in models.items():
    Xtr = X_train_sc if name in ("Logistic Regression", "KNN") else X_train
    Xte = X_test_sc  if name in ("Logistic Regression", "KNN") else X_test

    model.fit(Xtr, y_train)
    pred = model.predict(Xte)
    acc  = accuracy_score(y_test, pred)

    rpt = classification_report(y_test, pred, target_names=CLASS_NAMES,
                                 output_dict=True, zero_division=0)
    results[name] = {
        "accuracy" : acc,
        "precision": rpt["weighted avg"]["precision"],
        "recall"   : rpt["weighted avg"]["recall"],
        "f1"       : rpt["weighted avg"]["f1-score"],
        "y_pred"   : pred
    }
    trained[name] = model

    print(f"{name:<22} {acc*100:>9.1f}%  "
          f"{rpt['weighted avg']['precision']:>10.2f}  "
          f"{rpt['weighted avg']['recall']:>8.2f}  "
          f"{rpt['weighted avg']['f1-score']:>7.2f}")

    if acc > best_acc:
        best_acc   = acc
        best_model = model

print("-"*65)
best_name = max(results, key=lambda k: results[k]["accuracy"])
print(f"\n  Best model: {best_name}  ({best_acc*100:.1f}% accuracy)")

# Detailed reports
print("\n-- Detailed Classification Reports --")
for name, res in results.items():
    print(f"\n  [{name}]")
    print(classification_report(y_test, res["y_pred"],
                                 target_names=CLASS_NAMES, zero_division=0))

# Confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("Confusion Matrices - All Models", fontsize=16, fontweight="bold")
axes = axes.flatten()
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res["y_pred"])
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontsize=12)
plt.tight_layout()
plt.show()

# Accuracy comparison
fig, ax = plt.subplots(figsize=(10, 5))
names_list  = list(results.keys())
accs        = [results[n]["accuracy"]*100 for n in names_list]
bar_colors  = ["#FF6B6B" if n == best_name else "#4ECDC4" for n in names_list]
bars = ax.bar(names_list, accs, color=bar_colors, edgecolor="white", linewidth=1.5, width=0.5)
for bar, val in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f"{val:.1f}%", ha="center", va="bottom", fontsize=11)
ax.set_ylim(0, 108)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Model Accuracy Comparison", fontsize=14)
ax.tick_params(axis="x", rotation=10)
ax.legend(handles=[mpatches.Patch(color="#FF6B6B", label="Best Model"),
                   mpatches.Patch(color="#4ECDC4", label="Other Models")])
plt.tight_layout()
plt.show()

# ROC curves
fig, ax = plt.subplots(figsize=(9, 7))
ax.plot([0,1],[0,1], "k--", lw=1, label="Random Classifier")
line_styles = ["-","--","-.",":"]
for (name, model), ls in zip(trained.items(), line_styles):
    Xte = X_test_sc if name in ("Logistic Regression","KNN") else X_test.values
    y_score = model.predict_proba(Xte)[:, -1]
    fpr, tpr, _ = roc_curve(y_test, y_score)
    ax.plot(fpr, tpr, ls=ls, lw=2, label=f"{name} (AUC={auc(fpr,tpr):.2f})")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves - All Models", fontsize=14)
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

# Feature importance
rf_model    = trained["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(importances.index, importances.values,
        color=["#FF6B6B" if v > importances.quantile(0.75) else "#4ECDC4"
               for v in importances.values],
        edgecolor="white")
ax.axvline(importances.quantile(0.75), color="orange", linestyle="--",
           linewidth=1.5, label="Top 25% threshold")
ax.set_xlabel("Importance Score")
ax.set_title("Random Forest - Feature Importance", fontsize=14)
ax.legend()
plt.tight_layout()
plt.show()

# Decision tree
dt_model = trained["Decision Tree"]
fig, ax  = plt.subplots(figsize=(18, 8))
plot_tree(dt_model, feature_names=FEATURES, class_names=CLASS_NAMES,
          filled=True, max_depth=3, ax=ax, fontsize=8, impurity=False)
ax.set_title("Decision Tree (depth 3 shown)", fontsize=14)
plt.tight_layout()
plt.show()

# Cross-validation
print("\n-- 5-Fold Cross-Validation Scores --")
print(f"{'Model':<22} {'Mean CV Acc':>13} {'Std':>8}")
print("-"*47)
for name, model in models.items():
    Xall = X_train_sc if name in ("Logistic Regression","KNN") else X_train.values
    cv   = cross_val_score(model, Xall, y_train, cv=5, scoring="accuracy")
    print(f"{name:<22} {cv.mean()*100:>11.1f}%  {cv.std()*100:.1f}%")

# Summary table
print("\n-- Model Performance Summary --")
summary_df = pd.DataFrame({
    "Model"    : list(results.keys()),
    "Accuracy" : [f"{results[n]['accuracy']*100:.1f}%" for n in results],
    "Precision": [f"{results[n]['precision']:.2f}"     for n in results],
    "Recall"   : [f"{results[n]['recall']:.2f}"        for n in results],
    "F1-Score" : [f"{results[n]['f1']:.2f}"            for n in results],
})
print(summary_df.to_string(index=False))

# Save model
joblib.dump(best_model, "model.pkl")
joblib.dump(scaler,     "scaler.pkl")
joblib.dump(FEATURES,   "features.pkl")
print("\nModel, scaler, features saved successfully!")

# ═══════════════════════════════════════════════
# SECTION 5 : DEMO PREDICTION WITH SUGGESTIONS
# ═══════════════════════════════════════════════
print("\n" + "="*60)
print("  SECTION 5 : DEMO PREDICTION")
print("="*60)

SUGGESTIONS = {
    "Moderate Risk": [
        "  Adopt an anti-inflammatory diet (omega-3 rich foods, reduce processed foods).",
        "  Engage in regular light exercise (yoga, walking) to improve pelvic circulation.",
        "  Track your menstrual cycle and pain levels using a period-tracking app.",
        "  Practice stress-reduction techniques such as meditation or breathing exercises.",
        "  Schedule a consultation with a gynaecologist if symptoms persist > 3 months.",
    ],
    "High Risk": [
        "  Seek a gynaecologist appointment as soon as possible.",
        "  Follow a strict anti-inflammatory diet; avoid red meat, caffeine, and alcohol.",
        "  Do low-impact exercises (swimming, yoga) - avoid high-intensity workouts.",
        "  Prioritise mental health; consider counselling for chronic pain management.",
        "  Keep a detailed symptom diary to share with your doctor.",
        "  Discuss potential hormonal therapies or pain management options with your doctor.",
        "  Inform first-degree female relatives to get screened (strong hereditary component).",
    ],
    "Low Risk": [
        "  Maintain a balanced, healthy diet and active lifestyle.",
        "  Continue regular annual gynaecological check-ups.",
        "  Track your cycle for any changes in pain or flow.",
        "  Manage stress proactively through exercise and good sleep hygiene.",
    ],
}

def predict_patient(data, label="Patient"):
    data["BMI_Cat"]   = bmi_cat(data["BMI"])
    data["Pain_Cat"]  = pain_cat(data["Pelvic_Pain_Score"])
    age = data["Age"]
    data["Age_Group"] = 0 if age <= 19 else 1 if age <= 29 else 2 if age <= 39 else 3

    row   = pd.DataFrame([data])[FEATURES]
    proba = rf_model.predict_proba(row)[0]
    pred  = rf_model.predict(row)[0]
    risk  = CLASS_NAMES[pred]
    conf  = proba[pred] * 100

    print(f"\n" + "-"*55)
    print(f"  {label}")
    print("-"*55)
    print(f"  Predicted Risk Level  : {risk}")
    print(f"  Confidence Score      : {conf:.1f}%")
    print(f"  All Class Probabilities:")
    for i, cls in enumerate(CLASS_NAMES):
        print(f"    {cls:<20} : {proba[i]*100:.1f}%")
    print(f"\n  Personalised Suggestions:")
    for tip in SUGGESTIONS.get(risk, []):
        print(f"   {tip}")

    return risk, list(proba * 100)

# Run predictions for all 3 patients
r1, p1 = predict_patient({
    "Age": 28, "BMI": 19.5, "Height_cm": 162, "Weight_kg": 51,
    "Pelvic_Pain_Score": 9, "Family_History_Endometriosis": 1,
    "Family_History_Gynecological": 1, "Smoking": 0,
    "Menstrual_Regularity_Code": 1, "Alcohol_Code": 0,
    "Activity_Code": 0, "Stress_Code": 2, "Age_Menarche": 11.5, "Parity": 0
}, label="Patient A - Likely High Risk")

r2, p2 = predict_patient({
    "Age": 33, "BMI": 23.0, "Height_cm": 165, "Weight_kg": 62,
    "Pelvic_Pain_Score": 5, "Family_History_Endometriosis": 0,
    "Family_History_Gynecological": 1, "Smoking": 0,
    "Menstrual_Regularity_Code": 1, "Alcohol_Code": 1,
    "Activity_Code": 1, "Stress_Code": 1, "Age_Menarche": 13.0, "Parity": 1
}, label="Patient B - Likely Moderate Risk")

r3, p3 = predict_patient({
    "Age": 25, "BMI": 22.0, "Height_cm": 163, "Weight_kg": 58,
    "Pelvic_Pain_Score": 1, "Family_History_Endometriosis": 0,
    "Family_History_Gynecological": 0, "Smoking": 0,
    "Menstrual_Regularity_Code": 0, "Alcohol_Code": 0,
    "Activity_Code": 2, "Stress_Code": 0, "Age_Menarche": 14.0, "Parity": 0
}, label="Patient C - Likely Low Risk")

# Prediction chart
all_patients = [
    ("Patient A", r1, p1),
    ("Patient B", r2, p2),
    ("Patient C", r3, p3),
]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Risk Predictions - Sample Patients", fontsize=15, fontweight="bold")
for ax, (label, risk, probas) in zip(axes, all_patients):
    clrs_p = [RISK_CLR[c] for c in CLASS_NAMES]
    bars_p = ax.bar(CLASS_NAMES, probas, color=clrs_p, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars_p, probas):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.0f}%", ha="center", va="bottom", fontsize=11)
    ax.set_ylim(0, 115)
    ax.set_title(f"{label}\nPredicted: {risk}", fontsize=11)
    ax.set_ylabel("Probability (%)")
    ax.tick_params(axis="x", rotation=15)
    pred_idx = CLASS_NAMES.index(risk)
    bars_p[pred_idx].set_edgecolor("black")
    bars_p[pred_idx].set_linewidth(3)
plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("  ALL DONE")
print("="*60)
