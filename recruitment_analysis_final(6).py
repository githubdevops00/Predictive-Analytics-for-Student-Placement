# ============================================================
# Recruitment Analysis (Campus Placement) 
#
# Dataset file required:
#   Placement_Data.csv
#
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import math

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBClassifier

# -----------------------------
# Load dataset
# -----------------------------

# Change the path value to the folder where your dataset is stored.
# Terminate the path value with \\
# Example: c:dir1\\dir2\\dir3\\
path = ".\\"
csv_file = "Placement_Data.csv"
df = pd.read_csv(path+csv_file)

# Clean column names
df.columns = [c.strip() for c in df.columns]

print("\nDataset shape:", df.shape)
print(df.head())

# Convert salary to numeric (NaN for Not Placed is expected)
df["salary"] = pd.to_numeric(df["salary"], errors="coerce")

# -----------------------------
# Feature Engineering 
# -----------------------------
# total_academic_score = average of main scores (can help as a derived feature)
score_cols = ["ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p"]
for c in score_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["avg_score"] = df[score_cols].mean(axis=1)

# target variable
df["placed"] = df["status"].map({"Placed": 1, "Not Placed": 0}).astype(int)

# -----------------------------
# EDA 
# -----------------------------
sns.set(style="darkgrid")

# Missing values: count/% missing per column; decide imputation strategy
missing_count = df.isnull().sum().sort_values(ascending=False)
missing_pct = (df.isnull().mean() * 100).sort_values(ascending=False)

print("\nMissing values report:")
print(pd.DataFrame({"missing_count": missing_count, "missing_pct": missing_pct}))

plt.figure(figsize=(10, 4))
(missing_pct[missing_pct > 0]).plot(kind="bar")
plt.title("Missing Value % by Column")
plt.ylabel("Missing %")
plt.tight_layout()
plt.show()

# Imputation strategy:
# - Salary: keep NaN for regression (we train only on placed), but for EDA we can show distribution for placed.
# - For all other columns: fill missing (if any) using median for numeric / 'Unknown' for categorical.
for col in df.columns:
    if col in ["salary"]:  # keep as is
        continue
    if df[col].dtype == "object":
        df[col] = df[col].fillna("Unknown")
    else:
        df[col] = df[col].fillna(df[col].median())

# Target balance: placement distribution
plt.figure(figsize=(5, 4))
rate = df["placed"].value_counts(normalize=True) * 100
ax = sns.barplot(x=rate.index, y=rate.values)
plt.title("Placement Distribution (Placed vs Not Placed)")
plt.xlabel("placed (0=Not Placed, 1=Placed)")
plt.ylabel("Percentage (%)")
for i, v in enumerate(rate.values):
    ax.text(i, v + 0.5, f"{v:.1f}%", ha="center")
plt.tight_layout()
plt.show()

# Academic score analysis (histograms + boxplots)
for c in score_cols + ["avg_score"]:
    plt.figure(figsize=(7, 4))
    sns.histplot(df[c], bins=25, kde=False)
    plt.title(f"Distribution: {c}")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6, 4))
    sns.boxplot(y=df[c])
    plt.title(f"Boxplot (Outliers): {c}")
    plt.tight_layout()
    plt.show()

# Placement success by gender, specialization, and board
cat_cols_rate = ["gender", "specialisation", "ssc_b", "hsc_b", "hsc_s", "degree_t", "workex"]
cat_cols_rate = [c for c in cat_cols_rate if c in df.columns]

for c in cat_cols_rate:
    temp = df.copy()
    # show top categories (to avoid clutter)
    top = temp[c].value_counts().head(15).index
    temp = temp[temp[c].isin(top)]
    rate_by_cat = temp.groupby(c)["placed"].mean().sort_values(ascending=False)

    plt.figure(figsize=(10, 4))
    sns.barplot(x=rate_by_cat.index, y=rate_by_cat.values)
    plt.title(f"Placement Rate by {c} (Top categories)")
    plt.ylabel("Placement Rate")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()

# Salary analysis for placed students
placed_df = df[df["placed"] == 1].copy()

plt.figure(figsize=(7, 4))
sns.histplot(placed_df["salary"].dropna(), bins=20, kde=False)
plt.title("Salary Distribution (Placed Students)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
sns.boxplot(y=placed_df["salary"])
plt.title("Salary Boxplot (Placed Students)")
plt.tight_layout()
plt.show()

# Correlation heatmap for numeric features
num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
# remove id-like column if present
if "sl_no" in num_cols:
    num_cols.remove("sl_no")

plt.figure(figsize=(10, 7))
sns.heatmap(df[num_cols].corr(), cmap="coolwarm", center=0, annot=False)
plt.title("Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.show()

# Outlier detection in salary and scores (IQR report)
def outlier_iqr(series):
    s = series.dropna()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    return int(((s < low) | (s > high)).sum()), float(low), float(high)

print("\nOutlier checks (IQR method):")
for c in score_cols + ["salary"]:
    count, low, high = outlier_iqr(df[c] if c != "salary" else placed_df["salary"])
    print(f"{c}: outliers={count}, acceptable_range=[{low:.2f}, {high:.2f}]")

# Employability test vs placement
plt.figure(figsize=(7, 4))
sns.boxplot(x="placed", y="etest_p", data=df)
plt.title("Employability Score (etest_p) vs Placement")
plt.xlabel("placed")
plt.ylabel("etest_p")
plt.tight_layout()
plt.show()

# Feature importance using tree-based model (later after training)
# Handle class imbalance (print imbalance ratio)
imbalance_ratio = df["placed"].mean()
print("\nPlaced ratio:", round(float(imbalance_ratio), 3))
if imbalance_ratio < 0.40 or imbalance_ratio > 0.60:
    print("Class imbalance detected. We'll use class_weight='balanced' for some models.")
else:
    print("Class imbalance is not severe.")


# -----------------------------
# Preprocessing for ML
# -----------------------------
# IMPORTANT: Do not use salary for placement prediction (leakage)
drop_cols = ["sl_no", "status", "salary"]  # salary is future info
drop_cols = [c for c in drop_cols if c in df.columns]

X_raw = df.drop(columns=drop_cols + ["placed"], errors="ignore")
y = df["placed"].astype(int)

# Identify categorical columns for encoding
cat_cols = X_raw.select_dtypes(include=["object"]).columns.tolist()

# Low-cardinality vs high-cardinality categoricals
low_card = []
high_card = []
for c in cat_cols:
    nuniq = X_raw[c].nunique(dropna=True)
    if nuniq <= 10:
        low_card.append(c)
    else:
        high_card.append(c)

# Frequency encoding for high-cardinality columns (rare in this dataset, but included as requested)
freq_maps = {}
for c in high_card:
    freq = X_raw[c].value_counts(normalize=True)
    freq_maps[c] = freq
    X_raw[c] = X_raw[c].map(freq).fillna(0)

# One-hot for low-cardinality categoricals
X = pd.get_dummies(X_raw, columns=low_card, drop_first=True)

# Final safety: replace inf, fill any leftover NaNs
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

print("\nFinal feature matrix shape (after encoding):", X.shape)

# Train-test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Scaling (for Logistic Regression, SVM)
scaler = StandardScaler()
scaler.fit(X_train)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Train models + compare
# -----------------------------
models = {}

# Random Forest (handles unscaled)
models["Random Forest"] = ("raw", RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
))

# Logistic Regression (scaled)
models["Logistic Regression"] = ("scaled", LogisticRegression(max_iter=2000, class_weight="balanced"))

# SVM (scaled)
models["Support Vector Machine"] = ("scaled", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, class_weight="balanced"))

# XGBoost 
models["XGBoost"] = ("raw", XGBClassifier(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.06,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    random_state=42,
    eval_metric="logloss"
))

results = []
probs_for_roc = {}

for name, (mode, model) in models.items():
    if mode == "scaled":
        model.fit(X_train_scaled, y_train)
        pred = model.predict(X_test_scaled)
        prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, zero_division=0)
    rec = recall_score(y_test, pred, zero_division=0)
    f1 = f1_score(y_test, pred, zero_division=0)
    auc = roc_auc_score(y_test, prob)

    results.append([name, acc, prec, rec, f1, auc])
    probs_for_roc[name] = prob

results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"])
results_df = results_df.sort_values(by="ROC_AUC", ascending=False).reset_index(drop=True)

print("\n==============================")
print("MODEL COMPARISON (sorted by ROC_AUC)")
print("==============================")
print(results_df)

# Best model
best_model_name = results_df.loc[0, "Model"]
print("\nBest model:", best_model_name)

# Confusion matrix and report for best model
best_mode, best_model = models[best_model_name]
if best_mode == "scaled":
    best_model.fit(X_train_scaled, y_train)
    best_pred = best_model.predict(X_test_scaled)
else:
    best_model.fit(X_train, y_train)
    best_pred = best_model.predict(X_test)

print("\nConfusion Matrix (Best Model):\n", confusion_matrix(y_test, best_pred))
print("\nClassification Report (Best Model):\n", classification_report(y_test, best_pred))

# -----------------------------
# ROC Curves (best model + all)
# -----------------------------
plt.figure(figsize=(8, 6))
for name, prob in probs_for_roc.items():
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--")
plt.title("ROC Curves (All Models)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.show()

# Best model ROC only
best_prob = probs_for_roc[best_model_name]
fpr, tpr, _ = roc_curve(y_test, best_prob)
auc = roc_auc_score(y_test, best_prob)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, label=f"{best_model_name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.title("ROC Curve (Best Model)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# Feature Importance (Random Forest)
# -----------------------------
rf = models["Random Forest"][1]
rf.fit(X_train, y_train)

imp = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
top10 = imp.head(10)

print("\nTop 10 Drivers of Placement (Random Forest Importance):")
print(top10)

plt.figure(figsize=(8, 4))
sns.barplot(x=top10.values, y=top10.index)
plt.title("Top 10 Feature Importances (Random Forest)")
plt.tight_layout()
plt.show()


# -----------------------------
# Salary Regression (only for placed candidates)
# -----------------------------
# Train a model to predict salary using the same feature engineering idea.
# We'll use only placed rows with salary present.
placed_reg = df[(df["placed"] == 1) & (df["salary"].notna())].copy()

# Features for salary prediction (avoid leakage: status/placed)
Xr_raw = placed_reg.drop(columns=["salary", "status", "placed"], errors="ignore")
Xr_raw = Xr_raw.drop(columns=["sl_no"], errors="ignore")

# Same encoding approach
cat_r = Xr_raw.select_dtypes(include=["object"]).columns.tolist()
low_r = [c for c in cat_r if Xr_raw[c].nunique() <= 10]
high_r = [c for c in cat_r if Xr_raw[c].nunique() > 10]

for c in high_r:
    freq = Xr_raw[c].value_counts(normalize=True)
    Xr_raw[c] = Xr_raw[c].map(freq).fillna(0)

Xr = pd.get_dummies(Xr_raw, columns=low_r, drop_first=True)
Xr = Xr.replace([np.inf, -np.inf], np.nan).fillna(0)

yr = placed_reg["salary"].values

Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, yr, test_size=0.20, random_state=42)

# Regressor 
reg = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
reg.fit(Xr_train, yr_train)
pred_salary = reg.predict(Xr_test)

mae = mean_absolute_error(yr_test, pred_salary)
rmse = math.sqrt(mean_squared_error(yr_test, pred_salary))
r2 = r2_score(yr_test, pred_salary)

print("\n==============================")
print("SALARY REGRESSION (Placed only)")
print("==============================")
print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2  :", round(r2, 3))

plt.figure(figsize=(6, 4))
plt.scatter(yr_test, pred_salary, alpha=0.7)
plt.title("Salary: Actual vs Predicted")
plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.tight_layout()
plt.show()


# -----------------------------
# Clustering (Segment candidates by academic performance)
# -----------------------------
cluster_features = ["ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p", "avg_score"]
cluster_features = [c for c in cluster_features if c in df.columns]

clu = df[cluster_features].copy()
clu = clu.replace([np.inf, -np.inf], np.nan).fillna(clu.median())

sc_clu = StandardScaler()
clu_scaled = sc_clu.fit_transform(clu)

k = 3
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(clu_scaled)

print("\nCluster sizes:")
print(df["cluster"].value_counts())

print("\nCluster profile (mean scores):")
print(df.groupby("cluster")[cluster_features].mean())

plt.figure(figsize=(7, 4))
sns.countplot(x="cluster", data=df)
plt.title("Candidate Segments (KMeans Clusters)")
plt.tight_layout()
plt.show()


# -----------------------------
# Prediction Component (single candidate)
# -----------------------------
def predict_one_candidate(candidate_dict):
    """
    Predict placement (classification) + salary (if predicted placed),
    using the trained best placement model and the salary regressor.
    """
    # Build one-row df
    one = pd.DataFrame([candidate_dict]).copy()

    # Basic feature engineering
    for c in score_cols:
        if c in one.columns:
            one[c] = pd.to_numeric(one[c], errors="coerce")

    # avg_score
    existing = [c for c in score_cols if c in one.columns]
    if len(existing) > 0:
        one["avg_score"] = one[existing].mean(axis=1)

    # Fill missing similar to training
    for c in one.columns:
        if one[c].dtype == "object":
            one[c] = one[c].fillna("Unknown")
        else:
            one[c] = one[c].fillna(0)

    # Placement features: must match X columns
    # Drop leakage columns if user provided them
    for c in ["sl_no", "status", "salary", "placed"]:
        if c in one.columns:
            one = one.drop(columns=[c])

    # Frequency encoding for any high-card columns used in training (rare here)
    for c, freq in freq_maps.items():
        if c in one.columns:
            one[c] = one[c].map(freq).fillna(0)

    # One-hot low-card used in training
    one_enc = pd.get_dummies(one, columns=[c for c in low_card if c in one.columns], drop_first=True)

    # Align columns with training X
    for col in X.columns:
        if col not in one_enc.columns:
            one_enc[col] = 0
    one_enc = one_enc[X.columns]

    # Predict placement
    if best_mode == "scaled":
        one_scaled = scaler.transform(one_enc)
        prob = float(best_model.predict_proba(one_scaled)[:, 1][0])
        pred = int(best_model.predict(one_scaled)[0])
    else:
        prob = float(best_model.predict_proba(one_enc)[:, 1][0])
        pred = int(best_model.predict(one_enc)[0])

    # Salary prediction (only if placed=1 predicted)
    salary_pred = None
    if pred == 1:
        # Prepare features for regression model
        one_r = pd.DataFrame([candidate_dict]).copy()
        for c in score_cols:
            if c in one_r.columns:
                one_r[c] = pd.to_numeric(one_r[c], errors="coerce")
        existing2 = [c for c in score_cols if c in one_r.columns]
        if len(existing2) > 0:
            one_r["avg_score"] = one_r[existing2].mean(axis=1)

        for c in ["salary", "status", "placed", "sl_no"]:
            if c in one_r.columns:
                one_r = one_r.drop(columns=[c])

        for c in one_r.columns:
            if one_r[c].dtype == "object":
                one_r[c] = one_r[c].fillna("Unknown")
            else:
                one_r[c] = one_r[c].fillna(0)

        # Encode like regression
        for c in high_r:
            # frequency map built on placed_reg subset is not stored; fallback to 0 if unseen
            one_r[c] = 0

        one_r = pd.get_dummies(one_r, columns=[c for c in low_r if c in one_r.columns], drop_first=True)

        for col in Xr.columns:
            if col not in one_r.columns:
                one_r[col] = 0
        one_r = one_r[Xr.columns]

        salary_pred = float(reg.predict(one_r)[0])

    return pred, prob, salary_pred


# Example input (edit as needed)
sample = {
    "gender": "M",
    "ssc_p": 75,
    "ssc_b": "Central",
    "hsc_p": 70,
    "hsc_b": "Central",
    "hsc_s": "Science",
    "degree_p": 72,
    "degree_t": "Sci&Tech",
    "workex": "No",
    "etest_p": 80,
    "specialisation": "Mkt&Fin",
    "mba_p": 65
}

pred, prob, sal = predict_one_candidate(sample)

print("\n==============================")
print("SINGLE CANDIDATE PREDICTION")
print("==============================")
print("Predicted Placed (0=Not Placed, 1=Placed):", pred)
print("Placement Probability:", round(prob, 4))
if sal is not None:
    print("Predicted Salary (if placed):", round(sal, 2))
else:
    print("Salary prediction skipped (predicted Not Placed).")

