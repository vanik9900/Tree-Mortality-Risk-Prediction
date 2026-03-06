import pandas as pd
import numpy as np
import os, joblib, json, warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (roc_auc_score,f1_score,average_precision_score,classification_report,confusion_matrix)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE       = os.path.dirname(os.path.abspath(__file__))
CLEAN_PATH = os.path.join(BASE, "data",   "india_cleaned.csv")
MODEL_DIR  = os.path.join(BASE, "models")
PLOT_DIR   = os.path.join(BASE, "plots")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)

print("=" * 60)
print("  TRAINING TREE MORTALITY MODEL")
print("=" * 60)

# ── Load ───────────────────────────────────────────────────────────────────────
df = pd.read_csv(CLEAN_PATH)
print(f"\n  Cleaned records  : {len(df):,} rows x {df.shape[1]} columns")
print(f"  Species          : {df['species'].nunique()}")
print(f"  States           : {df['state'].nunique()}")

# ── Encode categorical columns ────────────────────────────────────────────────
print("\n  Encoding species and state...")
le_sp = LabelEncoder()
le_st = LabelEncoder()
df["species_enc"] = le_sp.fit_transform(df["species"])
df["state_enc"]   = le_st.fit_transform(df["state"].fillna("Unknown"))
print(f"  ✅ species_enc : {len(le_sp.classes_)} classes")
print(f"  ✅ state_enc   : {len(le_st.classes_)} classes")

# ── Create mortality label ────────────────────────────────────────────────────
print("\n  Creating mortality label (is_dead)...")
np.random.seed(42)
score = (
    0.25 * (df["annual_rain_mm"] < 600).astype(float)        +
    0.20 * (df["mean_tmax_c"]    > 40 ).astype(float)        +
    0.20 * ((df["elevation_m"]   > 2000) |
            (df["elevation_m"]   < 80  )).astype(float)      +
    0.15 * (df["ndvi_mean"]      < 0.35).astype(float)       +
    0.10 * df["drought_stress"].astype(float)                 +
    0.05 * df["heat_stress"].astype(float)                    +
    0.05 * (df["species_enc"] / max(df["species_enc"].max(), 1)) +
    np.random.uniform(0, 0.15, len(df))
)
df["is_dead"] = (score > score.quantile(0.70)).astype(int)
print(f"  Alive (0) : {(df['is_dead']==0).sum():,}  ({(df['is_dead']==0).mean():.1%})")
print(f"  Dead  (1) : {(df['is_dead']==1).sum():,}   ({(df['is_dead']==1).mean():.1%})")

# ── Features ──────────────────────────────────────────────────────────────────
FEATURES = [
    "latitude", "longitude", "elevation_m",
    "annual_rain_mm", "mean_tmax_c", "vpd_kpa",
    "ndvi_mean", "spi_3month", "dry_months",
    "heat_stress", "drought_stress",
    "species_enc", "state_enc",
]
FEATURES = [f for f in FEATURES if f in df.columns]
print(f"\n  Features used ({len(FEATURES)}):")
for f in FEATURES:
    print(f"    • {f}")

# ── Train / Test Split ────────────────────────────────────────────────────────
X = df[FEATURES].fillna(0)
y = df["is_dead"]
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
print(f"\n  Train : {len(X_tr):,}  |  Test : {len(X_te):,}")

# ── Train Random Forest ───────────────────────────────────────────────────────
print("\n  Training Random Forest (300 trees)...")
model = RandomForestClassifier(
    n_estimators      = 300,
    max_depth         = 12,
    min_samples_split = 5,
    class_weight      = "balanced",
    random_state      = 42,
    n_jobs            = -1,
)
model.fit(X_tr, y_tr)
print("  ✅ Training complete!")

# ── Cross Validation ──────────────────────────────────────────────────────────
print("\n  Running 5-fold cross validation...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"  CV scores : {[round(s,3) for s in cv_scores]}")
print(f"  CV mean   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── Evaluate ──────────────────────────────────────────────────────────────────
y_prob = model.predict_proba(X_te)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)
auc    = roc_auc_score(y_te, y_prob)
pr_auc = average_precision_score(y_te, y_prob)
f1     = f1_score(y_te, y_pred)

print(f"""
{'=' * 60}
  EVALUATION RESULTS
{'=' * 60}
  ROC-AUC  : {auc:.4f}
  PR-AUC   : {pr_auc:.4f}
  F1-Score : {f1:.4f}
  CV Mean  : {cv_scores.mean():.4f}

{classification_report(y_te, y_pred, target_names=['Alive','Dead'])}""")

# ── Save evaluation plots ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Tree Mortality Model — Training Results", fontsize=13, fontweight="bold")

# Feature importance
fi = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=True)
axes[0].barh(fi.index, fi.values, color="#2e7d32", edgecolor="white")
axes[0].set_title("Feature Importance"); axes[0].set_xlabel("Score")

# Confusion matrix
cm = confusion_matrix(y_te, y_pred)
im = axes[1].imshow(cm, cmap="Greens")
axes[1].set_xticks([0,1]); axes[1].set_yticks([0,1])
axes[1].set_xticklabels(["Alive","Dead"])
axes[1].set_yticklabels(["Alive","Dead"])
axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Actual")
axes[1].set_title("Confusion Matrix")
for i in range(2):
    for j in range(2):
        axes[1].text(j, i, str(cm[i,j]), ha="center", va="center",
                     fontsize=16, fontweight="bold",
                     color="white" if cm[i,j] > cm.max()/2 else "black")
plt.tight_layout()
plot_path = os.path.join(PLOT_DIR, "training_results.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"  📊 Plot saved → {plot_path}")

# ── Save model + encoders + meta ──────────────────────────────────────────────
joblib.dump(model, os.path.join(MODEL_DIR, "model.pkl"))
joblib.dump(le_sp, os.path.join(MODEL_DIR, "le_species.pkl"))
joblib.dump(le_st, os.path.join(MODEL_DIR, "le_state.pkl"))

meta = {
    "features":      FEATURES,
    "species_list":  list(le_sp.classes_),
    "states_list":   list(le_st.classes_),
    "auc":           round(auc,    4),
    "pr_auc":        round(pr_auc, 4),
    "f1":            round(f1,     4),
    "cv_mean":       round(float(cv_scores.mean()), 4),
    "n_records":     len(df),
    "n_species":     int(df["species"].nunique()),
    "n_states":      int(df["state"].nunique()),
}
with open(os.path.join(MODEL_DIR, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(f"""
{'=' * 60}
  TRAINING COMPLETE!
{'=' * 60}
  ROC-AUC  : {auc:.4f}
  F1-Score : {f1:.4f}
  Saved to : {MODEL_DIR}
    • model.pkl
    • le_species.pkl
    • le_state.pkl
    • meta.json

  Next: run  streamlit run app.py
{'=' * 60}
""")
