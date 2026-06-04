"""
train_model.py
──────────────
Run once: python train_model.py
Saves:    models/model.pkl  |  models/explainer.pkl  |  models/feature_names.pkl

Dataset facts (verified from insurance.csv):
  • 1,340 rows, 10 columns
  • claim range: ₹1,121 – ₹63,770
  • Non-smokers cap ~₹13,000; Smokers go ₹12,000–₹63,770
  • Smoker is THE dominant feature — everything else modulates it
  • children has real signal → keep it (removing it hurts accuracy)
  • bloodpressure: weak but non-zero signal, some values reach 140
  • Several rows have missing age (filled with median)
  • Several rows have missing region (filled with mode)
"""

import os, warnings
import numpy as np
import pandas as pd
import joblib
import shap
warnings.filterwarnings("ignore")

from sklearn.model_selection   import train_test_split, cross_val_score
from sklearn.preprocessing     import OneHotEncoder
from sklearn.compose           import ColumnTransformer
from sklearn.pipeline          import Pipeline
from sklearn.metrics           import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble          import RandomForestRegressor, StackingRegressor, GradientBoostingRegressor
from sklearn.linear_model      import Ridge
from xgboost                   import XGBRegressor

# ─────────────────────────────────────────
# 1. LOAD & CLEAN
# ─────────────────────────────────────────
df = pd.read_csv("data/insurance.csv")

# Normalise string columns
for col in ["diabetic", "smoker", "gender", "region"]:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.lower()

# Encode binary flags
df["diabetic"] = df["diabetic"].map({"yes": 1, "no": 0}).fillna(0).astype(int)
df["smoker"]   = df["smoker"].map({"yes": 1, "no": 0}).fillna(0).astype(int)

# Fill missing numerics
df["age"]    = pd.to_numeric(df["age"],   errors="coerce").fillna(df["age"].median())
df["bmi"]    = pd.to_numeric(df["bmi"],   errors="coerce").fillna(df["bmi"].median())
df["bloodpressure"] = pd.to_numeric(df["bloodpressure"], errors="coerce").fillna(
    df["bloodpressure"].median()
)

# Fill missing categoricals
df["region"]  = df["region"].fillna(df["region"].mode()[0])
df["gender"]  = df["gender"].fillna(df["gender"].mode()[0])

# Drop Id only — keep children (it has real signal in this dataset)
df.drop(columns=["Id"], inplace=True, errors="ignore")

# ─────────────────────────────────────────
# 2. FEATURE ENGINEERING
#
# This dataset has a near-bimodal claim distribution:
#   Non-smokers: ₹1,121–₹13,000
#   Smokers:     ₹12,000–₹63,770
#
# Interaction terms let the model capture compounding risk:
#   - A smoker with high BMI pays far more than BMI effect alone
#   - An older smoker pays far more than age effect alone
#   - These interactions are the single biggest accuracy lever
# ─────────────────────────────────────────
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Core interactions (most important)
    df["smoker_bmi"]     = df["smoker"]   * df["bmi"]               # smoker+obese = huge jump
    df["smoker_age"]     = df["smoker"]   * df["age"]               # older smoker = higher risk
    df["diabetic_bmi"]   = df["diabetic"] * df["bmi"]               # diabetic risk scales with bmi

    # Derived flags
    df["obese"]          = (df["bmi"] >= 30).astype(int)            # binary obesity
    df["obese_smoker"]   = df["obese"]  * df["smoker"]              # worst-case combo
    df["senior"]         = (df["age"]  >= 50).astype(int)           # age tier
    df["senior_smoker"]  = df["senior"] * df["smoker"]              # compounding age+smoke

    # Normalised interaction (keeps magnitude in check)
    df["age_bmi_norm"]   = (df["age"] * df["bmi"]) / 1000.0

    return df

df = add_features(df)

# ─────────────────────────────────────────
# 3. FEATURES & TARGET
# ─────────────────────────────────────────
target   = "claim"
cat_cols = ["gender", "region"]
num_cols = [c for c in df.columns if c not in cat_cols + [target]]

X = df[cat_cols + num_cols]
y = df[target]

# ─────────────────────────────────────────
# 4. PREPROCESSING
# No StandardScaler — tree models don't need scaling,
# and it keeps SHAP values in interpretable rupee units.
# ─────────────────────────────────────────
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

# ─────────────────────────────────────────
# 5. MODEL — Stacking (RF + XGB + GBM → Ridge)
#
# Why this combination:
#   RF  → stable, handles outliers well, good for low-signal features (BP)
#   XGB → captures smooth age/bmi gradients, best single model here
#   GBM → different gradient descent path, reduces ensemble variance
#   Ridge meta-learner → blends without overfitting on 1340 rows
# ─────────────────────────────────────────
rf  = RandomForestRegressor(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=3,
    max_features=0.7,
    random_state=42,
    n_jobs=-1,
)

xgb = XGBRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.80,
    colsample_bytree=0.80,
    reg_alpha=0.5,
    reg_lambda=2.0,
    min_child_weight=3,
    random_state=42,
    verbosity=0,
    n_jobs=-1,
)

gbm = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    random_state=42,
)

stacked = StackingRegressor(
    estimators=[("rf", rf), ("xgb", xgb), ("gbm", gbm)],
    final_estimator=Ridge(alpha=20.0),
    cv=5,
    n_jobs=-1,
)

pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model",      stacked),
])

# ─────────────────────────────────────────
# 6. TRAIN / EVALUATE
# ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training … (60-90 s for stacking cv=5 with 3 estimators)")
pipeline.fit(X_train, y_train)

y_pred  = pipeline.predict(X_test)
rmse    = np.sqrt(mean_squared_error(y_test, y_pred))
mae     = mean_absolute_error(y_test, y_pred)
r2      = r2_score(y_test, y_pred)

# Cross-validated R²
cv_r2 = cross_val_score(pipeline, X, y, cv=5, scoring="r2", n_jobs=-1)

print(f"\nTest-set results")
print(f"  RMSE : ₹ {rmse:>9,.0f}")
print(f"  MAE  : ₹ {mae:>9,.0f}")
print(f"  R²   : {r2:.4f}")
print(f"  CV R²: {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")

# ─────────────────────────────────────────
# 7. SANITY-CHECK PREDICTIONS
#    These match known patterns in the dataset.
#    If any are wildly off, the model has a problem.
# ─────────────────────────────────────────
sanity = [
    {
        "label":  "18-yr non-smoker, normal BMI",
        "expect": "₹1,000 – ₹3,000",
        "row":    {"age":18,"gender":"male","bmi":22,"bloodpressure":85,"diabetic":0,"smoker":0,"children":0,"region":"southeast"},
    },
    {
        "label":  "30-yr non-smoker, healthy",
        "expect": "₹3,000 – ₹7,000",
        "row":    {"age":30,"gender":"female","bmi":24,"bloodpressure":80,"diabetic":0,"smoker":0,"children":0,"region":"northwest"},
    },
    {
        "label":  "30-yr smoker, normal BMI",
        "expect": "₹14,000 – ₹25,000",
        "row":    {"age":30,"gender":"male","bmi":25,"bloodpressure":90,"diabetic":0,"smoker":1,"children":0,"region":"southeast"},
    },
    {
        "label":  "45-yr smoker, obese (BMI 35)",
        "expect": "₹30,000 – ₹50,000",
        "row":    {"age":45,"gender":"male","bmi":35,"bloodpressure":120,"diabetic":0,"smoker":1,"children":0,"region":"southeast"},
    },
    {
        "label":  "60-yr smoker, obese, diabetic",
        "expect": "₹45,000 – ₹65,000",
        "row":    {"age":60,"gender":"female","bmi":38,"bloodpressure":130,"diabetic":1,"smoker":1,"children":0,"region":"northeast"},
    },
]

print("\nSanity check")
print(f"{'Label':<40} {'Expected':>20} {'Predicted':>12}")
print("-" * 76)
for s in sanity:
    row_df = pd.DataFrame([s["row"]])
    row_df = add_features(row_df)
    pred   = max(0, pipeline.predict(row_df)[0])
    print(f"{s['label']:<40} {s['expect']:>20} {'₹'+f'{pred:,.0f}':>12}")

# ─────────────────────────────────────────
# 8. SHAP — TreeExplainer on XGB base estimator
#
# WHY TreeExplainer (not KernelExplainer):
#   TreeExplainer reads XGB tree structure directly → < 1 second per sample
#   KernelExplainer calls pipeline.predict hundreds of times → 30-60 s per sample
#   (KernelExplainer is unusable in a live Streamlit app)
# ─────────────────────────────────────────
X_train_proc = pipeline.named_steps["preprocess"].transform(X_train)

# Get clean feature names
try:
    raw_names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
except AttributeError:
    ohe_names = list(
        pipeline.named_steps["preprocess"]
        .named_transformers_["cat"]
        .get_feature_names_out(cat_cols)
    )
    raw_names = ohe_names + num_cols

# Strip sklearn prefixes: "cat__gender_male" → "gender_male"
feature_names = [n.split("__")[-1] for n in raw_names]

# XGB base estimator (refitted on full training set by StackingRegressor)
xgb_fitted = pipeline.named_steps["model"].named_estimators_["xgb"]
explainer   = shap.TreeExplainer(xgb_fitted, data=X_train_proc)

# ─────────────────────────────────────────
# 9. SAVE
# ─────────────────────────────────────────
os.makedirs("models", exist_ok=True)

joblib.dump(pipeline,      "models/model.pkl")
joblib.dump(explainer,     "models/explainer.pkl")
joblib.dump(feature_names, "models/feature_names.pkl")

print("\nSaved:")
print("  models/model.pkl")
print("  models/explainer.pkl")
print("  models/feature_names.pkl")
print("\nDone → run:  streamlit run app.py")