import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load dataset
RAW_PATH = "data/raw/fake_social_media_global_2.0_with_missing.xlsx"
df = pd.read_excel(RAW_PATH)

print("Original shape:", df.shape)
print("Missing values before cleaning:\n", df.isnull().sum()[df.isnull().sum() > 0])

# 2. Drop duplicate rows and rows missing the target
df = df.drop_duplicates().dropna(subset=["is_fake"])
df["is_fake"] = df["is_fake"].astype(int)

# 3. Drop raw text 'username' (we already have numeric username features!)
if "username" in df.columns:
    df = df.drop(columns=["username"])

# 4. Separate features (X) and target (y)
X = df.drop(columns=["is_fake"])
y = df["is_fake"]

# Identify categorical vs numeric columns
categorical_cols = ["platform"]
numeric_cols = [col for col in X.columns if col not in categorical_cols]

# 5. Train / Test Split FIRST (prevents data leakage!)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"\nTrain set: {X_train.shape} | Class balance:\n{y_train.value_counts()}")
print(f"Test set:  {X_test.shape} | Class balance:\n{y_test.value_counts()}")

# 6. Build Preprocessing Pipeline (fit ONLY on training data)
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ]
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Get feature names after OneHotEncoding (for plots & factor analysis)
cat_feature_names = list(
    preprocessor.named_transformers_["cat"]
    .named_steps["onehot"]
    .get_feature_names_out(categorical_cols)
)
feature_names = numeric_cols + cat_feature_names

# 7. Save preprocessor and processed splits
import os

os.makedirs("saved_models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

joblib.dump(
    {
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
    },
    "saved_models/preprocessor.pkl",
)

joblib.dump(
    (X_train_processed, X_test_processed, y_train.values, y_test.values),
    "data/processed/splits.pkl",
)

print("\nSaved saved_models/preprocessor.pkl and data/processed/splits.pkl successfully!")
print(f"Total processed features: {len(feature_names)}")