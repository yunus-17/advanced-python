# diamond_price_prediction.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load the dataset
# Change this path to where your file is stored
data_path = "gemstone (1).csv"   # e.g. "gemstone.csv" or full path like "C:/Users/you/gemstone.csv"
df = pd.read_csv(data_path)

print("Columns in data:")
print(df.columns)

# 2. Choose feature columns and target column
# 👉 EDIT this based on your CSV columns.
# For a typical diamonds dataset:
# target: "price"
# features: ["carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z"]
target_col = "price"

# Use all columns except target as features (you can also manually choose)
feature_cols = [col for col in df.columns if col != target_col]

X = df[feature_cols]
y = df[target_col]

# 3. Identify numeric and categorical columns
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)

# 4. Preprocessing: scale numeric + one-hot encode categorical
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown="ignore")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

# 5. Define the model (Random Forest Regressor)
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

# 6. Build the full pipeline
clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# 7. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Fit the model
clf.fit(X_train, y_train)

# 9. Evaluate
y_pred = clf.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MAE  (Mean Absolute Error): {mae:.2f}")
print(f"R^2 score (Coefficient of determination): {r2:.4f}")

# 10. Example: Predict price for a single diamond (change values as per your columns)
# Create a one-row DataFrame with same columns as X
# Example shown for common columns; edit to match your dataset.
example_data = {
    # "carat": [1.0],
    # "cut": ["Ideal"],
    # "color": ["E"],
    # "clarity": ["VS1"],
    # "depth": [61.5],
    # "table": [55],
    # "x": [6.5],
    # "y": [6.5],
    # "z": [4.0]
}

# Only run this part if you filled example_data correctly
if example_data:
    example_df = pd.DataFrame(example_data)
    predicted_price = clf.predict(example_df)[0]
    print("Predicted price for example diamond:", predicted_price)
