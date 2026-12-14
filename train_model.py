import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

# 1. Load and combine the two files (Mathematics + Portuguese)
mat = pd.read_csv("student-mat.csv", sep=";")
por = pd.read_csv("student-por.csv", sep=";")
dataset_a = pd.concat([mat, por], ignore_index=True)

# 2. Create the risk label: G3 < 10 = At Risk
dataset_a["Risk"] = dataset_a["G3"].apply(lambda x: 1 if x < 10 else 0)

# 3. Features and target, then one-hot encoding
X_a = dataset_a.drop(columns=["Risk", "G3"])
y_a = dataset_a["Risk"]
X_a = pd.get_dummies(X_a, drop_first=True)

# 4. Train/test split (75% / 25%, stratified)
X_train_a, X_test_a, y_train_a, y_test_a = train_test_split(
    X_a,
    y_a,
    test_size=0.25,
    random_state=42,
    stratify=y_a
)

# 5. Train the selected model (XGBoost Baseline)
model_xgb = XGBClassifier(random_state=42, eval_metric="logloss")
model_xgb.fit(X_train_a, y_train_a)
y_pred_xgb = model_xgb.predict(X_test_a)

# 6. Evaluation on the test set
print("Accuracy:", round(accuracy_score(y_test_a, y_pred_xgb), 3))
print("Precision:", round(precision_score(y_test_a, y_pred_xgb), 3))
print("Recall:", round(recall_score(y_test_a, y_pred_xgb), 3))
print("F1-score:", round(f1_score(y_test_a, y_pred_xgb), 3))

# 7. SHAP values of the XGBoost model
X_test_shap = X_test_a.astype(float)
dmatrix = xgb.DMatrix(
    X_test_shap,
    feature_names=X_test_shap.columns.tolist()
)
shap_values = model_xgb.get_booster().predict(
    dmatrix,
    pred_contribs=True
)

# 8. Student database with Student IDs
student_data = X_a.copy()
years = np.arange(2022, 2027)
student_ids = [
    f"{years[i % len(years)]}{(i // len(years)) + 1:04d}"
    for i in range(len(student_data))
]
student_data.insert(0, "Student_ID", student_ids)
student_data["Actual_Risk"] = y_a.to_numpy()
student_data.to_csv("student_database.csv", index=False)

# 9. Save the model used by the interface
joblib.dump(model_xgb, "student_risk_model.pkl")
