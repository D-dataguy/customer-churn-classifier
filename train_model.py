import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from xgboost import XGBClassifier
import joblib
import json

print("Generating customer churn dataset...")
np.random.seed(42)
n = 6000

tenure = np.random.randint(1, 73, n)
monthly_charges = np.random.uniform(20, 120, n)
total_charges = tenure * monthly_charges * np.random.uniform(0.8, 1.2, n)
contract = np.random.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
internet_service = np.random.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.20])
tech_support = np.random.choice([0, 1], n, p=[0.5, 0.5])
online_security = np.random.choice([0, 1], n, p=[0.5, 0.5])
senior_citizen = np.random.choice([0, 1], n, p=[0.84, 0.16])
dependents = np.random.choice([0, 1], n, p=[0.70, 0.30])
paperless_billing = np.random.choice([0, 1], n, p=[0.41, 0.59])
num_services = np.random.randint(1, 9, n)

le_contract = LabelEncoder()
le_internet = LabelEncoder()
contract_enc = le_contract.fit_transform(contract)
internet_enc = le_internet.fit_transform(internet_service)

churn_prob = (
    0.3
    + (contract == "Month-to-month") * 0.25
    + (internet_service == "Fiber optic") * 0.1
    - tenure * 0.005
    + monthly_charges * 0.002
    + senior_citizen * 0.05
    - tech_support * 0.08
    - online_security * 0.08
    - dependents * 0.05
    - num_services * 0.02
).clip(0.05, 0.95)
churn = (np.random.uniform(0, 1, n) < churn_prob).astype(int)

df = pd.DataFrame({
    "tenure": tenure,
    "monthly_charges": monthly_charges.round(2),
    "total_charges": total_charges.round(2),
    "contract": contract_enc,
    "internet_service": internet_enc,
    "tech_support": tech_support,
    "online_security": online_security,
    "senior_citizen": senior_citizen,
    "dependents": dependents,
    "paperless_billing": paperless_billing,
    "num_services": num_services,
    "churn": churn
})

df.to_csv("churn_data.csv", index=False)
print(f"Churn rate: {churn.mean():.1%}")

feature_names = ["tenure", "monthly_charges", "total_charges", "contract",
                 "internet_service", "tech_support", "online_security",
                 "senior_citizen", "dependents", "paperless_billing", "num_services"]
X = df[feature_names]
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training XGBoost Classifier...")
model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                      use_label_encoder=False, eval_metric="logloss", random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]
auc = roc_auc_score(y_test, y_proba)
report = classification_report(y_test, y_pred, output_dict=True)
cm = confusion_matrix(y_test, y_pred).tolist()

print(f"\nAUC-ROC: {auc:.4f}")
print(classification_report(y_test, y_pred))

joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

stats = {
    "feature_names": feature_names,
    "metrics": {
        "auc": round(auc, 4),
        "accuracy": round(report["accuracy"], 4),
        "precision_churn": round(report["1"]["precision"], 4),
        "recall_churn": round(report["1"]["recall"], 4),
        "f1_churn": round(report["1"]["f1-score"], 4),
    },
    "confusion_matrix": cm,
    "feature_importances": {k: float(v) for k, v in zip(feature_names, model.feature_importances_)},
    "contract_classes": le_contract.classes_.tolist(),
    "internet_classes": le_internet.classes_.tolist(),
}
with open("model_stats.json", "w") as f:
    json.dump(stats, f, indent=2)
print("Saved: model.pkl, scaler.pkl, model_stats.json, churn_data.csv")
