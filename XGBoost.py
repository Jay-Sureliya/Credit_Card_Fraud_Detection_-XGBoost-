import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

data = pd.read_csv("creditcard.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)


scaler = StandardScaler()

X_train["Amount"] = scaler.fit_transform(X_train[["Amount"]])
X_test["Amount"] = scaler.transform(X_test[["Amount"]])

X_train = X_train.copy()
X_test = X_test.copy()


count_legit = (y_train == 0).sum()
count_fraud = (y_train == 1).sum()
weight = count_legit / count_fraud

print(f"\nUsing scale_pos_weight = {weight:.2f}")

model = XGBClassifier(
    scale_pos_weight=weight,
    max_depth=5,
    learning_rate=0.05,
    n_estimators=500,
    subsample=0.7,
    colsample_bytree=0.7,
    eval_metric="logloss",
    random_state=42,
    tree_method="hist"  
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\nAccuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

auc = roc_auc_score(y_test, y_proba)
print(f"\nAUC-ROC Score: {auc:.4f}")