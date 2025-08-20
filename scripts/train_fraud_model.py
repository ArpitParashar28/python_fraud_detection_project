import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score, precision_recall_fscore_support, confusion_matrix

# Generate synthetic data
np.random.seed(42)
n = 2000
amount = np.random.lognormal(3, 0.7, n)
cnt_5min = np.random.poisson(0.2, n)
is_new_device = np.random.binomial(1, 0.05, n)
merchant_entropy = np.clip(np.random.normal(2.0, 0.5, n), 0, None)
fraud = (np.random.rand(n) < (0.01 + 0.15*(amount > np.percentile(amount,90)) + 0.15*is_new_device)).astype(int)

df = pd.DataFrame({
    "amount": amount,
    "cnt_5min": cnt_5min,
    "is_new_device": is_new_device,
    "merchant_entropy": merchant_entropy,
    "is_fraud": fraud
})

# Features/labels
features = ["amount","cnt_5min","is_new_device","merchant_entropy"]
X, y = df[features], df["is_fraud"]

# Train/test split
cut = int(0.8 * len(df))
X_tr, y_tr = X[:cut], y[:cut]
X_te, y_te = X[cut:], y[cut:]

clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=0)
clf.fit(X_tr, y_tr)

# Predictions
probs = clf.predict_proba(X_te)[:,1]
ap = average_precision_score(y_te, probs)
prec, rec, thresh = precision_recall_curve(y_te, probs)

# Save PR curve
plt.figure()
plt.plot(rec, prec)
plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.grid(True)
plt.savefig("outputs/figures/precision_recall_curve.png")
plt.close()

# Feature importances
importances = clf.feature_importances_
plt.figure()
plt.bar(features, importances)
plt.title("Feature Importances")
plt.savefig("outputs/figures/feature_importances.png")
plt.close()

# Confusion matrix
pred = (probs >= 0.2).astype(int)
cm = confusion_matrix(y_te, pred)
pd.DataFrame(cm, index=["Actual 0","Actual 1"], columns=["Pred 0","Pred 1"]).to_csv("outputs/tables/confusion_matrix.csv")

# Metrics
p, r, f1, _ = precision_recall_fscore_support(y_te, pred, average="binary")
metrics = pd.DataFrame({
    "Metric": ["AP", "Precision", "Recall", "F1"],
    "Value": [ap, p, r, f1]
})
metrics.to_csv("outputs/tables/metrics.csv", index=False)

print("Done. Results saved in outputs/")
