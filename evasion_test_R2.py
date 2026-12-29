"""Feature-space evasion stress test (Reviewer 2, adaptive / stealthy / low-rate).
Simulates attacker changes on TEST attack records only; not a real packet-level attack."""
import glob, os
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

DATA_DIR = os.environ.get("DATA_DIR", "/kaggle/input")
files = sorted(glob.glob(f"{DATA_DIR}/**/part-000*.csv", recursive=True), key=os.path.basename)[:15]
assert len(files) == 15, f"expected 15 partitions, found {len(files)}"

frames = []
for i, f in enumerate(files):
    d = pd.read_csv(f)
    d = d[d.label.isin(["BenignTraffic", "MITM-ArpSpoofing"])].reset_index(drop=True)
    d["part"], d["pos"] = i, np.arange(len(d))
    frames.append(d)
df = pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
X = df.drop(columns=["label", "part", "pos"])
y = (df.label == "MITM-ArpSpoofing").astype(int).values
target = (df.pos >= 19).values          # same target records as the paper
print("records:", len(df), "targets:", target.sum(), "features:", X.shape[1])

rng = np.random.default_rng(42)
rows = []
for fold, (tr, te) in enumerate(GroupKFold(5).split(X, y, df.part), 1):
    med = X.iloc[tr].median()
    Xtr = X.iloc[tr].fillna(med); mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
    model = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                          subsample=0.9, colsample_bytree=0.8, random_state=42)
    model.fit((Xtr - mu) / sd, y[tr])
    te = te[target[te]]
    att = X.iloc[te][y[te] == 1].fillna(med).astype(float)
    benign = Xtr[y[tr] == 0]

    def tpr(A): return model.predict_proba((A - mu) / sd)[:, 1].__ge__(0.5).mean()
    def mimic(cols):
        A = att.copy()
        idx = rng.integers(0, len(benign), len(A))   # one real benign row per attack
        A[cols] = benign[cols].values[idx]
        return A

    rows.append((fold, "baseline", tpr(att)))
    for a in (0.25, 0.5, 0.75, 1.0):                 # move IAT towards benign
        A = att.copy(); A["IAT"] = (1 - a) * att.IAT + a * benign.IAT.median()
        rows.append((fold, f"IAT shift {a}", tpr(A)))
    for k in (2, 10, 100):                           # slow the traffic down k times
        A = att.copy()
        A[["Rate", "Srate", "Drate"]] /= k
        A[["flow_duration", "IAT"]] *= k
        rows.append((fold, f"low-rate /{k}", tpr(A)))
    rows.append((fold, "mimic IAT", tpr(mimic(["IAT"]))))
    rows.append((fold, "mimic IAT+rst_count+Header_Length",
                 tpr(mimic(["IAT", "rst_count", "Header_Length"]))))

res = pd.DataFrame(rows, columns=["fold", "scenario", "TPR"])
out = res.groupby("scenario", sort=False).TPR.agg(["mean", "std"]).round(4)
print(out); out.to_csv("evasion_results.csv")
