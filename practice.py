"""Defense practice on a toy neighborhood and validation data only."""
import joblib
import pandas as pd
from knn import NumpyKNN

K = 3
THRESHOLD = 0.50
neighbors = NumpyKNN(K).fit([[0], [2], [3], [4], [7]], [0, 1, 1, 0, 0])
vote = neighbors.positive_score([[2.2]])[0]
print("Toy KNN vote:", vote, "Class:", int(vote >= .5))

bundle = joblib.load("results/model.joblib")
split = pd.read_csv("results/split.csv")
validation = pd.read_csv("data/early.csv").iloc[split.loc[split.split == "validation", "row"]]
scores = bundle["model"].predict_proba(validation[bundle["names"]])[:, 1]
for cutoff in [bundle["threshold"], THRESHOLD]:
    flag = scores >= cutoff
    fp = int((flag & (validation.risk == 0)).sum())
    fn = int((~flag & (validation.risk == 1)).sum())
    print(f"Threshold {cutoff:.4f} | Alerts {flag.sum()} | FP {fp} | FN {fn} | Cost {fp+2*fn}")
