"""Run from the project directory with Python 3.12."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from knn import NumpyKNN

SEED = 42
threadpool_limits(limits=1)
FP_COST = 1
FN_COST = 2
OUT = Path("results")
OUT.mkdir(exist_ok=True)
data = pd.read_csv("data/early.csv")
X = data.drop(columns=["group", "risk"])
names = list(X.columns)
y = data.risk
groups = data.group.to_numpy()
def fold(k):
    return StratifiedGroupKFold(k, shuffle=True, random_state=SEED)


dev, test = next(fold(5).split(X, y, groups))
a, b = next(fold(4).split(X.iloc[dev], y.iloc[dev], groups[dev]))
train, val = dev[a], dev[b]
for left, right in [(train, val), (train, test), (val, test)]:
    assert set(groups[left]).isdisjoint(groups[right])
parts = {"train": train, "validation": val, "test": test}
pd.concat([pd.DataFrame({"row": idx, "split": key}) for key, idx in parts.items()]).to_csv(OUT/"split.csv", index=False)
xt, yt = X.iloc[train], y.iloc[train]
cv = list(fold(4).split(xt, yt, groups[train]))


def measure(labels, scores, cutoff):
    pred = scores >= cutoff
    tn, fp, fn, tp = map(int, confusion_matrix(labels, pred, labels=[0, 1]).ravel())
    return dict(precision=precision_score(labels, pred, zero_division=0),
                recall=recall_score(labels, pred, zero_division=0), f1=f1_score(labels, pred, zero_division=0),
                auc=roc_auc_score(labels, scores), TN=tn, FP=fp, FN=fn, TP=tp, cost=FP_COST*fp+FN_COST*fn)


def evaluate(pipe, rows, threshold):
    return measure(y.iloc[rows], pipe.predict_proba(X.iloc[rows])[:, 1], threshold)


models = {
    "Baseline": (DummyClassifier(strategy="prior"), {}),
    "KNN": (KNeighborsClassifier(), {"clf__n_neighbors": [3, 7, 15], "scale": ["passthrough", StandardScaler()]}),
    "Naive Bayes": (GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-5]}),
    "Tree": (DecisionTreeClassifier(random_state=SEED), {"clf__max_depth": [1, 4, 10, None]}),
    "Forest": (RandomForestClassifier(n_estimators=100, random_state=SEED), {"clf__min_samples_leaf": [1, 4]}),
    "Logistic": (LogisticRegression(max_iter=2000), {"clf__C": [0.1, 1, 10]})
}
trials, decisions, fitted = [], [], {}
for name, (model, grid) in models.items():
    scale = StandardScaler() if name == "Logistic" else "passthrough"
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", scale),
                     ("features", "passthrough"), ("clf", model)])
    if name == "Logistic":
        grid["features"] = ["passthrough", SelectKBest(f_classif, k=6)]
    search = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", return_train_score=True)
    search.fit(xt, yt)
    for i, params in enumerate(search.cv_results_["params"]):
        trials.append(dict(model=name, settings=str(params), train_auc=search.cv_results_["mean_train_score"][i],
                           cv_auc=search.cv_results_["mean_test_score"][i]))
    fitted[name] = search.best_estimator_
    scores = fitted[name].predict_proba(X.iloc[val])[:, 1]
    candidates = np.r_[np.unique(scores), np.nextafter(1., 2.)]
    def loss(t):
        positive = scores >= t
        return FP_COST*np.sum(positive & (y.iloc[val].values == 0)) + FN_COST*np.sum(~positive & (y.iloc[val].values == 1))
    threshold = min(candidates, key=lambda t: (loss(t), -t))
    decisions.append(dict(model=name, threshold=threshold, **measure(y.iloc[val], scores, threshold)))
winner = min(decisions, key=lambda r: (r["cost"], -r["auc"]))
champ, threshold = fitted[winner["model"]], winner["threshold"]
pd.DataFrame(trials).to_csv(OUT/"trials.csv", index=False)
pd.DataFrame(decisions).to_csv(OUT/"validation.csv", index=False)
prep = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
A = prep.fit_transform(xt)
B = prep.transform(X.iloc[val])
ref = KNeighborsClassifier(n_neighbors=5, algorithm="brute").fit(A, yt)
mine = NumpyKNN(5).fit(A, yt).positive_score(B)
lib = ref.predict_proba(B)[:, 1]
agreement = float(np.mean((mine > .5) == (lib > .5)))
assert agreement >= .98
joblib.dump(dict(model=champ, threshold=threshold, names=names), OUT/"model.joblib", compress=3)
final = [dict(model=r["model"], **evaluate(fitted[r["model"]], test, r["threshold"])) for r in decisions]
pd.DataFrame(final).to_csv(OUT/"test.csv", index=False)
base = X.iloc[test].copy()
rng = np.random.default_rng(SEED)
missing = base.mask(rng.random(base.shape) < .15)
noisy = base.copy()
week_names = names[:6]
noisy[week_names] = (base[week_names] + rng.integers(-1, 2, (len(base),6))).clip(0,7)
shift = base.copy()
shift[week_names + ["clicks","resources"]] = (base[week_names + ["clicks","resources"]]*.6).round()
stress = []
for label, frame in [("Clean", base), ("15% missing", missing), ("Measurement noise", noisy), ("Lower logged activity", shift)]:
    stress.append(dict(scenario=label, **measure(y.iloc[test], champ.predict_proba(frame)[:,1], threshold)))
pd.DataFrame(stress).to_csv(OUT/"stress.csv", index=False)
scores = champ.predict_proba(base)[:,1]
cases = base.copy()
cases.insert(0, "truth", y.iloc[test])
cases.insert(1, "model_score", scores)
cases.insert(2, "prediction", (scores >= threshold).astype(int))
cases.to_csv(OUT/"case_scores.csv", index_label="source_row")
q1, q3 = xt.quantile(.25), xt.quantile(.75)
audit = dict(winner=winner["model"], threshold=threshold, seed=SEED,
    splits={s:[len(i), int(y.iloc[i].sum())] for s,i in parts.items()},
    repeated_vectors=int(X.duplicated().sum()), missing_train=int(xt.isna().sum().sum()),
    iqr_flags=int(((xt < q1-1.5*(q3-q1)) | (xt > q3+1.5*(q3-q1))).any(axis=1).sum()),
    click_quantiles=xt.clicks.quantile([.5,.99,1]).tolist(),
    knn_agreement=agreement, max_vote_difference=float(np.max(np.abs(lib-mine))),
    default_test=evaluate(champ,test,.5))
(OUT/"audit.json").write_text(json.dumps(audit, indent=2))
print(json.dumps(audit, indent=2))
