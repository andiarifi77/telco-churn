from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, adjusted_rand_score, confusion_matrix,
    f1_score, pairwise_distances, precision_score, recall_score, roc_auc_score,
    roc_curve, silhouette_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "rezultate"
SEED = 42
CATEGORIES = ["Complains", "Tariff Plan", "Status"]
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def explore(data):
    profile = data.describe().T.rename(columns={"count": "N"})
    profile["missing"] = data.isna().sum()
    profile["distinct"] = data.nunique()
    profile.to_csv(OUT / "profili.csv", index_label="column")
    counts = pd.crosstab(data["Complains"], data["Churn"])
    counts.columns = ["Qëndruan", "U larguan"]
    counts["Klientë"] = counts.sum(axis=1)
    counts["Largime_pct"] = 100 * counts["U larguan"] / counts["Klientë"]
    counts.to_csv(OUT / "ankesat.csv")

    fig, ax = plt.subplots(num="Figura 1 – Largimet sipas ankesave",
                           figsize=(6.1, 2.2), layout="constrained")
    bars = ax.barh(["Pa ankesë", "Me ankesë"], counts["Largime_pct"],
                   color=["#356788", "#a64b27"], height=0.5)
    ax.bar_label(bars, labels=[f"{r:.1f}%  ({n}/{total})" for r, n, total in
                              counts[["Largime_pct", "U larguan", "Klientë"]].itertuples(index=False)],
                 padding=4, fontsize=9)
    ax.set(xlim=(0, 113), xlabel="Klientët që u larguan (%)", xticks=range(0, 101, 20))
    ax.invert_yaxis()
    ax.spines[["left", "right", "top"]].set_visible(False)
    fig.savefig(OUT / "ankesat.png", dpi=155)
    print("\nLargimet sipas ankesave")
    print(counts.to_string(float_format=lambda value: f"{value:.1f}%"))


def cluster(X, y, preprocess):
    values = clone(preprocess).fit_transform(X)
    distances = pairwise_distances(values)
    distances.flat[::len(X) + 1] = 0
    candidates, labels_by_k = [], {}
    for k in range(2, 11):
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(values)
        labels_by_k[k] = model.labels_
        candidates.append((k, model.inertia_,
                           silhouette_score(distances, model.labels_, metric="precomputed")))
    sweep = pd.DataFrame(candidates, columns=["k", "inertia", "silhouette"]).set_index("k")
    sweep.to_csv(OUT / "zgjedhja_k.csv")
    best_k = sweep["silhouette"].idxmax()
    labels = labels_by_k[best_k]
    groups = pd.crosstab(pd.Series(labels, index=y.index, name="cluster"), y)
    groups.columns = ["stayed", "churned"]
    groups["customers"] = groups.sum(axis=1)
    groups["churn_rate"] = groups["churned"] / groups["customers"]
    groups["median_use_seconds"] = X.groupby(labels)["Seconds of Use"].median()
    groups.to_csv(OUT / "grupet.csv")
    ari = adjusted_rand_score(y, labels)
    report = groups[["customers", "stayed", "churned", "churn_rate", "median_use_seconds"]].copy()
    report.columns = ["Klientë", "Qëndruan", "U larguan", "Largime", "Përdorimi (s)"]
    report.index.name = "Grupi"
    print("\nTabela 1. Grupet sipas përdorimit dhe largimit")
    print(report.to_string(formatters={"Largime": "{:.1%}".format, "Përdorimi (s)": "{:.0f}".format}))
    print(f"K-Means: k={best_k}, silueta={sweep.loc[best_k, 'silhouette']:.3f}, ARI={ari:.3f}")
    return {"k": best_k, "silhouette": sweep.loc[best_k, "silhouette"], "ARI": ari}


def classify(X, y, preprocess):
    groups = X.groupby(list(X.columns), sort=False).ngroup()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(splitter.split(X, y, groups))
    X_train, y_train = X.iloc[train], y.iloc[train]
    X_test, y_test = X.iloc[test], y.iloc[test]
    folds = list(splitter.split(X_train, y_train, groups.iloc[train]))
    print(f"\nTrajnimi: {len(train)} klientë ({y_train.sum()} largime)")
    print(f"Testi: {len(test)} klientë ({y_test.sum()} largime)")
    print("Po vlerësohen katër modelet me validim të kryqëzuar dhe Grid Search...")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=160, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }
    pipelines = {name: Pipeline([("prep", clone(preprocess)), ("model", model)])
                 for name, model in models.items()}
    fold_scores = []
    for name, pipeline in pipelines.items():
        scores = cross_validate(pipeline, X_train, y_train, cv=folds, scoring=METRICS,
                                error_score="raise")
        frame = pd.DataFrame({m: scores[f"test_{m}"] for m in METRICS})
        frame.insert(0, "fold", range(1, len(folds) + 1))
        frame.insert(0, "model", name)
        fold_scores.append(frame)
    cv = pd.concat(fold_scores, ignore_index=True)
    cv.to_csv(OUT / "validimi.csv", index=False)
    cv_auc = cv.groupby("model")["roc_auc"].mean()
    winner = cv_auc.idxmax()
    grids = {
        "Logistic Regression": {"C": [0.1, 1, 10], "class_weight": [None, "balanced"]},
        "Decision Tree": {"max_depth": [5, 10, None], "min_samples_leaf": [1, 4]},
        "Random Forest": {"max_features": ["sqrt", 0.75], "min_samples_leaf": [1, 2, 4]},
        "Gradient Boosting": {"max_depth": [2, 3, 4], "learning_rate": [0.05, 0.1]},
    }
    grid = {f"model__{key}": values for key, values in grids[winner].items()}
    search = GridSearchCV(pipelines[winner], grid, cv=folds, scoring="roc_auc", error_score="raise")
    search.fit(X_train, y_train)
    tuning = pd.DataFrame(search.cv_results_)
    tuning = tuning[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
    tuning.sort_values("rank_test_score").to_csv(OUT / "tuning.csv", index=False)

    same_settings = all(pipelines[winner].get_params()[k] == v for k, v in search.best_params_.items())
    fitted = {}
    for name, pipe in pipelines.items():
        if name == winner and same_settings:
            fitted[name] = search.best_estimator_
        else:
            fitted[name] = pipe.fit(X_train, y_train)
    fitted[f"{winner} (tuning)"] = search.best_estimator_
    table = []
    fig, (roc_ax, cm_ax) = plt.subplots(
        1, 2, num="Figura 2 – Kurbat ROC dhe matrica e konfuzionit",
        figsize=(8.0, 3.35), layout="constrained", gridspec_kw={"width_ratios": [1.45, 1]}
    )
    for name, pipe in fitted.items():
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        row = {"model": name, "accuracy": accuracy_score(y_test, pred),
               "precision": precision_score(y_test, pred, zero_division=0),
               "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred),
               "roc_auc": roc_auc_score(y_test, prob)}
        matrix = confusion_matrix(y_test, pred, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        row.update(TN=tn, FP=fp, FN=fn, TP=tp)
        table.append(row)
        if name.endswith("(tuning)"):
            ConfusionMatrixDisplay(matrix, display_labels=["0", "1"]).plot(cmap="Blues", colorbar=False, ax=cm_ax)
            if same_settings:
                continue
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_ax.plot(fpr, tpr, label=f"{name} ({row['roc_auc']:.3f})")
    roc_ax.plot([0, 1], [0, 1], ":", color="gray")
    roc_ax.set(xlabel="Pjesa e alarmeve të rreme", ylabel="Pjesa e largimeve të zbuluara", title="Kurbat ROC")
    roc_ax.legend(fontsize=6.5, loc="lower right")
    cm_ax.set(title=f"{winner}\npas tuning", xlabel="Parashikimi", ylabel="Klasa reale")
    fig.savefig(OUT / "klasifikimi.png", dpi=165)
    results = pd.DataFrame(table).set_index("model")
    results.to_csv(OUT / "testi.csv")
    report_order = ["Logistic Regression", "Decision Tree", "Gradient Boosting", "Random Forest"]
    report = results.loc[report_order, METRICS].copy()
    report.insert(0, "AUC CV", cv_auc)
    report.columns = ["AUC CV", "Accuracy", "Precision", "Recall", "F1", "AUC test"]
    report.index.name = "Modeli"
    print("\nTabela 2. Krahasimi i klasifikuesve")
    print(report.to_string(float_format="{:.3f}".format))
    print(f"\n{winner}: AUC CV = {cv_auc[winner]:.4f}, AUC test = {results.loc[winner, 'roc_auc']:.4f}")
    print("Grid Search:", {key.removeprefix("model__"): val for key, val in search.best_params_.items()})
    print("\nMatricat e konfuzionit në test")
    print(results[["TN", "FP", "FN", "TP"]].to_string())
    return {"train": len(train), "test": len(test), "churn_train": y_train.sum(),
            "churn_test": y_test.sum(), "unique_profiles": groups.nunique(),
            "winner_cv": winner, "best_grid_cv_auc": search.best_score_}


def main():
    parser = ArgumentParser(description="Analiza e largimit të klientëve")
    parser.add_argument("--no-show", action="store_true", help="Ruaji figurat pa hapur dritaret.")
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend("Agg")
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT / "Customer Churn.csv")
    data.columns = data.columns.str.split().str.join(" ")
    y = data["Churn"]
    if data.isna().any().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Kontrolloni vlerat që mungojnë dhe etiketat binare në CSV.")
    X = data.drop(columns=["Churn", "Age Group", "Customer Value"])
    numeric = X.columns.difference(CATEGORIES, sort=False).tolist()
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("category", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CATEGORIES),
    ])
    print(f"Klientë: {len(data)}, largime: {y.sum()} ({y.mean():.1%})")
    explore(data)
    summary = {"rows": len(data), "features": X.shape[1], "missing": data.isna().sum().sum(),
               "duplicate_rows": data.duplicated().sum(), "churn": y.sum()}
    summary.update(cluster(X, y, preprocess))
    summary.update(classify(X, y, preprocess))
    pd.Series(summary, name="value").to_csv(OUT / "permbledhje.csv", index_label="measure")
    print(f"\nRezultatet u ruajtën te {OUT}")
    if args.no_show:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
