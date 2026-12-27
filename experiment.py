"""Chạy ví dụ Princeton và đánh giá chéo có phân tầng trên hai bộ UCI."""

import csv
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from adaboost import AdaBoost

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
DATASETS = {
    "Banknote": ("data_banknote_authentication.txt", {"0": -1, "1": 1}),
    "Ionosphere": ("ionosphere.data", {"b": -1, "g": 1}),
}
SEED = 226
FOLDS = 5
MAX_T = 101


def load_dataset(name):
    filename, labels = DATASETS[name]
    # Chỉ giữ lần đầu xuất hiện của mỗi dòng, bảo toàn thứ tự gốc.
    with (DATA / filename).open(encoding="ascii") as f:
        rows = list(dict.fromkeys(line.strip() for line in f if line.strip()))
    records = [line.split(",") for line in rows]
    X = np.array([row[:-1] for row in records], dtype=float)
    y = np.array([labels[row[-1]] for row in records])
    return X, y


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def lecture_demo():
    data = np.loadtxt(DATA / "lecture.csv", delimiter=",", skiprows=1)
    X, y = data[:, :2], 2 * data[:, 2] - 1
    trace = []
    for variant in ("lecture", "standard"):
        model = AdaBoost(variant, 3).fit(X, y)
        for t, (step, predictions) in enumerate(
                zip(model.rounds_, model.staged_predict(X)), start=1):
            stump = step.stump
            wrong = np.flatnonzero(stump.predict(X) != y) + 1
            trace.append({
                "variant": variant, "T": t, "feature": "xy"[stump.feature],
                "threshold": stump.threshold, "left_label_01": int(stump.left_label > 0),
                "wrong_ids": " ".join(map(str, wrong)), "error": step.error,
                "alpha": step.alpha, "ensemble_accuracy": np.mean(predictions == y),
                **{f"w{i}": w for i, w in enumerate(step.weights_after, 1)},
            })
    write_csv(OUT / "demo.csv", trace)
    return X, y, trace[:3]


def scores(y, pred):
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == -1) & (pred == -1)))
    fp = int(np.sum((y == -1) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == -1)))
    return dict(accuracy=(tp + tn) / len(y), f1=2 * tp / max(1, 2 * tp + fp + fn),
                tn=tn, fp=fp, fn=fn, tp=tp)


def evaluate(name):
    X, y = load_dataset(name)
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    rows = []
    for fold, (train, test) in enumerate(cv.split(X, y), 1):
        X_train, y_train = X[train], y[train]
        lecture = AdaBoost("lecture", MAX_T).fit(X_train, y_train)
        standard = AdaBoost("standard", MAX_T).fit(X_train, y_train)
        reference = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, criterion="gini"),
            n_estimators=MAX_T, learning_rate=1.0, random_state=SEED,
        ).fit(X_train, y_train)
        # Đánh giá trên X chỉ sau fit. Hai cách bỏ phiếu dùng cùng cây chuẩn.
        variants = {
            "lecture": lecture.staged_predict(X),
            "uniform": standard.staged_predict(X, uniform=True),
            "standard": standard.staged_predict(X),
            "sklearn": reference.staged_predict(X),
        }
        for method, stages in variants.items():
            pred = np.full(len(X), -1)
            for t in range(1, MAX_T + 1):
                # Nếu đã dừng sớm thì giữ nguyên dự đoán ở các mốc tiếp theo.
                pred = next(stages, pred)
                if t % 2 == 1:
                    rows.append({
                        "dataset": name, "fold": fold, "method": method, "T": t,
                        "train_accuracy": np.mean(pred[train] == y_train),
                        **scores(y[test], pred[test]),
                    })
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        key = row["dataset"], row["method"], row["T"]
        groups.setdefault(key, []).append(row)
    result = []
    for (dataset, method, t), group in groups.items():
        result.append({
            "dataset": dataset, "method": method, "T": t,
            "train_mean": mean(float(r["train_accuracy"]) for r in group),
            "accuracy_mean": mean(r["accuracy"] for r in group),
            "accuracy_sd": stdev(r["accuracy"] for r in group),
            "f1_mean": mean(r["f1"] for r in group),
            **{field: sum(r[field] for r in group) for field in ("tn", "fp", "fn", "tp")},
        })
    return result


def main():
    from figures import plot_demo, plot_curves

    OUT.mkdir(exist_ok=True)
    X, y, trace = lecture_demo()
    plot_demo(X, y, trace, OUT / "demo.png")
    rows = []
    for name in DATASETS:
        rows.extend(evaluate(name))
    summary = summarize(rows)
    write_csv(OUT / "folds.csv", rows)
    write_csv(OUT / "summary.csv", summary)
    plot_curves(summary, OUT / "curves.png")
    print("Dataset      Method      T    Train   Test (mean +/- SD)   F1")
    for r in summary:
        if r["T"] == MAX_T or (r["T"] == 1 and r["method"] == "lecture"):
            method = "stump" if r["T"] == 1 else r["method"]
            print(f"{r['dataset']:12} {method:9} {r['T']:3}   {r['train_mean']:6.2%}"
                  f"   {r['accuracy_mean']:6.2%} +/- {r['accuracy_sd']:5.2%}"
                  f"    {r['f1_mean']:6.2%}")
    print(f"Output: {OUT}")


if __name__ == "__main__":
    main()
