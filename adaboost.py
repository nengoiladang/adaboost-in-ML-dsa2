"""AdaBoost cho hai lớp -1 và +1.

Nguồn tham khảo code

Cao Minh Hiếu, Viblo, mục 2.2–2.3. Cách tính lỗi, alpha và cập nhật trọng số.
https://viblo.asia/p/adaboost-buoc-di-dau-cua-boosting-gAm5yrGwKdb

GeeksforGeeks, mục 3–4. Vòng lặp huấn luyện và cách cộng phiếu của các cây.
https://www.geeksforgeeks.org/machine-learning/implementing-the-adaboost-algorithm-from-scratch/

Princeton COS 226, Multiplicative Weights, trang 23–25. Bản rút gọn (lecture).
https://www.cs.princeton.edu/courses/archive/spring26/cos226/lectures/99MultiplicativeWeights.pdf
"""

from dataclasses import dataclass

import numpy as np

TOL = 1e-12


@dataclass(frozen=True)
class Stump:
    feature: int
    threshold: float
    left_label: int

    def predict(self, X):
        left = X[:, self.feature] <= self.threshold
        return np.where(left, self.left_label, -self.left_label)


class StumpSearch:
    def __init__(self, X):
        self.columns = []
        # Nếu hòa, ưu tiên cột cuối như trục y trong ví dụ ở trang 25.
        for j in reversed(range(X.shape[1])):
            order = np.argsort(X[:, j], kind="stable")
            values = X[order, j]
            cuts = np.flatnonzero(values[:-1] < values[1:])
            lo, hi = values[cuts], values[cuts + 1]
            mid = lo / 2 + hi / 2
            thresholds = np.where(mid < hi, mid, lo)

            # Ngưỡng cuối cho phép dự đoán cùng một nhãn cho mọi mẫu.
            cuts = np.append(cuts, len(X) - 1)
            thresholds = np.append(thresholds, np.inf)
            self.columns.append((j, order, cuts, thresholds))

    def best(self, y, weights):
        positive = weights * (y == 1)
        negative = weights * (y == -1)
        total_pos, total_neg = positive.sum(), negative.sum()
        best_error = np.inf
        best_stump = None

        for j, order, cuts, thresholds in self.columns:
            left_pos = np.cumsum(positive[order])[cuts]
            left_neg = np.cumsum(negative[order])[cuts]

            # Nếu nhánh trái đoán -1, cây sai ở mẫu dương trái và mẫu âm phải.
            error_minus = left_pos + (total_neg - left_neg)
            error_plus = left_neg + (total_pos - left_pos)
            errors = np.minimum(error_minus, error_plus)
            error = errors.min()
            if error >= best_error - TOL:
                continue

            i = np.flatnonzero(errors <= error + TOL)[0]
            label = -1 if error_minus[i] <= error + TOL else 1
            best_stump = Stump(j, float(thresholds[i]), label)
            best_error = error

        return best_stump


@dataclass(frozen=True)
class Round:
    stump: Stump
    error: float
    alpha: float
    weights_after: np.ndarray


class AdaBoost:
    def __init__(self, variant="standard", n_rounds=101):
        if variant not in ("lecture", "standard"):
            raise ValueError("variant must be 'lecture' or 'standard'")
        if not isinstance(n_rounds, int) or n_rounds < 1:
            raise ValueError("n_rounds must be a positive integer")
        self.variant = variant
        self.n_rounds = n_rounds

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or not X.size or not np.isfinite(X).all():
            raise ValueError("X must be a nonempty finite matrix")
        if y.shape != (len(X),) or not np.isin(y, [-1, 1]).all():
            raise ValueError("one label in {-1, +1} is required per row")

        search = StumpSearch(X)
        weights = np.full(len(y), 1 / len(y))
        self.rounds_ = []
        self.n_features_ = X.shape[1]

        for _ in range(self.n_rounds):
            stump = search.best(y, weights)
            prediction = stump.predict(X)
            wrong = prediction != y
            error = float(weights[wrong].sum())

            if self.variant == "lecture":
                alpha = 1.0
                weights[wrong] *= 2
            elif error >= 0.5 - TOL:
                break
            elif error == 0:
                # Cây hoàn hảo quyết định kết quả, tránh tính log(1/0).
                alpha = 1 + sum(r.alpha for r in self.rounds_)
                self.rounds_.append(Round(stump, error, alpha, weights))
                break
            else:
                alpha = 0.5 * np.log((1 - error) / error)
                weights *= np.exp(-alpha * y * prediction)

            weights /= weights.sum()
            self.rounds_.append(Round(stump, error, alpha, weights.copy()))

        return self

    def _votes(self, X, uniform=False):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_ or not np.isfinite(X).all():
            raise ValueError("invalid prediction matrix")
        for step in self.rounds_:
            alpha = 1 if uniform else step.alpha
            yield alpha * step.stump.predict(X)

    def predict(self, X):
        scores = sum(self._votes(X), np.zeros(len(X)))
        return np.where(scores > 0, 1, -1)

    def staged_predict(self, X, *, uniform=False):
        scores = np.zeros(len(X))
        for vote in self._votes(X, uniform):
            scores += vote
            yield np.where(scores > 0, 1, -1)
