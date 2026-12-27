"""AdaBoost nhị phân. Nhãn và dự đoán nội bộ đều thuộc {-1, +1}."""

from dataclasses import dataclass
from math import log

import numpy as np


@dataclass(frozen=True)
class Stump:
    feature: int
    threshold: float
    left_label: int

    def predict(self, X):
        left = X[:, self.feature] <= self.threshold
        return np.where(left, self.left_label, -self.left_label)


class StumpSearch:
    """Sắp xếp một lần, sau đó tìm cây có lỗi có trọng số nhỏ nhất mỗi vòng."""

    def __init__(self, X):
        self.columns = []
        # Khi hòa, ưu tiên cột có chỉ số lớn hơn, rồi ngưỡng nhỏ hơn.
        for j in reversed(range(X.shape[1])):
            order = np.argsort(X[:, j], kind="stable")
            values = X[order, j]
            cuts = np.flatnonzero(values[:-1] < values[1:])
            lo, hi = values[cuts], values[cuts + 1]
            mid = lo / 2 + hi / 2
            # Nếu làm tròn tới hi, dùng lo để vẫn tách được hai giá trị.
            thresholds = np.where(mid < hi, mid, lo)
            # Ngưỡng vô cùng cho phép xét cả hai dự đoán hằng.
            self.columns.append((j, order, np.append(cuts, len(X) - 1),
                                 np.append(thresholds, np.inf)))

    def best(self, y, weights):
        signed = weights * y
        neg = weights[y == -1].sum()
        pos = weights[y == 1].sum()
        best_error = np.inf
        best_stump = None
        tol = 1e-12  # Bỏ qua nhiễu làm tròn khi hai cách chia hòa nhau.
        for j, order, cuts, thresholds in self.columns:
            # balance = tổng trọng số dương trừ tổng trọng số âm ở bên trái.
            balance = np.cumsum(signed[order])[cuts]
            # Nếu nhánh trái đoán -1 thì sai ở mẫu dương trái và mẫu âm phải.
            errors = np.column_stack((neg + balance, pos - balance))
            minimum = errors.min()
            if minimum < best_error - tol:
                k = np.flatnonzero(errors <= minimum + tol)[0]
                idx, side = divmod(int(k), 2)
                best_stump = Stump(j, float(thresholds[idx]), (-1, 1)[side])
                best_error = minimum
        return best_stump


@dataclass(frozen=True)
class Round:
    stump: Stump
    error: float
    alpha: float
    weights_after: np.ndarray


class AdaBoost:
    """Hai quy tắc cập nhật dùng chung một cách tìm cây quyết định một tầng."""

    def __init__(self, variant="standard", n_rounds=101):
        if variant not in ("lecture", "standard"):
            raise ValueError("variant must be 'lecture' or 'standard'")
        if not isinstance(n_rounds, int) or n_rounds < 1:
            raise ValueError("n_rounds must be a positive integer")
        self.variant = variant
        self.n_rounds = n_rounds

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        if X.ndim != 2 or not X.size or not np.isfinite(X).all():
            raise ValueError("X must be a nonempty finite matrix")
        if y.shape != (len(X),) or not np.isin(y, [-1, 1]).all():
            raise ValueError("one label in {-1, +1} is required per row")

        search = StumpSearch(X)
        weights = np.full(len(y), 1.0 / len(y))
        self.rounds_ = []
        self.n_features_ = X.shape[1]
        for _ in range(self.n_rounds):
            stump = search.best(y, weights)
            wrong = stump.predict(X) != y
            error = float(weights[wrong].sum())

            if self.variant == "lecture":
                # Trang 24: nhân đôi ở mẫu sai, mỗi cây một phiếu.
                alpha = 1.0
                factor = 2.0
            else:
                if error >= 0.5 - 1e-12:
                    break
                if error == 0:
                    # Giới hạn alpha -> +vô cùng: cây hoàn hảo quyết định kết quả.
                    alpha = 1.0 + sum(r.alpha for r in self.rounds_)
                    self.rounds_.append(Round(stump, error, alpha, weights))
                    break
                factor = (1 - error) / error
                alpha = 0.5 * log(factor)

            # Nhân riêng mẫu sai với exp(2*alpha) ở bản chuẩn tương đương
            # nhân mọi mẫu với exp(-alpha*y*h) rồi chuẩn hóa.
            weights = weights * np.where(wrong, factor, 1.0)
            weights /= weights.sum()
            self.rounds_.append(Round(stump, error, alpha, weights))
        return self

    def staged_predict(self, X, *, uniform=False):
        """Dự đoán sau từng vòng. uniform=True để tách tác động của lá phiếu."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_ or not np.isfinite(X).all():
            raise ValueError("invalid prediction matrix")
        scores = np.zeros(len(X))
        for step in self.rounds_:
            vote = 1.0 if uniform else step.alpha
            scores += vote * step.stump.predict(X)
            yield np.where(scores > 0, 1, -1)

    def predict(self, X):
        # Hòa phiếu (kể cả khi chưa có cây hữu ích) trả về -1.
        prediction = np.full(len(X), -1)
        for stage in self.staged_predict(X):
            prediction = stage
        return prediction
