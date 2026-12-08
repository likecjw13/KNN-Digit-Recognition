
import numpy as np


class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=np.float32)
        self.y_train = np.asarray(y, dtype=int)

        # 提前计算训练样本的平方和
        self.train_norm = np.sum(
            self.X_train ** 2, axis=1
        )

    def get_neighbors(self, x):
        x = np.asarray(x, dtype=np.float32)

        # 优化欧氏距离计算
        distances_squared = (
            self.train_norm
            + np.dot(x, x)
            - 2 * (self.X_train @ x)
        )

        distances_squared = np.maximum(
            distances_squared, 0
        )

        k = max(1, min(self.k, len(self.X_train)))

        indices = np.argpartition(
            distances_squared, k - 1
        )[:k]

        indices = indices[
            np.argsort(distances_squared[indices])
        ]

        distances = np.sqrt(
            distances_squared[indices]
        )

        return indices, distances

    def predict_proba(self, x):
        indices, distances = self.get_neighbors(x)

        labels = self.y_train[indices]

        # 距离越近，投票权重越大
        exact = distances < 1e-6

        if np.any(exact):
            weights = exact.astype(np.float32)
        else:
            weights = 1.0 / (distances + 1e-6)

        scores = np.zeros(10, dtype=np.float32)

        for label, weight in zip(labels, weights):
            scores[label] += weight

        # 归一化加权投票得分
        scores /= scores.sum()

        return scores

    def predict_one(self, x):
        scores = self.predict_proba(x)

        return int(np.argmax(scores))

    def predict_top3(self, x):
        scores = self.predict_proba(x)

        indices = np.argsort(-scores)[:3]

        return [
            (int(i), float(scores[i]))
            for i in indices
        ]

    def predict(self, X):
        return np.array([
            self.predict_one(x) for x in X
        ])
