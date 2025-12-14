

import numpy as np
from collections import Counter

class KNN:
    def __init__(self, k=3):
        self.k = k
        self.X_train = None
        self.y_train = None

    
    def _distance(self,a, b):
        return np.sqrt(np.sum((a - b) ** 2))

    def fit(self, X_train, y_train):
        self.X_train = np.asarray(X_train)
        self.y_train = np.asarray(y_train).reshape(-1)

    def _predict_one(self, x):
        dist_label_pairs = []

        for i in range(len(self.X_train)):
            dist = self._distance(x, self.X_train[i])
            dist_label_pairs.append((dist, self.y_train[i]))

        dist_label_pairs.sort(key=lambda p: p[0])

        k_labels = [label for _, label in dist_label_pairs[:self.k]]
        return Counter(k_labels).most_common(1)[0][0]

    def predict(self, X_test):
        preds = []
        for x in X_test:
            preds.append(self._predict_one(x))
        return np.array(preds)


def choose_best_k(X_train_scaled, y_train, X_test_scaled, y_test, accuracy):
    
    k_values = [1,3,5,7,9,11,13,15,17,19,21,25,30,35]
    y_train_np = np.asarray(y_train).reshape(-1)
    y_test_np  = np.asarray(y_test).reshape(-1)

    accuracies = []

    for k in k_values:
        knn = KNN(k=k)
        knn.fit(X_train_scaled, y_train_np)
        preds = knn.predict(X_test_scaled)
        acc = accuracy(preds, y_test_np)
        accuracies.append(acc)

    return k_values, accuracies
