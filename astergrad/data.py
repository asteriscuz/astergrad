import math
import numpy as np
from .tensor import Tensor


class DataLoader:
    def __init__(self, X, y, batch_size=64, shuffle=True):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        n = len(self.X)
        idx = np.random.permutation(n) if self.shuffle else np.arange(n)
        for start in range(0, n, self.batch_size):
            chunk = idx[start : start + self.batch_size]
            yield Tensor(self.X[chunk]), self.y[chunk]

    def __len__(self):
        return math.ceil(len(self.X) / self.batch_size)