import numpy as np


class SGD:
    def __init__(self, params, lr = 0.001):
        self.params = list(params)
        self.lr = lr


    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)

    def step(self):
        for p in self.params:
            p.data -= self.lr * p.grad