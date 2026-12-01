import numpy as np
from .tensor import Tensor

def cross_entropy(logits, target):

    target = np.asarray(getattr(target, "data", target)).astype(int)
    shape = logits.shape[1]
    logprobs = logits.log_softmax(dim = 1)
    mask = Tensor(np.eye(shape)[target])
    out = logprobs * mask
    picked = out.sum(dim = 1)
    return -(picked).mean()

def mse_loss(pred, target):
    return ((pred - target)**2).mean()