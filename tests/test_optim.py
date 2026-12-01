import numpy as np
import torch
from astergrad.tensor import Tensor
from astergrad.nn import Linear, ReLU, Sequential
from astergrad.functional import cross_entropy
from astergrad.optim import SGD


def test_sgd_step_matches_pytorch():
    w_np = np.random.randn(4, 3)
    grad_np = np.random.randn(4, 3)

    w = Tensor(w_np.copy())
    w.grad = grad_np.copy()
    SGD([w], lr=0.1).step()

    wt = torch.tensor(w_np.copy(), requires_grad=True)
    wt.grad = torch.tensor(grad_np.copy())
    torch.optim.SGD([wt], lr=0.1).step()

    assert np.allclose(w.data, wt.detach().numpy())


def test_sgd_reduces_loss():
    np.random.seed(0)
    x = Tensor(np.random.randn(16, 5))
    y = np.random.randint(0, 3, size=16)

    model = Sequential(Linear(5, 32), ReLU(), Linear(32, 3))
    opt = SGD(model.parameters(), lr=0.1)

    first = cross_entropy(model(x), y).data.item()
    for _ in range(50):
        loss = cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    assert loss.data.item() < first