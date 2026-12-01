import numpy as np
import torch
import torch.nn.functional as F
from astergrad.tensor import Tensor
from astergrad.functional import cross_entropy, mse_loss


def test_cross_entropy():
    logits_np = np.random.randn(8, 10)
    target = np.random.randint(0, 10, size=8)

    logits = Tensor(logits_np)
    loss = cross_entropy(logits, target)
    loss.backward()

    lt = torch.tensor(logits_np, requires_grad=True)
    loss_t = F.cross_entropy(lt, torch.tensor(target))
    loss_t.backward()

    assert np.allclose(loss.data, loss_t.item())
    assert np.allclose(logits.grad, lt.grad.numpy())


def test_mse_loss():
    pred_np = np.random.randn(8, 3)
    target_np = np.random.randn(8, 3)

    pred = Tensor(pred_np)
    loss = mse_loss(pred, Tensor(target_np))
    loss.backward()

    pt = torch.tensor(pred_np, requires_grad=True)
    loss_t = F.mse_loss(pt, torch.tensor(target_np))
    loss_t.backward()

    assert np.allclose(loss.data, loss_t.item())
    assert np.allclose(pred.grad, pt.grad.numpy())