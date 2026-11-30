import numpy as np
import torch
from astergrad.tensor import Tensor
from astergrad.nn import Linear, ReLU, Sequential


def copy_weights(layer, torch_layer):
    # torch stores weights as (out, in), astergrad as (in, out)
    with torch.no_grad():
        torch_layer.weight.copy_(torch.tensor(layer.weight.data.T))
        torch_layer.bias.copy_(torch.tensor(layer.bias.data))


def test_linear():
    lin = Linear(5, 3)
    lin_t = torch.nn.Linear(5, 3, dtype=torch.float64)
    copy_weights(lin, lin_t)

    x_np = np.random.randn(4, 5)
    w_np = np.random.randn(4, 3)

    x = Tensor(x_np)
    out = lin(x)
    (out * Tensor(w_np)).sum().backward()

    xt = torch.tensor(x_np, requires_grad=True)
    out_t = lin_t(xt)
    (out_t * torch.tensor(w_np)).sum().backward()

    assert np.allclose(out.data, out_t.detach().numpy())
    assert np.allclose(lin.weight.grad, lin_t.weight.grad.numpy().T)
    assert np.allclose(lin.bias.grad, lin_t.bias.grad.numpy())
    assert np.allclose(x.grad, xt.grad.numpy())


def test_linear_no_bias():
    lin = Linear(5, 3, bias=False)
    out = lin(Tensor(np.random.randn(4, 5)))
    assert out.shape == (4, 3)
    assert len(lin.parameters()) == 1


def test_sequential():
    model = Sequential(Linear(5, 4), ReLU(), Linear(4, 3))
    model_t = torch.nn.Sequential(
        torch.nn.Linear(5, 4, dtype=torch.float64),
        torch.nn.ReLU(),
        torch.nn.Linear(4, 3, dtype=torch.float64),
    )
    copy_weights(model.layers[0], model_t[0])
    copy_weights(model.layers[2], model_t[2])

    x_np = np.random.randn(6, 5)
    w_np = np.random.randn(6, 3)

    out = model(Tensor(x_np))
    (out * Tensor(w_np)).sum().backward()

    out_t = model_t(torch.tensor(x_np))
    (out_t * torch.tensor(w_np)).sum().backward()

    assert np.allclose(out.data, out_t.detach().numpy())
    for i in [0, 2]:
        assert np.allclose(model.layers[i].weight.grad, model_t[i].weight.grad.numpy().T)
        assert np.allclose(model.layers[i].bias.grad, model_t[i].bias.grad.numpy())


def test_parameters():
    model = Sequential(Linear(784, 128), ReLU(), Linear(128, 10))
    params = model.parameters()
    assert len(params) == 4
    assert [p.shape for p in params] == [(784, 128), (128,), (128, 10), (10,)]


def test_zero_grad():
    model = Sequential(Linear(5, 4), ReLU(), Linear(4, 3))
    model(Tensor(np.random.randn(6, 5))).sum().backward()
    model.zero_grad()
    for p in model.parameters():
        assert np.all(p.grad == 0)