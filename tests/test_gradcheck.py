import numpy as np
from astergrad.tensor import Tensor

rng = np.random.default_rng(0)


# the gradient checker 

def numerical_grad(f, x_np, h=1e-5):
    """Estimate df/dx by nudging each element of x up and down by h."""
    x = np.array(x_np, dtype=float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        idx = np.unravel_index(i, x.shape)
        original = x[idx]

        x[idx] = original + h
        f_plus = f(Tensor(x)).data

        x[idx] = original - h
        f_minus = f(Tensor(x)).data

        x[idx] = original
        grad[idx] = (f_plus - f_minus) / (2 * h)
    return grad


def analytic_grad(f, x_np):
    """The gradient your library computes with backward()."""
    x = Tensor(x_np)
    f(x).backward()
    return x.grad


def relative_error(a, b):
    """How different two gradient arrays are, relative to their size."""
    return np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12)


def gradcheck(f, x_np, tol=1e-6):
    num = numerical_grad(f, x_np)
    ana = analytic_grad(f, x_np)
    err = relative_error(num, ana)
    assert err < tol, f"relative error {err:.2e} is above {tol}"


# one test per operation 
# Each f takes one Tensor and returns a single number.
# Multiplying by a random W before summing makes the check stronger.

def test_gradcheck_add():
    A = rng.standard_normal((3, 4))
    b = rng.standard_normal(4)              # broadcast across the 3 rows
    W = rng.standard_normal((3, 4))
    gradcheck(lambda x: ((x + Tensor(b)) * Tensor(W)).sum(), A)   # w.r.t. A
    gradcheck(lambda x: ((Tensor(A) + x) * Tensor(W)).sum(), b)   # w.r.t. b (tests unbroadcast)


def test_gradcheck_mul():
    A = rng.standard_normal((3, 4))
    s = rng.standard_normal(4)
    W = rng.standard_normal((3, 4))
    gradcheck(lambda x: ((x * Tensor(s)) * Tensor(W)).sum(), A)
    gradcheck(lambda x: ((Tensor(A) * x) * Tensor(W)).sum(), s)


def test_gradcheck_matmul():
    A = rng.standard_normal((3, 4))
    B = rng.standard_normal((4, 2))
    W = rng.standard_normal((3, 2))
    gradcheck(lambda x: ((x @ Tensor(B)) * Tensor(W)).sum(), A)
    gradcheck(lambda x: ((Tensor(A) @ x) * Tensor(W)).sum(), B)


def test_gradcheck_exp():
    A = rng.standard_normal((3, 4))
    W = rng.standard_normal((3, 4))
    gradcheck(lambda x: (x.exp() * Tensor(W)).sum(), A)


def test_gradcheck_log():
    A = rng.uniform(0.5, 2.0, (3, 4))       # positive only: log needs x > 0
    W = rng.standard_normal((3, 4))
    gradcheck(lambda x: (x.log() * Tensor(W)).sum(), A)


def test_gradcheck_mean():
    A = rng.standard_normal((3, 4))
    gradcheck(lambda x: (x.mean(dim=1) ** 2).sum(), A)


def test_gradcheck_log_softmax():
    A = rng.standard_normal((3, 4))
    W = rng.standard_normal((3, 4))
    gradcheck(lambda x: (x.log_softmax(dim=1) * Tensor(W)).sum(), A)