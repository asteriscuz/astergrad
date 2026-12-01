"""Train the MLP on MNIST with astergrad and with PyTorch, and compare."""
import os
import time

import numpy as np
import torch
import matplotlib.pyplot as plt

from astergrad.tensor import Tensor
from astergrad.nn import Linear, ReLU, Sequential
from astergrad.functional import cross_entropy
from astergrad.optim import SGD
from astergrad.data import DataLoader

from train_mnist import load_mnist

EPOCHS = 3
BATCH_SIZE = 64
LR = 0.1
SEED = 0


def make_models():
    # build our model, then copy its starting weights into an identical PyTorch model
    np.random.seed(SEED)
    ours = Sequential(Linear(784, 128), ReLU(), Linear(128, 10))

    theirs = torch.nn.Sequential(
        torch.nn.Linear(784, 128, dtype=torch.float64),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 10, dtype=torch.float64),
    )
    with torch.no_grad():
        for i in [0, 2]:
            # torch stores weights as (out, in), astergrad as (in, out)
            theirs[i].weight.copy_(torch.tensor(ours.layers[i].weight.data.T))
            theirs[i].bias.copy_(torch.tensor(ours.layers[i].bias.data))
    return ours, theirs


def new_history():
    return {"batch_losses": [], "epoch_losses": [], "accs": [], "times": []}


def train_astergrad(model, X, y, X_test, y_test, orders):
    opt = SGD(model.parameters(), lr=LR)
    history = new_history()

    for order in orders:
        loader = DataLoader(X[order], y[order], batch_size=BATCH_SIZE, shuffle=False)
        losses = []
        start = time.time()
        for xb, yb in loader:
            loss = cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history["times"].append(time.time() - start)

        preds = np.argmax(model(Tensor(X_test)).data, axis=1)
        history["accs"].append((preds == y_test).mean())
        history["batch_losses"].extend(losses)
        history["epoch_losses"].append(np.mean(losses))
    return history


def train_pytorch(model, X, y, X_test, y_test, orders):
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    loss_fn = torch.nn.CrossEntropyLoss()
    X_t = torch.tensor(X, dtype=torch.float64)
    y_t = torch.tensor(y)
    X_test_t = torch.tensor(X_test, dtype=torch.float64)
    history = new_history()

    for order in orders:
        order_t = torch.tensor(order)
        X_ord, y_ord = X_t[order_t], y_t[order_t]
        losses = []
        start = time.time()
        for s in range(0, len(X_ord), BATCH_SIZE):
            xb, yb = X_ord[s:s + BATCH_SIZE], y_ord[s:s + BATCH_SIZE]
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        history["times"].append(time.time() - start)

        with torch.no_grad():
            preds = model(X_test_t).argmax(dim=1).numpy()
        history["accs"].append((preds == y_test).mean())
        history["batch_losses"].extend(losses)
        history["epoch_losses"].append(np.mean(losses))
    return history


def smooth(values, k=50):
    # moving average, so the loss curves are readable
    return np.convolve(values, np.ones(k) / k, mode="valid")


def main():
    X_train, y_train, X_test, y_test = load_mnist()

    # one shuffled order per epoch, shared by both libraries
    rng = np.random.default_rng(SEED)
    orders = [rng.permutation(len(X_train)) for _ in range(EPOCHS)]

    ours, theirs = make_models()

    print("training astergrad...")
    hist_a = train_astergrad(ours, X_train, y_train, X_test, y_test, orders)
    print("training pytorch...")
    hist_p = train_pytorch(theirs, X_train, y_train, X_test, y_test, orders)

    print(f"\nfirst batch loss: astergrad {hist_a['batch_losses'][0]:.6f}, "
          f"pytorch {hist_p['batch_losses'][0]:.6f}")

    for e in range(EPOCHS):
        print(f"epoch {e + 1}: "
              f"astergrad loss {hist_a['epoch_losses'][e]:.4f} acc {hist_a['accs'][e]:.2%} "
              f"{hist_a['times'][e]:.1f}s | "
              f"pytorch loss {hist_p['epoch_losses'][e]:.4f} acc {hist_p['accs'][e]:.2%} "
              f"{hist_p['times'][e]:.1f}s")

    t_a, t_p = np.mean(hist_a["times"]), np.mean(hist_p["times"])
    table = (
        "| | astergrad | PyTorch |\n"
        "|---|---|---|\n"
        f"| Final test accuracy | {hist_a['accs'][-1]:.2%} | {hist_p['accs'][-1]:.2%} |\n"
        f"| Final epoch loss | {hist_a['epoch_losses'][-1]:.4f} | {hist_p['epoch_losses'][-1]:.4f} |\n"
        f"| Avg time per epoch | {t_a:.2f}s | {t_p:.2f}s |\n"
        f"| Relative speed | {t_a / t_p:.1f}x slower | 1x |\n"
    )
    print("\n" + table)

    os.makedirs("results", exist_ok=True)
    with open("results/comparison.md", "w") as f:
        f.write(f"MLP 784-128-10, SGD lr={LR}, batch {BATCH_SIZE}, {EPOCHS} epochs, float64\n\n")
        f.write(table)

    plt.figure(figsize=(8, 4.5))
    plt.plot(smooth(hist_a["batch_losses"]), label="astergrad")
    plt.plot(smooth(hist_p["batch_losses"]), label="PyTorch", linestyle="--")
    plt.xlabel("training step (batch)")
    plt.ylabel("training loss (moving average)")
    plt.title("MNIST MLP: astergrad vs PyTorch, same weights and batch order")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/loss_curves.png", dpi=150)
    print("saved results/comparison.md and results/loss_curves.png")


if __name__ == "__main__":
    main()