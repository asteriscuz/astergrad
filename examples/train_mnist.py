"""Train a small MLP on MNIST using astergrad."""
import os
import time

import numpy as np

from astergrad.tensor import Tensor
from astergrad.nn import Linear, ReLU, Sequential
from astergrad.functional import cross_entropy
from astergrad.optim import SGD
from astergrad.data import DataLoader

DATA_PATH = "data/mnist.npz"
WEIGHTS_PATH = "weights/mnist_mlp.npz"
HISTORY_PATH = "results/astergrad_history.npz"

EPOCHS = 3
BATCH_SIZE = 64
LR = 0.1
SEED = 0


def load_mnist(path=DATA_PATH):
    if not os.path.exists(path):
        from sklearn.datasets import fetch_openml
        print("downloading MNIST (first run only)...")
        mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        X = mnist.data.astype(np.float32) / 255.0
        y = mnist.target.astype(int)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, X_train=X[:60000], y_train=y[:60000],
                            X_test=X[60000:], y_test=y[60000:])
    d = np.load(path)
    return d["X_train"], d["y_train"], d["X_test"], d["y_test"]


def accuracy(model, X, y):
    logits = model(Tensor(X))
    preds = np.argmax(logits.data, axis=1)
    return (preds == y).mean()


def main():
    np.random.seed(SEED)

    X_train, y_train, X_test, y_test = load_mnist()
    print(f"train: {X_train.shape}, test: {X_test.shape}")

    model = Sequential(Linear(784, 128), ReLU(), Linear(128, 10))
    opt = SGD(model.parameters(), lr=LR)
    loader = DataLoader(X_train, y_train, batch_size=BATCH_SIZE, shuffle=True)

    batch_losses = []
    epoch_losses, epoch_accs, epoch_times = [], [], []

    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        losses = []

        for xb, yb in loader:
            loss = cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        elapsed = time.time() - start
        acc = accuracy(model, X_test, y_test)

        batch_losses.extend(losses)
        epoch_losses.append(np.mean(losses))
        epoch_accs.append(acc)
        epoch_times.append(elapsed)

        print(f"epoch {epoch}: loss {np.mean(losses):.4f} | "
              f"test acc {acc:.2%} | {elapsed:.1f}s")

    os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
    np.savez(WEIGHTS_PATH, **{f"param_{i}": p.data
                              for i, p in enumerate(model.parameters())})

    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    np.savez(HISTORY_PATH,
             batch_losses=np.array(batch_losses),
             epoch_losses=np.array(epoch_losses),
             epoch_accs=np.array(epoch_accs),
             epoch_times=np.array(epoch_times))

    print(f"saved weights to {WEIGHTS_PATH}")
    print(f"saved training history to {HISTORY_PATH}")


if __name__ == "__main__":
    main()