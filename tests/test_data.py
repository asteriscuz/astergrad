import numpy as np
from astergrad.data import DataLoader


def test_batch_count_and_sizes():
    X = np.arange(10).reshape(10, 1)
    y = np.arange(10)
    loader = DataLoader(X, y, batch_size=4, shuffle=False)

    sizes = [len(yb) for _, yb in loader]
    assert len(loader) == 3
    assert sizes == [4, 4, 2]


def test_every_example_once_and_pairs_kept():
    X = np.arange(10).reshape(10, 1) * 100
    y = np.arange(10)
    loader = DataLoader(X, y, batch_size=3, shuffle=True)

    seen = []
    for xb, yb in loader:
        assert np.all(xb.data.ravel() == yb * 100)   # each image still matches its own label
        seen.extend(yb.tolist())
    assert sorted(seen) == list(range(10))           # nothing lost, nothing repeated


def test_shuffle_changes_order():
    X = np.arange(100).reshape(100, 1)
    y = np.arange(100)
    loader = DataLoader(X, y, batch_size=100, shuffle=True)

    first = next(iter(loader))[1]
    second = next(iter(loader))[1]
    assert not np.array_equal(first, second)