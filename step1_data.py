
import numpy as np


def load_data(dataset="digits", test_fraction=0.2, seed=42):
    from sklearn.datasets import load_digits, fetch_openml

    if dataset == "digits":
        d = load_digits()
        X = d.data / 16.0          # pixel values are 0-16, scale to 0-1
        y = d.target
    elif dataset == "mnist":
        d = fetch_openml("mnist_784", version=1, as_frame=False)
        X = d.data / 255.0         # pixel values are 0-255, scale to 0-1
        y = d.target.astype(int)
    else:
        raise ValueError("dataset must be 'digits' or 'mnist'")

    # Why scale to 0-1? Small, similar-sized numbers make training stable.

    # Shuffle, then split: most data to LEARN from (train),
    # the rest kept hidden to TEST on (the model never sees it while learning).
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    X, y = X[order], y[order]

    n_test = int(len(X) * test_fraction)
    X_test, y_test = X[:n_test], y[:n_test]
    X_train, y_train = X[n_test:], y[n_test:]
    return X_train, y_train, X_test, y_test


def one_hot(y, num_classes=10):
    """
    Turn label 3 into [0,0,0,1,0,0,0,0,0,0].
    The network outputs 10 numbers (one per digit), so the answer
    must be in the same shape to compare against.
    """
    out = np.zeros((len(y), num_classes))
    out[np.arange(len(y)), y] = 1
    return out


if __name__ == "__main__":
    # Run this file by itself to check the data loads: python step1_data.py
    X_train, y_train, X_test, y_test = load_data("digits")
    print("Train images:", X_train.shape)   # (rows = images, columns = pixels)
    print("Test images :", X_test.shape)
    print("First label :", y_train[0], "->", one_hot(y_train[:1])[0])
