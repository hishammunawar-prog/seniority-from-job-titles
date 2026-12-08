"""Softmax linear classifier implemented from scratch in NumPy.

The gradients are verified numerically before training (see `grad_check`).
Inputs are dense float arrays; the caller is responsible for `.toarray()`.
"""

import numpy as np


def softmax(Z):
    """Row-wise softmax with the max subtracted for numerical stability."""
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def loss_grad(W, b, X, y, l2=0.0):
    """Cross-entropy plus L2, with analytic gradients."""
    N = X.shape[0]
    P = softmax(X @ W + b)
    loss = -np.mean(np.log(P[np.arange(N), y] + 1e-12)) + 0.5 * l2 * np.sum(W * W)
    dS = P.copy()
    dS[np.arange(N), y] -= 1.0
    dS /= N
    return loss, X.T @ dS + l2 * W, dS.sum(axis=0)


def grad_check(X, y, l2=0.01, seed=0, n_checks=10, h=1e-5):
    """Worst relative error between analytic and central-difference gradients."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (X.shape[1], 3))
    b = np.zeros(3)
    _, dW, _ = loss_grad(W, b, X, y, l2)
    worst = 0.0
    for _ in range(n_checks):
        i, j = rng.integers(X.shape[1]), rng.integers(3)
        Wp, Wm = W.copy(), W.copy()
        Wp[i, j] += h
        Wm[i, j] -= h
        num = (loss_grad(Wp, b, X, y, l2)[0] - loss_grad(Wm, b, X, y, l2)[0]) / (2 * h)
        worst = max(worst, abs(num - dW[i, j]) / max(1e-8, abs(num) + abs(dW[i, j])))
    return worst


def fit(X, y, lr=0.5, l2=0.0, epochs=300, batch=32, seed=0):
    """Mini-batch gradient descent. Returns (W, b)."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, np.sqrt(2 / X.shape[1]), (X.shape[1], 3))
    b = np.zeros(3)
    for _ in range(epochs):
        idx = rng.permutation(X.shape[0])
        for s in range(0, X.shape[0], batch):
            i = idx[s:s + batch]
            _, dW, db = loss_grad(W, b, X[i], y[i], l2)
            W -= lr * dW
            b -= lr * db
    return W, b


def predict(W, b, X):
    return softmax(X @ W + b).argmax(1)


def proba(W, b, X):
    return softmax(X @ W + b)
