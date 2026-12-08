"""Two-layer ReLU network implemented from scratch in NumPy."""

import numpy as np

from .linear import softmax


def init(D, H, seed=0):
    r = np.random.default_rng(seed)
    return {'W1': r.normal(0, np.sqrt(2 / D), (D, H)), 'b1': np.zeros(H),
            'W2': r.normal(0, np.sqrt(1 / H), (H, 3)), 'b2': np.zeros(3)}


def forward(P, X):
    Z1 = X @ P['W1'] + P['b1']
    A1 = np.maximum(0, Z1)
    return softmax(A1 @ P['W2'] + P['b2']), Z1, A1


def loss_grad(P, X, y, l2=1e-4):
    N = X.shape[0]
    Pr, Z1, A1 = forward(P, X)
    loss = -np.mean(np.log(Pr[np.arange(N), y] + 1e-12)) \
        + 0.5 * l2 * (np.sum(P['W1'] ** 2) + np.sum(P['W2'] ** 2))
    dS = Pr.copy()
    dS[np.arange(N), y] -= 1
    dS /= N
    dZ1 = (dS @ P['W2'].T) * (Z1 > 0)
    return loss, {'W2': A1.T @ dS + l2 * P['W2'], 'b2': dS.sum(0),
                  'W1': X.T @ dZ1 + l2 * P['W1'], 'b1': dZ1.sum(0)}


def fit(X, y, H=64, lr=0.5, epochs=150, batch=32, seed=0):
    """Mini-batch SGD. Returns (params, per-epoch training loss)."""
    r = np.random.default_rng(seed + 1000)
    P = init(X.shape[1], H, seed=seed)
    hist = []
    for _ in range(epochs):
        idx = r.permutation(X.shape[0])
        for s in range(0, X.shape[0], batch):
            i = idx[s:s + batch]
            _, g = loss_grad(P, X[i], y[i])
            for k in P:
                P[k] -= lr * g[k]
        hist.append(float(loss_grad(P, X, y)[0]))
    return P, hist


def predict(P, X):
    return forward(P, X)[0].argmax(1)
