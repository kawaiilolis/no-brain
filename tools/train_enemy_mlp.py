"""Train the tiny 8 -> 24 -> 16 -> 4 enemy-policy MLP imitating the FSM rules.

Only numpy is needed (no PyTorch / ONNX / DirectML): the training runs offline
on the CPU, once, and the resulting 684 weights are pasted as constants into
src/main.cpp (`kMlpWeights`). The shipped weights were produced by this script
with the seed below (validation accuracy ~99.4 % on 30k samples).

Features (8 floats), computed on the CPU and fed to shaders/mlp.comp:
  A: distNorm (dist / detectRadius), angleNorm (atan2(dy, dx) / pi),
     stateTimeNorm (min(stateTime / idleDuration, 2)), playerMoving (0/1)
  B: one-hot current enemy state (Idle, Patrol, Chase, Attack)

Target: the next state of the FSM transition table in src/game.cpp
(attackRadius = 0.55, detectRadius = 1.0, Idle timeout at stateTimeNorm = 1.0).
Note that the target does not depend on angleNorm / playerMoving; those two
inputs are still fed in so a future policy trained on richer targets (or a
learned attack direction) can use them without changing the network shape.

Usage:
    python tools/train_enemy_mlp.py

Writes tools/enemy_mlp_weights.txt in the flat layout expected by mlp.comp:
  W1 [24][8] neuron-major, b1 [24], W2 [16][24], b2 [16], W3 [4][16], b3 [4].
"""
from pathlib import Path

import numpy as np

SEED = 0xC0FFEE
IN, H1, H2, OUT = 8, 24, 16, 4
ATTACK_D = 0.55
DETECT_D = 1.0
STEPS = 12000
BATCH = 256
LR = 3e-3


def make_data(rng, n):
    # Current state one-hot.
    s = rng.integers(0, OUT, size=n)
    # Distance: broad uniform + focus near the two thresholds.
    d = rng.uniform(0.0, 2.5, size=n)
    m = rng.random(n) < 0.35
    k = rng.integers(0, 2, size=m.sum())
    d[m] = np.where(k == 0, rng.uniform(0.50, 0.60, size=m.sum()),
                    rng.uniform(0.95, 1.05, size=m.sum()))
    d = np.clip(d, 0.0, 2.5)
    # State time: broad + focus near the Idle timeout.
    t = rng.uniform(0.0, 2.0, size=n)
    m = rng.random(n) < 0.30
    t[m] = rng.uniform(0.93, 1.07, size=m.sum())
    angle = rng.uniform(-1.0, 1.0, size=n)
    moving = rng.integers(0, 2, size=n).astype(float)

    X = np.zeros((n, IN), dtype=np.float64)
    X[:, 0] = d
    X[:, 1] = angle
    X[:, 2] = t
    X[:, 3] = moving
    X[np.arange(n), 4 + s] = 1.0

    # FSM next-state table (same order as EnemyState: Idle, Patrol, Chase, Attack).
    y = np.zeros(n, dtype=np.int64)
    idle = s == 0
    patrol = s == 1
    chase = s == 2
    attack = s == 3
    y[idle & (d <= ATTACK_D)] = 3
    y[idle & (d > ATTACK_D) & (d <= DETECT_D)] = 2
    y[idle & (d > DETECT_D) & (t >= 1.0)] = 1
    y[idle & (d > DETECT_D) & (t < 1.0)] = 0
    y[patrol & (d <= ATTACK_D)] = 3
    y[patrol & (d > ATTACK_D) & (d <= DETECT_D)] = 2
    y[patrol & (d > DETECT_D)] = 1
    y[chase & (d <= ATTACK_D)] = 3
    y[chase & (d > ATTACK_D) & (d <= DETECT_D)] = 2
    y[chase & (d > DETECT_D)] = 1
    y[attack & (d > DETECT_D)] = 1
    y[attack & (d > ATTACK_D) & (d <= DETECT_D)] = 2
    y[attack & (d <= ATTACK_D)] = 3
    return X, y


def init_w(rng, fan_in, fan_out):
    # He init is standard for ReLU.
    return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))


def forward(X, p):
    W1, b1, W2, b2, W3, b3 = p
    z1 = X @ W1 + b1
    h1 = np.maximum(z1, 0.0)
    z2 = h1 @ W2 + b2
    h2 = np.maximum(z2, 0.0)
    logits = h2 @ W3 + b3
    return h1, h2, logits


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train(rng, X, y, steps=STEPS, batch=BATCH, lr=LR):
    W1 = init_w(rng, IN, H1)
    b1 = np.zeros(H1)
    W2 = init_w(rng, H1, H2)
    b2 = np.zeros(H2)
    W3 = init_w(rng, H2, OUT)
    b3 = np.zeros(OUT)
    p = [W1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(v) for v in p]  # Adam first moment
    v = [np.zeros_like(v) for v in p]  # Adam second moment
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n = X.shape[0]
    for step in range(1, steps + 1):
        idx = rng.integers(0, n, size=batch)
        xb, yb = X[idx], y[idx]
        W1, b1, W2, b2, W3, b3 = p
        z1 = xb @ W1 + b1
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ W2 + b2
        h2 = np.maximum(z2, 0.0)
        logits = h2 @ W3 + b3
        probs = softmax(logits)
        dlogits = probs
        dlogits[np.arange(batch), yb] -= 1.0
        dlogits /= batch
        gW3 = h2.T @ dlogits
        gb3 = dlogits.sum(axis=0)
        dh2 = dlogits @ W3.T
        dz2 = dh2 * (z2 > 0.0)
        gW2 = h1.T @ dz2
        gb2 = dz2.sum(axis=0)
        dh1 = dz2 @ W2.T
        dz1 = dh1 * (z1 > 0.0)
        gW1 = xb.T @ dz1
        gb1 = dz1.sum(axis=0)
        grads = [gW1, gb1, gW2, gb2, gW3, gb3]
        cur_lr = lr * (0.5 * (1.0 + np.cos(np.pi * step / steps)) * 0.9 + 0.1)
        for i in range(len(p)):
            m[i] = beta1 * m[i] + (1 - beta1) * grads[i]
            v[i] = beta2 * v[i] + (1 - beta2) * (grads[i] ** 2)
            mh = m[i] / (1 - beta1 ** step)
            vh = v[i] / (1 - beta2 ** step)
            p[i] -= cur_lr * mh / (np.sqrt(vh) + eps)
    return p


def main():
    rng = np.random.default_rng(SEED)
    Xtr, ytr = make_data(rng, 120000)
    Xva, yva = make_data(rng, 30000)
    p = train(rng, Xtr, ytr)
    _, _, logits = forward(Xva, p)
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    acc = (pred == yva).mean()
    print(f"validation accuracy: {acc:.4f} ({(pred == yva).sum()}/{yva.size})")

    # Sanity grid around the decision thresholds (Idle policy, then Patrol).
    W1, b1, W2, b2, W3, b3 = p
    print("threshold grid (Idle state, t = stateTimeNorm):")
    for d in (0.50, 0.54, 0.56, 0.60, 0.95, 0.99, 1.01, 1.05):
        for t in (0.8, 0.98, 1.02, 1.2):
            x = np.array([[d, 0.3, t, 1.0, 1.0, 0.0, 0.0, 0.0]])
            pr = softmax(forward(x, p)[2])[0]
            print(f"  Idle d={d:.2f} t={t:.2f} -> {pr.argmax()} {np.round(pr, 3)}")
    for d in (0.50, 0.54, 0.56, 0.60, 0.95, 0.99, 1.01, 1.05):
        x = np.array([[d, -0.7, 0.4, 0.0, 0.0, 1.0, 0.0, 0.0]])
        pr = softmax(forward(x, p)[2])[0]
        print(f"  Patrol d={d:.2f} -> {pr.argmax()} {np.round(pr, 3)}")

    # Pack weights in the flat layout expected by mlp.comp:
    # W1 row-major [H1][IN] (neuron-major), b1, W2 [H2][H1], b2, W3 [OUT][H2], b3.
    flat = np.concatenate([
        W1.T.reshape(-1), b1,
        W2.T.reshape(-1), b2,
        W3.T.reshape(-1), b3,
    ])
    print(f"param count: {flat.size}, min/max: {flat.min():.4f}/{flat.max():.4f}")
    out_path = Path(__file__).resolve().with_name("enemy_mlp_weights.txt")
    np.savetxt(out_path, flat, fmt="%.9g")
    print(f"wrote {out_path} ({flat.size} floats)")


if __name__ == "__main__":
    main()
