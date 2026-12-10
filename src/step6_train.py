"""Step 6: train NadiNet (1-D CNN, ~11k params) with an event-wise held-out test set."""
import os, json
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)
rng = np.random.default_rng(0)
os.makedirs("results", exist_ok=True)
CLASSES = ["noise", "debris_flow", "earthquake"]

d = np.load(os.path.join("data", "dataset_v2.npz"))
X, y, ev = d["X"], d["y"], d["event"]

std = X.std(axis=1, keepdims=True) + 1e-6
shape = (X / std).astype(np.float32)
logamp = np.log10(std[:, 0]).astype(np.float32)

# Event-wise split: whole days / whole earthquakes never cross between sets
test = np.isin(ev, ["df_2014-07-12", "noise_2014-07-12"])
val = np.isin(ev, ["df_2014-05-27", "noise_2014-05-27"])
eq_names = np.unique(ev[y == 2]); rng.shuffle(eq_names)
n = len(eq_names)
test |= np.isin(ev, eq_names[: int(0.2 * n)])
val |= np.isin(ev, eq_names[int(0.2 * n): int(0.35 * n)])
train = ~(test | val)

la_mu, la_sd = logamp[train].mean(), logamp[train].std()
logamp = (logamp - la_mu) / la_sd


class NadiNet(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout, k, s=1, pool=4):
            return [nn.Conv1d(cin, cout, k, stride=s, padding=k // 2), nn.BatchNorm1d(cout),
                    nn.ReLU(), nn.MaxPool1d(pool)]
        self.features = nn.Sequential(
            *block(1, 8, 7, s=2), *block(8, 16, 7), *block(16, 32, 7),
            nn.Conv1d(32, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.head = nn.Sequential(nn.Linear(33, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 3))

    def forward(self, x, la):
        f = self.features(x.unsqueeze(1)).squeeze(-1)
        return self.head(torch.cat([f, la.unsqueeze(1)], dim=1))


model = NadiNet()
n_params = sum(p.numel() for p in model.parameters())
counts = np.bincount(y[train], minlength=3)
weights = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32)
loss_fn = nn.CrossEntropyLoss(weight=weights)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)


def batches(idx, bs, aug):
    idx = rng.permutation(idx) if aug else idx
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        xs, la = shape[b].copy(), logamp[b].copy()
        if aug:
            for j in range(len(b)):
                xs[j] = np.roll(xs[j], rng.integers(-1000, 1000))
            xs += 0.05 * rng.standard_normal(xs.shape).astype(np.float32)
            la += rng.uniform(-0.3, 0.3, len(b)).astype(np.float32)
        yield torch.from_numpy(xs), torch.from_numpy(la), torch.from_numpy(y[b])


def predict(idx):
    model.eval(); out = []
    with torch.no_grad():
        for xs, la, _ in batches(idx, 256, False):
            out.append(model(xs, la).argmax(1).numpy())
    return np.concatenate(out)


def bal_acc(t, p):
    return np.mean([(p[t == c] == c).mean() for c in range(3) if (t == c).any()])


tr_idx, va_idx, te_idx = np.where(train)[0], np.where(val)[0], np.where(test)[0]
best, hist = -1, []
for epoch in range(25):
    model.train(); tot = 0
    for xs, la, yb in batches(tr_idx, 64, True):
        opt.zero_grad(); loss = loss_fn(model(xs, la), yb); loss.backward(); opt.step()
        tot += loss.item() * len(yb)
    va = bal_acc(y[va_idx], predict(va_idx))
    hist.append((tot / len(tr_idx), va))
    if va > best:
        best = va; torch.save(model.state_dict(), os.path.join("results", "nadinet.pt"))
    print(f"epoch {epoch + 1:2d}  loss {tot / len(tr_idx):.3f}  val_bal_acc {va:.3f}")

model.load_state_dict(torch.load(os.path.join("results", "nadinet.pt")))
p = predict(te_idx); t = y[te_idx]
cm = np.zeros((3, 3), dtype=int)
for a, b in zip(t, p):
    cm[a, b] += 1

recall = {CLASSES[c]: round(float(cm[c, c] / cm[c].sum()), 3) for c in range(3)}
false_alarm = float(((p == 1) & (t != 1)).sum() / (t != 1).sum())
summary = {"params": int(n_params), "train": int(train.sum()), "val": int(val.sum()),
           "test": int(test.sum()), "test_recall": recall,
           "test_false_alarm_rate": round(false_alarm, 4),
           "confusion_matrix_rows_true_cols_pred": cm.tolist(),
           "logamp_mean": float(la_mu), "logamp_std": float(la_sd)}
json.dump(summary, open(os.path.join("results", "summary.json"), "w"), indent=2)

fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Blues")
for i in range(3):
    for j in range(3):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(CLASSES, rotation=20); ax.set_yticklabels(CLASSES)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("Held-out test (2014-07-12 + unseen quakes)")
plt.tight_layout(); plt.savefig(os.path.join("results", "confusion_test.png"), dpi=150); plt.close()

h = np.array(hist)
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].plot(h[:, 0]); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Train loss")
ax[1].plot(h[:, 1]); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Val balanced acc")
plt.tight_layout(); plt.savefig(os.path.join("results", "training.png"), dpi=150); plt.close()

print(f"\nParams: {n_params}   train/val/test: {train.sum()}/{val.sum()}/{test.sum()}")
print("Test recall:", recall)
print(f"Test false-alarm rate (non-debris called debris): {false_alarm:.4f}")
print("Confusion (rows=true, cols=pred):")
print(cm)
