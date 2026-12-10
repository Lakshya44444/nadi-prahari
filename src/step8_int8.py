import os, json, time
import numpy as np
import torch
import torch.nn as nn
import nadi_int8 as E

CLASSES = ["noise", "debris_flow", "earthquake"]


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


summ = json.load(open(os.path.join("results", "summary.json")))
d = np.load(os.path.join("data", "dataset_v2.npz"))
X, y, ev = d["X"], d["y"], d["event"]
sd_ = X.std(axis=1, keepdims=True) + 1e-6
shape = (X / sd_).astype(np.float32)
la = ((np.log10(sd_[:, 0]) - summ["logamp_mean"]) / summ["logamp_std"]).astype(np.float32)

rng = np.random.default_rng(0)
test = np.isin(ev, ["df_2014-07-12", "noise_2014-07-12"])
val = np.isin(ev, ["df_2014-05-27", "noise_2014-05-27"])
eq_names = np.unique(ev[y == 2]); rng.shuffle(eq_names)
n = len(eq_names)
test |= np.isin(ev, eq_names[: int(0.2 * n)])
val |= np.isin(ev, eq_names[int(0.2 * n): int(0.35 * n)])
train = ~(test | val)
tr_idx, te_idx = np.where(train)[0], np.where(test)[0]

net = NadiNet()
net.load_state_dict(torch.load(os.path.join("results", "nadinet.pt")))
net.eval()
sd = {k: v.numpy().astype(np.float64) for k, v in net.state_dict().items() if v.dtype.is_floating_point}

layers, fc = E.fold_bn(sd)
with torch.no_grad():
    ref = net(torch.from_numpy(shape[te_idx[:64]]), torch.from_numpy(la[te_idx[:64]])).numpy()
fold_err = float(np.abs(E.forward_float(layers, fc, shape[te_idx[:64]], la[te_idx[:64]]) - ref).max())

calib = np.random.default_rng(1).choice(tr_idx, 400, replace=False)
scales = E.calibrate(layers, fc, shape[calib], la[calib])
m = E.build_int8(layers, fc, scales)


def run(fn, idx):
    out = []
    for i in range(0, len(idx), 128):
        b = idx[i:i + 128]
        out.append(fn(shape[b], la[b]).argmax(1))
    return np.concatenate(out)


p32 = run(lambda a, b: E.forward_float(layers, fc, a, b), te_idx)
p8 = run(lambda a, b: E.forward_int8(m, a, b), te_idx)
t = y[te_idx]


def confusion(tt, pp):
    cm = np.zeros((3, 3), dtype=int)
    for a, b in zip(tt, pp):
        cm[a, b] += 1
    return cm


cm32, cm8 = confusion(t, p32), confusion(t, p8)
agree = float((p32 == p8).mean())

one = (shape[te_idx[:1]], la[te_idx[:1]])
for _ in range(5):
    E.forward_int8(m, *one)
t0 = time.perf_counter()
for _ in range(50):
    E.forward_int8(m, *one)
lat8 = (time.perf_counter() - t0) / 50 * 1000

n_params = sum(p.numel() for p in net.parameters())
n_w8 = sum(L["w"].size for L in m["convs"]) + m["fc"][0]["wf"].size + m["fc"][0]["wl"].size + m["fc"][1]["w"].size
n_b = sum(L["b"].size for L in m["convs"]) + m["fc"][0]["b"].size + m["fc"][1]["b"].size
weights_kb = (n_w8 + 4 * n_b) / 1024

L, macs, acts, cin = 6000, 0, [6000], 1
for cout, k, s in [(8, 7, 2), (16, 7, 1), (32, 7, 1)]:
    L //= s; macs += cout * cin * k * L; acts.append(cout * L); L //= 4; cin = cout
macs += 32 * 32 * 5 * L + 33 * 32 + 32 * 3
peak_kb = (max(acts) + 6000) / 1024

E.export_c_header(m, os.path.join("results", "nadinet_int8.h"))
np.save(os.path.join("results", "nadinet_int8_model.npy"), m, allow_pickle=True)

rep = {"params": int(n_params), "fold_bn_max_abs_err": fold_err,
       "int8_weights_plus_int32_bias_kb": round(weights_kb, 1),
       "macs_per_window": int(macs), "peak_activation_kb_int8_est": round(peak_kb, 1),
       "numpy_int8_latency_ms_laptop": round(lat8, 1),
       "fp32_vs_int8_agreement": round(agree, 4),
       "test_recall_fp32": {CLASSES[c]: round(float(cm32[c, c] / cm32[c].sum()), 3) for c in range(3)},
       "test_recall_int8": {CLASSES[c]: round(float(cm8[c, c] / cm8[c].sum()), 3) for c in range(3)},
       "confusion_int8": cm8.tolist()}
json.dump(rep, open(os.path.join("results", "int8_report.json"), "w"), indent=2)

print(f"BN folding check (should be < 1e-3): {fold_err:.2e}")
print(f"Params {n_params} -> int8 weights + int32 biases: {weights_kb:.1f} KB")
print(f"Compute: {macs / 1e6:.2f} M MACs / window | peak activations ~{peak_kb:.0f} KB (ESP32-S3 SRAM: 512 KB)")
print(f"fp32 vs int8 same answer: {agree * 100:.2f}% of test windows")
print("Test recall fp32:", rep["test_recall_fp32"])
print("Test recall int8:", rep["test_recall_int8"])
print("int8 confusion (rows=true, cols=pred):")
print(cm8)
print("C header for ESP32: results/nadinet_int8.h")
