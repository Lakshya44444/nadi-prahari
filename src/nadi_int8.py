"""
NadiNet int8 inference engine (numpy only).

Mirrors how the model runs on a microcontroller (ESP32-S3 / TFLite Micro):
  - BatchNorm folded into the preceding Conv
  - weights: symmetric int8 with one scale per output channel
  - activations: one int8 scale per layer, from calibration
  - integer multiply-accumulate, then requantise to the next layer's scale
export_c_header() writes the weights as C arrays for the firmware.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

EPS = 1e-5
# (conv key, bn key, stride, maxpool) in NadiNet.features
CONVS = [("features.0", "features.1", 2, 4),
         ("features.4", "features.5", 1, 4),
         ("features.8", "features.9", 1, 4),
         ("features.12", "features.13", 1, None)]


def fold_bn(sd):
    """Fold Conv + BatchNorm into one conv. Returns list of (W, b, stride, pool)."""
    layers = []
    for ck, bk, s, pool in CONVS:
        w, b = sd[f"{ck}.weight"], sd[f"{ck}.bias"]
        g, beta = sd[f"{bk}.weight"], sd[f"{bk}.bias"]
        mu, var = sd[f"{bk}.running_mean"], sd[f"{bk}.running_var"]
        k = g / np.sqrt(var + EPS)
        layers.append((w * k[:, None, None], (b - mu) * k + beta, s, pool))
    fc = [(sd["head.0.weight"], sd["head.0.bias"]), (sd["head.3.weight"], sd["head.3.bias"])]
    return layers, fc


def conv1d(x, w, s):
    """x: (N, C, L), w: (O, C, K), 'same' padding K//2, stride s. Works for float or int."""
    k = w.shape[2]
    p = k // 2
    xp = np.pad(x, ((0, 0), (0, 0), (p, p)))
    win = sliding_window_view(xp, k, axis=2)[:, :, ::s, :]      # (N, C, Lout, K)
    acc_t = np.int64 if np.issubdtype(x.dtype, np.integer) else np.float64
    return np.einsum("nclk,ock->nol", win.astype(acc_t), w.astype(acc_t))


def maxpool(x, p):
    L = x.shape[2] // p * p
    return x[:, :, :L].reshape(x.shape[0], x.shape[1], -1, p).max(axis=3)


# ---------------- float (folded) reference ----------------
def forward_float(layers, fc, x, la, record=None):
    h = x[:, None, :].astype(np.float64)
    if record is not None:
        record.setdefault("in", []).append(np.abs(h).max(axis=(1, 2)))
    for i, (w, b, s, pool) in enumerate(layers):
        h = np.maximum(conv1d(h, w, s) + b[None, :, None], 0)
        if pool:
            h = maxpool(h, pool)
        if record is not None:
            record.setdefault(f"c{i}", []).append(np.abs(h).max(axis=(1, 2)))
    f = h.mean(axis=2)
    if record is not None:
        record.setdefault("gap", []).append(np.abs(f).max(axis=1))
        record.setdefault("la", []).append(np.abs(la))
    z = np.maximum(np.concatenate([f, la[:, None]], 1) @ fc[0][0].T + fc[0][1], 0)
    if record is not None:
        record.setdefault("fc1", []).append(np.abs(z).max(axis=1))
    return z @ fc[1][0].T + fc[1][1]


def calibrate(layers, fc, X, LA, pct=99.99):
    rec = {}
    for i in range(0, len(X), 64):
        forward_float(layers, fc, X[i:i + 64], LA[i:i + 64], rec)
    return {k: float(np.percentile(np.concatenate(v), pct)) / 127.0 for k, v in rec.items()}


# ---------------- int8 model ----------------
def q_weights(w):
    """Per-output-channel symmetric int8."""
    axes = tuple(range(1, w.ndim))
    s = np.abs(w).max(axis=axes) / 127.0
    s[s == 0] = 1e-12
    q = np.clip(np.round(w / s.reshape(-1, *[1] * (w.ndim - 1))), -127, 127).astype(np.int8)
    return q, s


def build_int8(layers, fc, act_scale):
    m = {"act": act_scale, "convs": [], "fc": []}
    s_in = act_scale["in"]
    for i, (w, b, s, pool) in enumerate(layers):
        qw, sw = q_weights(w)
        qb = np.round(b / (s_in * sw)).astype(np.int32)
        m["convs"].append(dict(w=qw, sw=sw, b=qb, s_in=s_in, s_out=act_scale[f"c{i}"], stride=s, pool=pool))
        s_in = act_scale[f"c{i}"]
    w1, b1 = fc[0]
    qf, swf = q_weights(w1[:, :-1])
    ql, swl = q_weights(w1[:, -1:])
    m["fc"].append(dict(wf=qf, swf=swf, wl=ql, swl=swl, b=b1,
                        s_f=act_scale["gap"], s_la=act_scale["la"], s_out=act_scale["fc1"]))
    w2, b2 = fc[1]
    qw2, sw2 = q_weights(w2)
    m["fc"].append(dict(w=qw2, sw=sw2, b=np.round(b2 / (act_scale["fc1"] * sw2)).astype(np.int32),
                        s_in=act_scale["fc1"]))
    return m


def requant(acc, scale_ratio):
    return np.clip(np.round(acc * scale_ratio), -127, 127).astype(np.int8)


def forward_int8(m, x, la):
    """Integer multiply-accumulate only; floats appear only as scale ratios (fixed-point multipliers on an MCU)."""
    h = np.clip(np.round(x / m["act"]["in"]), -127, 127).astype(np.int8)[:, None, :]
    for L in m["convs"]:
        acc = conv1d(h, L["w"], L["stride"]) + L["b"][None, :, None]
        h = requant(np.maximum(acc, 0), (L["s_in"] * L["sw"] / L["s_out"])[None, :, None])
        if L["pool"]:
            h = maxpool(h, L["pool"])
    gap = requant(h.astype(np.int64).sum(axis=2), m["convs"][-1]["s_out"] / h.shape[2] / m["act"]["gap"])
    f1 = m["fc"][0]
    la_q = np.clip(np.round(la / f1["s_la"]), -127, 127).astype(np.int64)
    accf = gap.astype(np.int64) @ f1["wf"].T.astype(np.int64)
    accl = la_q[:, None] @ f1["wl"].T.astype(np.int64)
    z = accf * (f1["s_f"] * f1["swf"]) + accl * (f1["s_la"] * f1["swl"]) + f1["b"]
    z_q = np.clip(np.round(np.maximum(z, 0) / f1["s_out"]), -127, 127).astype(np.int8)
    f2 = m["fc"][1]
    acc = z_q.astype(np.int64) @ f2["w"].T.astype(np.int64) + f2["b"]
    return acc * (f2["s_in"] * f2["sw"])          # logits (only argmax is needed)


def export_c_header(m, path):
    """Write the weights as C arrays for the ESP32 firmware."""
    def arr(name, a, ctype):
        flat = ", ".join(str(int(v)) for v in a.ravel())
        return f"static const {ctype} {name}[{a.size}] = {{{flat}}};\n"

    def farr(name, a):
        flat = ", ".join(f"{float(v):.9e}f" for v in np.ravel(a))
        return f"static const float {name}[{np.size(a)}] = {{{flat}}};\n"

    out = ["// NadiNet int8 weights (auto-generated). Input: 6000 samples @100 Hz, 1-45 Hz bandpassed.\n",
           "#pragma once\n#include <stdint.h>\n\n",
           f"static const float NADI_IN_SCALE = {m['act']['in']:.9e}f;\n"]
    for i, L in enumerate(m["convs"]):
        o, c, k = L["w"].shape
        out.append(f"// conv{i}: out={o} in={c} k={k} stride={L['stride']} pool={L['pool']}\n")
        out.append(arr(f"conv{i}_w", L["w"], "int8_t"))
        out.append(arr(f"conv{i}_b", L["b"], "int32_t"))
        out.append(farr(f"conv{i}_requant", L["s_in"] * L["sw"] / L["s_out"]))
    f1, f2 = m["fc"]
    out.append(arr("fc1_wf", f1["wf"], "int8_t") + arr("fc1_wl", f1["wl"], "int8_t"))
    out.append(farr("fc1_b", f1["b"]) + farr("fc1_sf", f1["s_f"] * f1["swf"]) + farr("fc1_sla", f1["s_la"] * f1["swl"]))
    out.append(f"static const float GAP_REQUANT = {m['convs'][-1]['s_out'] / m['act']['gap']:.9e}f; // divide by length too\n")
    out.append(f"static const float LA_SCALE = {f1['s_la']:.9e}f;\nstatic const float FC1_OUT_SCALE = {f1['s_out']:.9e}f;\n")
    out.append(arr("fc2_w", f2["w"], "int8_t") + arr("fc2_b", f2["b"], "int32_t"))
    with open(path, "w") as fh:
        fh.writelines(out)
