"""Step 9: score the held-out day with the int8 engine and export data for the web dashboard."""
import os, json
import numpy as np
from obspy import read, UTCDateTime
import nadi_int8 as E

FS, WIN, HOP = 100, 6000, 1000
P_TH, N_CONSEC = 0.8, 3
DAY = "2014-07-12"

summ = json.load(open(os.path.join("results", "summary.json")))
m = np.load(os.path.join("results", "nadinet_int8_model.npy"), allow_pickle=True).item()

st = read(os.path.join("data", "raw", "IGB02", f"{DAY}.mseed"))
st.merge(fill_value=0)
tr = st[0]
tr.detrend("demean"); tr.detrend("linear"); tr.taper(0.01)
tr.filter("bandpass", freqmin=1.0, freqmax=45.0, corners=4, zerophase=True)
tr.decimate(2, no_filter=True)
x = tr.data.astype(np.float32)

starts = np.arange(15 * 60 * FS, len(x) - WIN - 15 * 60 * FS, HOP)
probs = []
for i in range(0, len(starts), 128):
    w = np.stack([x[s:s + WIN] for s in starts[i:i + 128]])
    sd = w.std(axis=1, keepdims=True) + 1e-6
    la = ((np.log10(sd[:, 0]) - summ["logamp_mean"]) / summ["logamp_std"]).astype(np.float32)
    z = E.forward_int8(m, w / sd, la)
    z = np.exp(z - z.max(1, keepdims=True))
    probs.append(z / z.sum(1, keepdims=True))
probs = np.concatenate(probs)

t_end = (starts + WIN) / FS
rms = np.array([np.sqrt(np.mean(x[int((t - 10) * FS): int(t * FS)] ** 2)) for t in t_end])
hit = probs[:, 1] > P_TH
run = np.convolve(hit.astype(int), np.ones(N_CONSEC, dtype=int), "full")[: len(hit)] >= N_CONSEC
alarm_on = run & ~np.concatenate([[False], run[:-1]])

out = {"day": DAY, "station": "9J.IGB02.HHZ (Illgraben, CH)", "hop_s": 10,
       "t_utc_s": [round(float(v), 1) for v in t_end],
       "rms": [round(float(v), 2) for v in rms],
       "p_noise": [round(float(v), 3) for v in probs[:, 0]],
       "p_debris": [round(float(v), 3) for v in probs[:, 1]],
       "p_quake": [round(float(v), 3) for v in probs[:, 2]],
       "alarm_idx": [int(i) for i in np.where(alarm_on)[0]],
       "labelled_onset_utc_s": float(UTCDateTime("2014-07-12T14:52:00") - UTCDateTime(DAY))}
json.dump(out, open(os.path.join("results", "replay_int8.json"), "w"))
first = out["alarm_idx"][0] if out["alarm_idx"] else None
print(f"Windows: {len(starts)} | alarms: {len(out['alarm_idx'])}")
if first is not None:
    print(f"First alarm at {t_end[first] / 3600:.3f} h UTC = {t_end[first] - out['labelled_onset_utc_s']:+.0f} s vs onset")
print(f"Saved results/replay_int8.json ({os.path.getsize(os.path.join('results', 'replay_int8.json')) // 1024} KB)")
