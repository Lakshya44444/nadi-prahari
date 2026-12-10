"""Step 7: replay the held-out day 2014-07-12 every 10 s; alert = 3 consecutive windows with P(debris) > 0.8."""
import os, json
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy import read, UTCDateTime

FS = 100
WIN, HOP = 60 * FS, 10 * FS
P_TH, N_CONSEC = 0.8, 3
DAY = "2014-07-12"
ONSET = UTCDateTime("2014-07-12T14:52:00")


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
model = NadiNet()
model.load_state_dict(torch.load(os.path.join("results", "nadinet.pt")))
model.eval()

st = read(os.path.join("data", "raw", "IGB02", f"{DAY}.mseed"))
st.merge(fill_value=0)
tr = st[0]
tr.detrend("demean"); tr.detrend("linear"); tr.taper(0.01)
tr.filter("bandpass", freqmin=1.0, freqmax=45.0, corners=4, zerophase=True)
tr.decimate(2, no_filter=True)
x = tr.data.astype(np.float32)
t0 = tr.stats.starttime

starts = np.arange(15 * 60 * FS, len(x) - WIN - 15 * 60 * FS, HOP)
wins = np.stack([x[s:s + WIN] for s in starts])
sd = wins.std(axis=1, keepdims=True) + 1e-6
shape = torch.from_numpy(wins / sd)
la = torch.from_numpy(((np.log10(sd[:, 0]) - summ["logamp_mean"]) / summ["logamp_std"]).astype(np.float32))

probs = []
with torch.no_grad():
    for i in range(0, len(starts), 512):
        probs.append(torch.softmax(model(shape[i:i + 512], la[i:i + 512]), 1).numpy())
probs = np.concatenate(probs)
p_df = probs[:, 1]
t_end = starts + WIN

hit = p_df > P_TH
run = np.convolve(hit.astype(int), np.ones(N_CONSEC, dtype=int), "full")[: len(hit)] >= N_CONSEC
alarm_idx = np.where(run & ~np.concatenate([[False], run[:-1]]))[0]
alarm_times = [t0 + t_end[i] / FS for i in alarm_idx]

event_lo, event_hi = ONSET - 600, UTCDateTime("2014-07-12T16:39:40")
true_alarms = [t for t in alarm_times if event_lo <= t <= event_hi]
false_alarms = [t for t in alarm_times if not (event_lo <= t <= event_hi)]

hours_end = t_end / FS / 3600
env = np.sqrt(np.convolve(x ** 2, np.ones(1000) / 1000, "same"))[::1000]
fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
ax[0].semilogy(np.arange(len(env)) * 10 / 3600, env, lw=0.6)
ax[0].set_ylabel("Ground motion\n(RMS, 1-45 Hz)")
ax[0].set_title(f"Nadi-Prahari replay, IGB02 Illgraben, {DAY} (held-out day)")
ax[1].plot(hours_end, p_df, lw=0.8, color="tab:orange")
ax[1].axhline(P_TH, color="k", ls="--", lw=0.7)
ax[1].set_ylabel("P(debris flow)"); ax[1].set_ylim(-0.02, 1.02)
ax[1].set_xlabel("Hour (UTC)"); ax[1].set_xlim(0, 24)
for t in alarm_times:
    for a in ax:
        a.axvline((t - t0) / 3600, color="red", lw=1.2)
ax[0].axvline((ONSET - t0) / 3600, color="green", ls=":", lw=1.2)
plt.tight_layout(); plt.savefig(os.path.join("results", "replay_2014-07-12.png"), dpi=150); plt.close()

print(f"Windows scored: {len(starts)} (every 10 s over ~23.5 h)")
if true_alarms:
    delay = true_alarms[0] - ONSET
    print(f"First alarm: {str(true_alarms[0])[:19]} UTC  ->  {delay:+.0f} s after labelled onset (14:52:00)")
else:
    print("No alarm during the debris flow")
print(f"False alarms in the rest of the day: {len(false_alarms)}")
for t in false_alarms:
    print("   ", str(t)[:19])
print("Figure: results/replay_2014-07-12.png")
