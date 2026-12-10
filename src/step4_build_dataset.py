"""Step 4: cut 60 s windows (100 Hz, 1-45 Hz) for debris flow (label 1) and quiet background (label 0)."""
import os
import numpy as np
from obspy import read, UTCDateTime, Stream

RAW = os.path.join("data", "raw", "IGB02")
FS_OUT = 100
WIN = 60 * FS_OUT
STEP_DF = 30 * FS_OUT

DF_EVENTS = [
    ("df_2013-07-29", "2013-07-29T07:28:50", "2013-07-29T15:22:50"),
    ("df_2014-05-23", "2014-05-23T04:39:40", "2014-05-23T05:31:30"),
    ("df_2014-05-27", "2014-05-27T05:51:50", "2014-05-27T08:19:40"),
    ("df_2014-07-08", "2014-07-08T08:13:40", "2014-07-08T11:25:40"),
    ("df_2014-07-12", "2014-07-12T14:52:00", "2014-07-12T16:39:40"),
    ("df_2014-07-23", "2014-07-23T22:57:30", "2014-07-24T04:45:50"),
]

# Ambiguous periods kept out of both classes
EXCLUDE = [
    ("2013-07-29T06:20:00", "2013-07-29T07:30:00"),
    ("2014-05-24T09:00:00", "2014-05-24T15:30:00"),
    ("2014-07-08T02:00:00", "2014-07-08T07:00:00"),
    ("2014-07-12T16:39:00", "2014-07-12T18:40:00"),
]

DAYS = ["2013-07-29", "2014-05-23", "2014-05-24", "2014-05-27",
        "2014-07-08", "2014-07-12", "2014-07-23", "2014-07-24"]


def preprocess(tr):
    tr.detrend("demean"); tr.detrend("linear"); tr.taper(0.01)
    tr.filter("bandpass", freqmin=1.0, freqmax=45.0, corners=4, zerophase=True)
    tr.decimate(int(tr.stats.sampling_rate // FS_OUT), no_filter=True)
    return tr


def load(t1, t2):
    st = Stream()
    d = UTCDateTime(t1.date)
    while d < t2:
        f = os.path.join(RAW, f"{d.date}.mseed")
        if os.path.exists(f):
            st += read(f)
        d += 86400
    st.merge(fill_value=0)
    st.trim(t1, t2)
    return preprocess(st[0])


X, y, ev = [], [], []

for name, a, b in DF_EVENTS:
    t1, t2 = UTCDateTime(a), UTCDateTime(b)
    tr = load(t1 - 120, t2 + 120)
    data = tr.data[int(120 * FS_OUT): -int(120 * FS_OUT)]
    n0 = len(X)
    for s in range(0, len(data) - WIN + 1, STEP_DF):
        X.append(data[s:s + WIN]); y.append(1); ev.append(name)
    print(f"{name}: {len(X) - n0} windows")

rng = np.random.default_rng(42)
blocked = [(UTCDateTime(a) - 1800, UTCDateTime(b) + 1800) for _, a, b in DF_EVENTS]
blocked += [(UTCDateTime(a), UTCDateTime(b)) for a, b in EXCLUDE]

for day in DAYS:
    t0 = UTCDateTime(day)
    tr = load(t0, t0 + 86400)
    data = tr.data
    rms10 = np.sqrt((data[: len(data) // 1000 * 1000].reshape(-1, 1000) ** 2).mean(axis=1))
    med = np.median(rms10)
    cand = []
    for s in range(15 * 60 * FS_OUT, len(data) - WIN - 15 * 60 * FS_OUT, WIN):
        t = t0 + s / FS_OUT
        if any(lo <= t <= hi or lo <= t + 60 <= hi for lo, hi in blocked):
            continue
        if rms10[s // 1000: (s + WIN) // 1000].max() > 2.5 * med:
            continue
        cand.append(s)
    pick = rng.choice(cand, size=min(400, len(cand)), replace=False) if cand else []
    for s in pick:
        X.append(data[s:s + WIN]); y.append(0); ev.append(f"noise_{day}")
    print(f"noise_{day}: {len(pick)} windows")

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)
ev = np.array(ev)
os.makedirs("data", exist_ok=True)
np.savez_compressed(os.path.join("data", "dataset_v1.npz"), X=X, y=y, event=ev)
print(f"Saved data/dataset_v1.npz  X={X.shape}  debris={int((y==1).sum())}  noise={int((y==0).sum())}")
