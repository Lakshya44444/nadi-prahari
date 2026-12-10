"""Step 5: add earthquake windows (label 2): EMSC catalogue, TauP P arrival at IGB02, SNR >= 3."""
import truststore
truststore.inject_into_ssl()
import os
import numpy as np
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import locations2degrees
from obspy.taup import TauPyModel

LAT, LON = 46.286374, 7.62781
FS_OUT = 100
WIN = 60 * FS_OUT
T1, T2 = UTCDateTime("2012-11-15"), UTCDateTime("2014-09-30")

emsc = Client("EMSC")
geofon = Client("https://geofon.gfz.de", _discover_services=False)
model = TauPyModel("iasp91")

cat = emsc.get_events(starttime=T1, endtime=T2, latitude=LAT, longitude=LON,
                      maxradius=1.35, minmagnitude=1.5)
cat += emsc.get_events(starttime=T1, endtime=T2, minmagnitude=6.5)
print(f"Catalogue events: {len(cat)}")


def preprocess(tr):
    tr.detrend("demean"); tr.detrend("linear"); tr.taper(0.05)
    tr.filter("bandpass", freqmin=1.0, freqmax=45.0, corners=4, zerophase=True)
    tr.decimate(int(tr.stats.sampling_rate // FS_OUT), no_filter=True)
    return tr


X, meta = [], []
skipped = {"no_data": 0, "weak": 0}
for i, e in enumerate(cat):
    o = e.preferred_origin() or e.origins[0]
    mag = e.preferred_magnitude() or e.magnitudes[0]
    depth = (o.depth or 10000) / 1000
    dist = locations2degrees(LAT, LON, o.latitude, o.longitude)
    arr = model.get_travel_times(source_depth_in_km=max(depth, 0), distance_in_degree=dist,
                                 phase_list=["p", "P", "Pn", "Pg"])
    if not arr:
        continue
    tp = o.time + min(a.time for a in arr)
    try:
        st = geofon.get_waveforms("9J", "IGB02", "*", "HHZ", tp - 40, tp + 70)
        st.merge(fill_value=0)
        tr = preprocess(st[0])
    except Exception:
        skipped["no_data"] += 1
        continue
    d = tr.data
    p_idx = int((tp - tr.stats.starttime) * FS_OUT)
    noise = np.sqrt(np.mean(d[p_idx - 30 * FS_OUT: p_idx - 5 * FS_OUT] ** 2))
    signal = np.sqrt(np.mean(d[p_idx: p_idx + 30 * FS_OUT] ** 2))
    if noise == 0 or signal / noise < 3:
        skipped["weak"] += 1
        continue
    for off in (5, 15, 25):
        s = p_idx - off * FS_OUT
        if s >= 0 and s + WIN <= len(d):
            X.append(d[s:s + WIN])
            meta.append(f"eq_{str(o.time)[:19]}_M{mag.mag:.1f}_{dist:.2f}deg")
    if (i + 1) % 25 == 0:
        print(f"  {i + 1}/{len(cat)} checked, kept windows so far: {len(X)}")

print(f"Skipped: no data {skipped['no_data']}, too weak {skipped['weak']}")
if not X:
    raise SystemExit("No earthquake windows found")

old = np.load(os.path.join("data", "dataset_v1.npz"))
X_all = np.concatenate([old["X"], np.array(X, dtype=np.float32)])
y_all = np.concatenate([old["y"], np.full(len(X), 2, dtype=np.int64)])
ev_all = np.concatenate([old["event"], np.array(meta)])
np.savez_compressed(os.path.join("data", "dataset_v2.npz"), X=X_all, y=y_all, event=ev_all)
print(f"Earthquake windows: {len(X)} (from {len(X) // 3} events approx)")
print(f"Saved data/dataset_v2.npz  X={X_all.shape}  noise={int((y_all==0).sum())}  debris={int((y_all==1).sum())}  quake={int((y_all==2).sum())}")
