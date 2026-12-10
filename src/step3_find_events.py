"""Step 3: bandpass 1-45 Hz, pick high-energy segments (> 5x daily median RMS) as event candidates."""
import truststore
truststore.inject_into_ssl()
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy import read, UTCDateTime
from obspy.clients.fdsn import Client

RAW = os.path.join("data", "raw", "IGB02")
PLOTS = os.path.join("data", "plots_filtered")
os.makedirs(PLOTS, exist_ok=True)

extra = os.path.join(RAW, "2014-07-24.mseed")
if not os.path.exists(extra):
    c = Client("https://geofon.gfz.de", _discover_services=False)
    t0 = UTCDateTime("2014-07-24")
    st = c.get_waveforms("9J", "IGB02", "*", "HHZ", t0, t0 + 86400)
    st.merge(fill_value=0)
    st.write(extra, format="MSEED")

DAYS = ["2013-07-29", "2014-05-23", "2014-05-24", "2014-05-27",
        "2014-07-08", "2014-07-12", "2014-07-23", "2014-07-24"]

events = []
for day in DAYS:
    st = read(os.path.join(RAW, f"{day}.mseed"))
    st.merge(fill_value=0)
    tr = st[0]
    tr.detrend("demean")
    tr.detrend("linear")
    tr.taper(0.01)
    tr.filter("bandpass", freqmin=1.0, freqmax=45.0, corners=4, zerophase=True)

    fs = tr.stats.sampling_rate
    win = int(10 * fs)
    n = len(tr.data) // win
    rms = np.sqrt((tr.data[: n * win].reshape(n, win) ** 2).mean(axis=1))
    hours = np.arange(n) * 10 / 3600

    base = np.median(rms)
    on = rms > 5 * base
    idx = np.where(on)[0]
    segs = []
    if len(idx):
        s = p = idx[0]
        for i in idx[1:]:
            if i - p > 60:
                segs.append((s, p)); s = i
            p = i
        segs.append((s, p))
    segs = [(a, b) for a, b in segs if (b - a) * 10 >= 300]

    for a, b in segs:
        t_start = tr.stats.starttime + a * 10
        t_end = tr.stats.starttime + (b + 1) * 10
        events.append([day, str(t_start)[:19], str(t_end)[:19],
                       round((b - a + 1) * 10 / 60, 1), round(rms[a:b+1].max() / base, 1)])

    plt.figure(figsize=(10, 3))
    plt.semilogy(hours, rms, lw=0.6)
    plt.axhline(5 * base, color="r", ls="--", lw=0.8, label="5 x median")
    for a, b in segs:
        plt.axvspan(hours[a], hours[b], color="orange", alpha=0.3)
    plt.xlabel("Hour (UTC)"); plt.ylabel("RMS 1-45 Hz (counts)")
    plt.title(f"IGB02 HHZ {day} (bandpass 1-45 Hz)")
    plt.xlim(0, 24); plt.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, f"{day}.png"), dpi=120)
    plt.close()

with open("events_auto.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["day", "start_utc", "end_utc", "duration_min", "peak_over_median"])
    w.writerows(events)

print(f"Events found: {len(events)}")
for e in events:
    print(f"  {e[1]} -> {e[2][11:]}  ({e[3]} min, peak x{e[4]})")
