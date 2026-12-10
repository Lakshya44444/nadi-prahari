"""Step 1-2: list Illgraben (9J) stations and download debris-flow days for IGB02 from GEOFON."""
import truststore
truststore.inject_into_ssl()
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

client = Client("https://geofon.gfz.de", _discover_services=False)

inv = client.get_stations(network="9J", station="IGB*",
                          starttime=UTCDateTime("2012-01-01"),
                          endtime=UTCDateTime("2015-01-01"), level="channel")
rows = [[s.code, c.code, c.sample_rate] for n in inv for s in n for c in s]
with open("illgraben_stations.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["station", "channel", "sample_rate"]); w.writerows(rows)
print("Stations:", ", ".join(sorted({r[0] for r in rows})))

STATION = "IGB02"
chans = [r for r in rows if r[0] == STATION and r[1].endswith("Z")]
channel, fs_meta = chans[0][1], chans[0][2]
print(f"{STATION} channel: {channel} @ {fs_meta} Hz")

# Debris-flow days (UTC) from Zhou et al. (2024, JGR Earth Surface) and McArdell (2016)
EVENT_DAYS = ["2013-07-29", "2013-08-08", "2014-05-23", "2014-05-24",
              "2014-05-27", "2014-07-08", "2014-07-12", "2014-07-23"]
out_dir = os.path.join("data", "raw", STATION); os.makedirs(out_dir, exist_ok=True)
plot_dir = os.path.join("data", "plots"); os.makedirs(plot_dir, exist_ok=True)

ok, failed = 0, []
for day in EVENT_DAYS:
    out = os.path.join(out_dir, f"{day}.mseed")
    if os.path.exists(out):
        ok += 1; continue
    t0 = UTCDateTime(day)
    try:
        st = client.get_waveforms("9J", STATION, "*", channel, t0, t0 + 86400)
        st.merge(fill_value=0); st.write(out, format="MSEED")
    except Exception as e:
        failed.append(f"{day} ({type(e).__name__})"); continue
    tr = st[0]; fs = tr.stats.sampling_rate
    d = tr.data.astype(float) - tr.data.mean(); win = int(10 * fs); n = len(d) // win
    rms = np.sqrt((d[: n * win].reshape(n, win) ** 2).mean(axis=1))
    plt.figure(figsize=(10, 3)); plt.plot(np.arange(n) * 10 / 3600, rms, lw=0.6)
    plt.xlabel("Hour (UTC)"); plt.ylabel("RMS (counts)"); plt.xlim(0, 24)
    plt.title(f"{STATION} {channel} {day}"); plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{day}.png"), dpi=120); plt.close()
    ok += 1
    print(f"  {day} done")

print(f"Downloaded: {ok}/{len(EVENT_DAYS)} days")
if failed: print("Failed:", ", ".join(failed))
