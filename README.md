# Nadi-Prahari

**A low-cost seismic tripwire that hears a debris flow upstream and sounds the siren in the village below.**

SciX India Hackathon 2026 (Engineering track) · Lakshya Gupta and Mahi Garg, IIT Roorkee

**Live demo:** https://lakshya44444.github.io/nadi-prahari/

---

## The idea

Debris flows in the Himalaya reach villages with little or no warning. Rain gauges and slope sensors miss flows that start kilometres upstream. A debris flow, however, shakes the ground for minutes with a strong rumble above 1 Hz, and a geophone on the river bank can hear it.

Nadi-Prahari is a geophone node placed on the bank upstream of a village. A small int8 neural network on an ESP32-S3 classifies every 60 s of ground motion as **background**, **debris flow** or **earthquake**. When it detects a debris flow, it sends a LoRa radio alert to a siren in the village, with no mobile network needed.

## Prototype results (held-out data)

Trained and tested on real seismic records from the Illgraben torrent, Switzerland (network 9J, station IGB02). The test day (12 July 2014) and 20% of the earthquakes were never seen in training.

| Metric | Result |
|---|---|
| Debris-flow windows detected (int8 model) | 93.9% (201 of 214) |
| Background windows correctly ignored | 100% (400 of 400) |
| Earthquake windows correctly ignored | 100% (51 of 51, unseen events) |
| Full-day replay, first alert after labelled onset | +170 s |
| False alerts over 23.5 h replay | 0 |
| Model size | 11,107 parameters, about 11 KB as int8 |
| Compute per 60 s window | 1.75 M multiply-accumulates |
| Peak working memory (estimate) | about 29 KB (ESP32-S3 has 512 KB SRAM) |
| Agreement, float vs int8 | 99.85% of test windows |

An alert is raised when three consecutive 10 s updates give P(debris flow) > 0.8.

### Full-day replay of the held-out day

![Replay of 12 July 2014: ground motion (top) and debris-flow probability (bottom); red lines are alerts, the dotted line is the labelled onset](results/replay_2014-07-12.png)

### Held-out test set and training

<p>
<img src="results/confusion_test.png" width="38%" alt="Confusion matrix on the held-out test set">
<img src="results/training.png" width="60%" alt="Training loss and validation balanced accuracy per epoch">
</p>

## Files in `results/`

| File | Content |
|---|---|
| `nadinet.pt` | Trained float model (PyTorch state dict) |
| `summary.json` | Split sizes, test recall, confusion matrix, input normalisation |
| `nadinet_int8_model.npy` | int8 model for `src/nadi_int8.py` |
| `nadinet_int8.h` | int8 weights as C arrays for the ESP32 firmware |
| `int8_report.json` | Size, compute, memory and float vs int8 comparison |
| `replay_int8.json` | Held-out day scored every 10 s by the int8 model (feeds the dashboard) |
| `*.png` | Figures above |

## Pipeline

| Script | What it does |
|---|---|
| `src/get_data.py` | Lists the 9J Illgraben stations and downloads full days around published debris flows for IGB02 (HHZ, 200 Hz) from GEOFON |
| `src/step3_find_events.py` | Bandpasses 1 to 45 Hz and marks high-energy segments (above 5 × the daily median RMS) |
| `src/step4_build_dataset.py` | Cuts 60 s windows at 100 Hz: 6 debris flows (label 1) and quiet background (label 0); ambiguous periods are left out |
| `src/step5_add_earthquakes.py` | Adds earthquakes (label 2): EMSC catalogue, P arrival at IGB02 from iasp91, kept only if SNR ≥ 3 |
| `src/step6_train.py` | Trains NadiNet with an event-wise train / validation / test split |
| `src/step7_replay.py` | Replays the held-out day every 10 s and applies the alert rule |
| `src/nadi_int8.py`, `src/step8_int8.py` | Own int8 engine: BatchNorm folding, per-channel int8 weights, integer inference, C header export for ESP32 |
| `src/step9_export_replay.py` | Scores the held-out day with the int8 model and exports `results/replay_int8.json` for the web demo |
| `index.html` | The live replay dashboard |

### Reproduce

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/get_data.py
python src/step3_find_events.py
python src/step4_build_dataset.py
python src/step5_add_earthquakes.py
python src/step6_train.py
python src/step7_replay.py
python src/step8_int8.py
python src/step9_export_replay.py
```

Run from the repository root. Data go to `data/` (not committed).

## Dataset

| Class | Windows | Source |
|---|---|---|
| Background | 3,200 | quiet hours of 8 days |
| Debris flow | 2,635 | 6 events, 2013–2014 |
| Earthquake | 264 | about 88 events (local M ≥ 1.5 within ~150 km, global M ≥ 6.5) |

## Limits of this prototype

- The test set contains one debris flow; more events and more stations are needed before field use.
- The onset time is labelled from seismic amplitude, not from flow-front observations.
- Lead time in the field depends on how far upstream the node is placed; this replay does not measure it.
- The LoRa link, siren and SMS are simulated in the dashboard. Hardware build and on-device timing are the next step.
- The model was trained on Swiss data; it must be retrained or fine-tuned with Himalayan recordings.

## Data and credits

- Waveforms: Burtin, A. et al., *The 9J seismic network, 2012–2014: Illgraben*, GEOFON, GFZ Potsdam, https://doi.org/10.14470/4W615776 (CC BY 4.0).
- Debris-flow dates: Zhou, Q. et al. (2024), *Benford's Law as Debris Flow Detector in Seismic Signals*, JGR Earth Surface, https://doi.org/10.1029/2024JF007691; McArdell, B. W. (2016), International Journal of Erosion Control Engineering 9(4).
- Earthquake catalogue: EMSC (European-Mediterranean Seismological Centre).
- Software: ObsPy, PyTorch, NumPy, Matplotlib.
