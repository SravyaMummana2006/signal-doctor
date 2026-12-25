# Signal Doctor

Signal Doctor reads single-channel [SigMF](https://github.com/sigmf/SigMF) radio recordings (`cf32_le` and `ci16_le`) and checks them for common I/Q signal faults. The same Python + NumPy code runs both as a command-line tool and directly in the browser via Pyodide (`v314.0.8`) with no backend server.

**Live web app:** https://sravyamummana2006.github.io/signal-doctor/

![Signal Doctor live web page showing a clipped QPSK constellation, per-channel rail markers, stacked I/Q waveform, and check results](docs/screenshot.png)

## What It Detects (and How It Works)

Both checks look **only** at the decoded `complex64` sample array—never at filenames, descriptions, or metadata—and return one of three statuses: `detected`, `not detected` (worded `no hard clipping found` for clipping), or `can't tell`, along with a measured value and a suggested fix when a fault is detected.

- **Hard clipping (`detect_clipping`)**
  - Checks all four rails independently: `I+`, `I-`, `Q+`, and `Q-`, scaled to each channel's own peak so one-sided clipping or clipping on a quieter channel is still caught.
  - Hard clipping causes samples to pile up tightly against a flat limit (`±1.0` for `ci16_le`, or any limit for `cf32_le`). A rail is flagged when at least `max(4, 0.5% of N)` samples sit within `0.01%` (`1e-4`) of that channel's extreme value and that narrow rail sliver holds at least `1.5×` as many samples as the wider band just inside it (`2%` of channel peak).
  - Returns `can't tell` if there are fewer than `64` samples, all zeros, fewer than `8` distinct amplitude levels, or `≤ 32` isolated discrete levels with an empty gap below the peak.
  - On the constellation, clipped points are highlighted and dashed lines mark the exact flagged rails.

- **DC offset (`detect_dc_offset`)**
  - Measures the average complex value `(mean I, mean Q)` in `float64` relative to the signal's own AC RMS, so it works at any gain or scale.
  - Estimates the uncertainty of the mean using `16` non-overlapping block means (`4 * se_block / ac_rms`) so correlated or oversampled signals widen the threshold automatically instead of triggering false alarms.
  - Reports `detected` only when `|mean| / ac_rms ≥ max(5%, 4/√N, 4 * se_block / ac_rms)`. Values `≥ 5%` that fall below that uncertainty floor return `can't tell`.
  - Returns `can't tell` for fewer than `64` samples or all zeros (a nonzero constant signal returns `detected`).
  - On the constellation, an arrow points from `(0, 0)` to the measured mean.

## Known Limits

All numbers below were measured on generated (`N = 4,096`) signals with fixed test seeds:

- **Noise added after clipping** (`20` seeds per level, `cf32_le` QPSK clipped at `±0.75`):
  - Post-clip noise `0` → `0/20` misses
  - Post-clip noise `1e-5` → `0/20` misses
  - Post-clip noise `1e-4`, `5e-4`, `1e-3`, `1e-2` → **`20/20` misses** each
  - Cause: the rail tolerance is `1e-4 × channel_peak`, so noise at or above `1e-4` smears the flat rail wider than the tolerance. That is why the non-detection label says **`no hard clipping found`**.

- **Correlated / oversampled signals on DC offset** (`50` unseen seeds `1000..1049`, `N = 4,096`):
  - Oversampled QPSK:
    - `1×`: `0/50` false alarms, `0/50` `can't tell`
    - `4×`: `0/50` false alarms, `2/50` `can't tell`
    - `16×`: `0/50` false alarms, **`18/50` `can't tell`**
    - `64×`: `0/50` false alarms, **`39/50` `can't tell`**
  - AR(1) correlated Gaussian noise:
    - `ρ = 0.0`: `0/50` false alarms, `0/50` `can't tell`
    - `ρ = 0.7`: `0/50` false alarms, `7/50` `can't tell`
    - `ρ = 0.9`: `0/50` false alarms, **`25/50` `can't tell`**
    - `ρ = 0.97`: `0/50` false alarms, **`45/50` `can't tell`**
  - On `16×` oversampled QPSK with a real `+0.35` DC offset (`50` unseen seeds `3000..3049`), all `50/50` were detected (`0` misses, `0` `can't tell`).

- **Noiseless discrete constellations and some periodic tones** (`N = 4,096`):
  - **Noiseless 256-QAM**: returns `can't tell` (`8` discrete amplitude levels with an empty gap below peak).
  - **Noiseless QPSK**: returns `can't tell` (fewer than `8` distinct amplitude levels).
  - **Noiseless tones**: periods `10` and `20` return `can't tell` (`6` distinct amplitude levels); periods `32` and `100` return `no hard clipping found`.

- **Synthetic test data only**: all testing so far uses generated signals, **not** real over-the-air radio recordings. Real SDR captures have not yet been tested with these checks.

- **Reader scope**: single-channel `cf32_le` and `ci16_le` only (`cf32_le` rejects `NaN`/infinite samples; `ci16_le` is scaled to `[-1, 1]`; multi-channel and other datatypes are rejected with clear errors).

## Local Setup & Commands

Requires Python `3.10+`.

```powershell
git clone https://github.com/SravyaMummana2006/signal-doctor.git
cd signal-doctor
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Run tests:

```powershell
.\.venv\Scripts\pytest.exe
```

Run the CLI on a `.sigmf-meta` or `.sigmf-data` file:

```powershell
.\.venv\Scripts\signal-doctor.exe path\to\recording.sigmf-meta
```

Stage and serve the static web app locally (no backend server; serves the real Python modules from `_site/signal_doctor/`):

```powershell
Remove-Item -Recurse -Force _site -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force _site\signal_doctor | Out-Null
Copy-Item web\* _site -Recurse -Force
Copy-Item src\signal_doctor\__init__.py, src\signal_doctor\reader.py, src\signal_doctor\samples.py, src\signal_doctor\checks.py _site\signal_doctor -Force
.\.venv\Scripts\python.exe -m http.server 8000 --bind 127.0.0.1 -d _site
```

Then open `http://127.0.0.1:8000` in your browser (`Ctrl+C` to stop).

## License

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE).

## AI Disclosure

An AI coding agent was used to assist in writing and testing the code, web interface, GitHub Actions workflow, and documentation for this project.
