# Bearing-fault vibration signals from a physics model

Fault recordings of bearings are rare, so fault classifiers often lack training data. This repository makes new
vibration signals of bearing faults from a physics model. Its physical settings (strike size, load zone, housing
resonance, slip) are tuned from only five real 85-ms windows per fault type. Every generated window can be traced back to
named physical quantities.

Pushkar Agrawal, Sukrit Agrawal and Prof. Madhurjya Dev Chaudhary, Department of Mechanical Engineering, BITS Pilani, Pilani Campus

## What is here

| Folder | Content |
|---|---|
| `signal_generation/` | **The calibrated model**: a physics model makes the signals; a small neural network, the critic, only tunes its settings |
| `piae_dt/` | **PIAE-DT**, the physics-informed auto-encoder of Shang et al. (2026), written from the paper, for comparison |
| `common/` | data loading, time split, closeness measures, fault classifier |
| `docs/` | three short guides (PDF): the physics model, the signal generation, the closeness measures |
| `results/` | tuned settings and scores of five runs (seeds 0-4), generated signals of seed 0 |
| `archive/physics_model/` | the physics model on its own: equations, fit to full recordings, checks, an earlier MATLAB version |
| `tests/` | quick checks |

Start with `docs/2_signal_generation.pdf`, then read `signal_generation/physics.py` and `model.py`.

## Setup

1. Install Python 3.14 and the packages: `pip install -r requirements.txt`
2. Download the ten CWRU recordings listed at the end of this page into `data/raw/cwru/`. If they are kept elsewhere, set
   the environment variable `CWRU_DIR` to that folder. The code checks every file against a checksum.
3. Run the checks from the repository folder: `python -m tests.run_checks`

## Use

Run all commands from the repository folder.

| Command | What it does | Time |
|---|---|---|
| `python -m signal_generation.run generate --seeds 0` | signals from the saved settings | under a minute per seed |
| `python -m signal_generation.run train --seeds 0` | tune the settings again (delete `results/calibrated_model/settings.json` first) | about 4 h (ball faults) and 6.5 h (race faults) per seed, one CPU core each |
| `python -m piae_dt.run --seeds 0` | train PIAE-DT and write its signals (delete `results/piae_dt/training.json` first) | about 10 min per seed |
| `python -m common.evaluate` | closeness scores | a few minutes |
| `python -m common.classify` | classifier trained on generated signals | a few minutes per training, 125 trainings |
| `python -m archive.physics_model.verify` | checks of the physics model | seconds |

`evaluate` and `classify` keep the scores that are already in `results/`. To score again, give another file with `--out`.
Signals of seeds 1-4 are not in the repository; the `generate` and `piae_dt` commands make them.

To use the signals directly:

```python
import numpy as np
d = np.load("results/signals/calibrated_model_seed0.npz")
d["x"]         # windows, [4455, 1024], 12 kHz, in the units of the CWRU files
d["k"]         # fault class 1-9, in the order of common/cwru.py
d["settings"]  # the physical settings of each window, named in d["setting_names"]
```

## Results

Mean ± standard deviation over five seeds, averaged over nine fault types, against real windows that were not used for training. Lower is
better unless noted.

| Measure | Physics model alone | **Calibrated model** | PIAE-DT | Copies of the 5 | Real vs real |
|----|---|---|---|---|---|
| M1 spectral RMSE [dB] | 6.99 ± 0.14 | 3.03 ± 0.27 | 2.01 ± 0.14 | 0.95 ± 0.13 | 0.52 ± 0.03 |
| M2 envelope-spectrum RMSE [dB] | 7.87 ± 0.56 | 2.80 ± 0.12 | 2.54 ± 0.14 | 1.99 ± 0.11 | 0.90 ± 0.04 |
| M3 mean-kurtosis error [%] | 75.6 ± 25.8 | 14.6 ± 3.6 | 18.4 ± 4.1 | 7.4 ± 1.2 | 3.0 ± 1.0 |
| M4 MMD² of 22 features | 1.12 ± 0.03 | 0.48 ± 0.02 | 0.36 ± 0.06 | 0.08 ± 0.01 | 0.01 ± 0.00 |
| M5 C2ST accuracy (0.5 is best) | 1.00 ± 0.00 | 0.99 ± 0.00 | 0.97 ± 0.01 | 0.99 ± 0.01 | 0.58 ± 0.01 |
| Classifier accuracy [%] (higher is better) | not run | 87.3 ± 2.4 | 65.3 ± 9.4 | 59.7 ± 7.4 | 93.0 ± 2.0 |

- The calibrated model is much closer to real signals than the physics model alone. It is the best of the generated
  signals as training data for the classifier (87.3 % against 65.3 % for PIAE-DT).
- PIAE-DT is closer on the two spectral measures and on MMD².
- **The signals are not realistic yet.** A classifier tells them from real ones 99 % of the time (C2ST).
- The results hold for one bearing type on one test rig at 0 hp. The final form of the model was chosen by comparing variants on the
  test windows, so the scores are not fully independent of that choice.

More in `docs/2_signal_generation.pdf`, including all limitations.

**Repeating the numbers.** A run is fixed by its seed. Scoring the stored signals gives exactly the stored scores.
Signals made again from the saved settings agree to the last digit of a 32-bit number. That is enough to move a single
classifier training by about one point.

## Data

Drive-end recordings of the Case Western Reserve University Bearing Data Center, <https://engineering.case.edu/bearingdatacenter>.
They are not included here.

| Class | Save as | Link |
|---|---|---|
| normal | `data/raw/cwru/normal/97.mat` | <https://engineering.case.edu/sites/default/files/97.mat> |
| IR007 | `data/raw/cwru/12k_de/105.mat` | <https://engineering.case.edu/sites/default/files/105.mat> |
| IR014 | `data/raw/cwru/12k_de/169.mat` | <https://engineering.case.edu/sites/default/files/169.mat> |
| IR021 | `data/raw/cwru/12k_de/209.mat` | <https://engineering.case.edu/sites/default/files/209.mat> |
| OR007@6 | `data/raw/cwru/12k_de/130.mat` | <https://engineering.case.edu/sites/default/files/130.mat> |
| OR014@6 | `data/raw/cwru/12k_de/197.mat` | <https://engineering.case.edu/sites/default/files/197.mat> |
| OR021@6 | `data/raw/cwru/12k_de/234.mat` | <https://engineering.case.edu/sites/default/files/234.mat> |
| B007 | `data/raw/cwru/12k_de/118.mat` | <https://engineering.case.edu/sites/default/files/118.mat> |
| B014 | `data/raw/cwru/12k_de/185.mat` | <https://engineering.case.edu/sites/default/files/185.mat> |
| B021 | `data/raw/cwru/12k_de/222.mat` | <https://engineering.case.edu/sites/default/files/222.mat> |

IR, OR and B are faults on the inner race, outer race and ball. 007, 014 and 021 are the fault diameters in mil (0.001 inch),
and @6 is the position of the outer-race fault. All recordings are at 0 hp. The healthy file is stored at 48 kHz and is resampled to 12 kHz by the code.

## References

- Shang Z, Wang Z, Pan C, Li W, Gao M (2026). Physics-informed auto-encoder based on digital twin for rolling bearing fault
  diagnosis under imbalanced sample conditions. *Engineering Applications of Artificial Intelligence* 163, 113017.
- Qin Y, Liu H, Wang Y, Mao Y (2024). Inverse physics-informed neural networks for digital twin-based bearing fault diagnosis
  under imbalanced samples. *Knowledge-Based Systems* 292, 111641.
- Gulrajani I, Ahmed F, Arjovsky M, Dumoulin V, Courville A (2017). Improved training of Wasserstein GANs. *NeurIPS* 30.
- McFadden PD, Smith JD (1984). Model for the vibration produced by a single point defect in a rolling element bearing.
  *Journal of Sound and Vibration* 96(1), 69-82.
- Randall RB, Antoni J (2011). Rolling element bearing diagnostics: a tutorial. *Mechanical Systems and Signal Processing*
  25(2), 485-520.
- Zhang W, Peng G, Li C, Chen Y, Zhang Z (2017). A new deep learning model for fault diagnosis with good anti-noise and
  domain adaptation ability on raw vibration signals. *Sensors* 17(2), 425.
