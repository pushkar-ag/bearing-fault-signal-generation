"""
CWRU bearing data: load and check the drive-end records.

Ten classes, all 0 HP and about 1797 rpm, drive-end SKF 6205: healthy, and inner-race, outer-race and
ball faults of 7, 14 and 21 mil. Everything leaves this module at 12 kHz.

The raw files are never changed. Two properties of the files matter:
  - The healthy record is stored at 48 kHz although the CWRU page gives no rate for it. Read as 12 kHz it
    shows spectral lines at quarter multiples of the shaft speed, which the rig cannot make. It is
    resampled here with an anti-alias filter.
  - Some CWRU files hold variables of other records, so a file must contain exactly one "*_DE_time".

Run  python -m common.cwru  for a short data report.
"""

import hashlib
import os

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The recordings are part of the repository. Set CWRU_DIR to read them from another folder.
RAW_DIR = os.environ.get("CWRU_DIR", os.path.join(ROOT, "data", "raw", "cwru"))

RATE_HZ = 12000.0           # sampling rate of every signal used here [Hz]
WIN = 1024                  # samples per window (85.3 ms)

# k      class index used by every network, table and random stream
# label  position of the class in the one-hot input of PIAE-DT (healthy, inner, ball, outer)
CLASSES = [
    {"k": 0, "label": 0, "name": "normal", "fault_type": "normal", "size_mil": 0,
     "file": "normal/97.mat", "stored_rate_hz": 48000.0,
     "sha256": "16BF48BABCF1C7AC224BC1A81CD9EAFDB27E42D5CF559761907E067E8EEADF3C"},
    {"k": 1, "label": 1, "name": "IR007", "fault_type": "inner", "size_mil": 7,
     "file": "12k_de/105.mat", "stored_rate_hz": 12000.0,
     "sha256": "F80B0EA04FD06B372A0EAEC7C056543EA37E4BB4727A5B173D2A5BACD2AA9CAB"},
    {"k": 2, "label": 2, "name": "IR014", "fault_type": "inner", "size_mil": 14,
     "file": "12k_de/169.mat", "stored_rate_hz": 12000.0,
     "sha256": "F5448673725C4EA2735FE7D3FE4B16AD82B217EAC6B62C4BF351C4549B0A5229"},
    {"k": 3, "label": 3, "name": "IR021", "fault_type": "inner", "size_mil": 21,
     "file": "12k_de/209.mat", "stored_rate_hz": 12000.0,
     "sha256": "9F723D6D9D2EBA714C6DC50F99321DFFA73D8B1E4D3605675B2C2251511EFF80"},
    {"k": 4, "label": 7, "name": "OR007@6", "fault_type": "outer", "size_mil": 7,
     "file": "12k_de/130.mat", "stored_rate_hz": 12000.0,
     "sha256": "35A095307D0971477049B343A1B5981DDE465A58FB7F233AD89B035068C1717D"},
    {"k": 5, "label": 8, "name": "OR014@6", "fault_type": "outer", "size_mil": 14,
     "file": "12k_de/197.mat", "stored_rate_hz": 12000.0,
     "sha256": "FA571B47CD942F9514A920B403FB7C053CD442BB2963A360A96D0F61432F03E9"},
    {"k": 6, "label": 9, "name": "OR021@6", "fault_type": "outer", "size_mil": 21,
     "file": "12k_de/234.mat", "stored_rate_hz": 12000.0,
     "sha256": "EBCBDB96612E8085BBDBF81F0E5E8E8A8D1A693D1EC559C4894F7792771AA9B2"},
    {"k": 7, "label": 4, "name": "B007", "fault_type": "ball", "size_mil": 7,
     "file": "12k_de/118.mat", "stored_rate_hz": 12000.0,
     "sha256": "B00628F8DD8D1D930AF77FA465D1E5CDB385FE259489053F91F3680BDA7F640E"},
    {"k": 8, "label": 5, "name": "B014", "fault_type": "ball", "size_mil": 14,
     "file": "12k_de/185.mat", "stored_rate_hz": 12000.0,
     "sha256": "5BEA2C60F177215BA3EC4AE287FAF745D7E14AED1A12EFE9E37B27C27044BAFC"},
    {"k": 9, "label": 6, "name": "B021", "fault_type": "ball", "size_mil": 21,
     "file": "12k_de/222.mat", "stored_rate_hz": 12000.0,
     "sha256": "FCC0EE740FA123B1F4683F555458891719EFB2857AFD9FDEE63E8FDE0ED14469"},
]
NAMES = [c["name"] for c in CLASSES]
FAULT_K = [c["k"] for c in CLASSES if c["fault_type"] != "normal"]      # 1..9


def file_sha256(path):
    """SHA-256 of a file as an upper-case hex string."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_record(relative_file, expected_sha256):
    """Read one .mat file: (drive-end signal, shaft speed [rpm], name of the drive-end variable)."""
    path = os.path.join(RAW_DIR, relative_file)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing. README.md lists the files and their sources.")
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise ValueError(f"{relative_file}: checksum {actual} does not match {expected_sha256}")
    data = loadmat(path)
    keys = [key for key in data if not key.startswith("__")]
    de_keys = [key for key in keys if key.endswith("_DE_time")]
    if len(de_keys) != 1:
        raise ValueError(f"{relative_file}: expected exactly one *_DE_time variable, found {de_keys}")
    rpm_keys = [key for key in keys if key.endswith("RPM")]            # e.g. X105RPM
    rpm = float(np.asarray(data[rpm_keys[0]]).ravel()[0]) if rpm_keys else None
    return np.asarray(data[de_keys[0]], dtype=float).ravel(), rpm, de_keys[0]


def load_class(c):
    """(signal at 12 kHz, rpm) of one class."""
    signal, rpm, _ = load_record(c["file"], c["sha256"])
    ratio = int(c["stored_rate_hz"] / RATE_HZ)
    if ratio != 1:
        signal = resample_poly(signal, 1, ratio)        # low-pass filtered, so nothing folds back below 6 kHz
    return signal, rpm


def load_signals():
    """{k: (signal at 12 kHz, rpm)} for all ten classes."""
    return {c["k"]: load_class(c) for c in CLASSES}


def main():
    print(f"{'k':>2} {'class':8} {'file':15} {'variable':12} {'rpm':>5} {'samples at 12 kHz':>18} {'length [s]':>11}")
    for c in CLASSES:
        _, rpm, key = load_record(c["file"], c["sha256"])
        signal, _ = load_class(c)
        print(f"{c['k']:>2} {c['name']:8} {c['file']:15} {key:12} {rpm:>5.0f} {len(signal):>18} "
              f"{len(signal) / RATE_HZ:>11.2f}")


if __name__ == "__main__":
    main()
