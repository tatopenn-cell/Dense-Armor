# Speed

The per-sample cost of the main estimators and of the robot-side
components. Every number on this page comes from a single run of
`benchmarks/speed.py`; the script writes the JSON, the JSON is read
here. Full log and machine in `benchmarks/speed_log.md`.

## Machine

| field | value |
|---|---|
| cpu | Intel(R) Xeon(R) CPU @ 2.20GHz |
| cores | 2 |
| python | 3.13.16 |
| platform | Linux-6.6.122+-x86_64-with-glibc2.39 |
| numpy | 2.2.6 |
| jax | 0.11.1 |
| seeds | 20 |
| samples per seed | 2000 (first 200 discarded) |

## Estimators

| component | median µs | p99 µs | p99.9 µs | max µs |
|---|---|---|---|---|
| Hoeffding tree | 9.1 | 18.1 | 52.2 | 60.8 |
| Gaussian naive Bayes | 44.2 | 85.8 | 127.3 | 203.3 |
| Adaptive random forest (10 models) | 754.1 | 1374.0 | 1683.7 | 2032.3 |
| Half-Space Trees (25 trees) | 1285.2 | 2412.3 | 3234.9 | 4061.5 |
| ADWIN (`update`) | 9.5 | 16.2 | 30.3 | 59.7 |

## Robot side

| component | median µs | p99 µs | p99.9 µs | max µs | share of 1 kHz at the max |
|---|---|---|---|---|---|
| rate_limited_follower | 36.5 | 76.7 | 2116.9 | 9167.5 | 917% |
| cbf_safety_filter | 0.9 | 1.3 | 13.9 | 154.9 | 15.5% |
| kinematic_tracking_controller | 8.1 | 21.5 | 56.6 | 4184.0 | 418% |
| RigidBodyModel.mass_matrix | 66.3 | 2444.6 | 3913.4 | 4413.9 | 441% |
| RigidBodyModel.gravity_forces | 55.0 | 1320.1 | 3394.3 | 5192.6 | 519% |

Every component has a median inside the 1 kHz budget of a robot control
loop. The four that exceed it at the maximum are listed with the cause in
`benchmarks/speed_log.md`.

## Compiled core

Two small parts can be compiled, and the library uses them when they are there: the window of `ADWIN` and the descent of the trees of `HalfSpaceTrees`. Without the compiled parts the classes use their Python code and nothing changes. The compiled code makes the same operations in the same order, and the tests compare the flags of `ADWIN` and the scores and the counts of `HalfSpaceTrees` bit for bit.

From version 1.9.0 the wheels on PyPI already hold the compiled parts for Linux (x86_64), Windows (x86_64) and macOS (Intel and Apple Silicon), Python 3.10 to 3.13: `pip install dense-armor` is enough there. The other platforms get the pure-Python wheel.

To compile from the sources, with Cython and a C compiler installed, from the repository root:

    pip install cython
    DENSE_ARMOR_CYTHON=1 pip install --no-build-isolation .

`python benchmarks/compiled_core.py` prints the cost with the install that you have. One run on a 2-core Xeon at 2.20 GHz (60000 updates of `ADWIN`, 1500 samples of `HalfSpaceTrees` after 300 of warm-up):

| component | Python µs | compiled µs |
|---|---|---|
| ADWIN `update`, no limit | 27.3 | 0.73 |
| ADWIN `update`, `max_window=200` | 22.0 | 0.63 |
| Half-Space Trees, score and learn of one sample | 1041.8 | 274.7 |

The rest of the time of `HalfSpaceTrees` is the normalisation of the sample and the threshold, which stay in Python.

## How to reproduce

From the repository root:

    python benchmarks/speed.py

The script writes a JSON next to the working directory and prints the
per-component table. It reads only the library under `dense_armor/` and
the standard library.
