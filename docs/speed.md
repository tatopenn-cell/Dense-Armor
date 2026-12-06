# Speed

The per-sample cost of the main estimators, of the models with a sparse path and of the robot-side
functions, with Dense-Armor 2.0.0 installed from PyPI, compiled core included. Every number
on this page, except the section on the compiled core, comes from one run of `benchmarks/speed.py`,
which writes `benchmarks/speed.json`.

The times of a machine are not those of another. This run is on a laptop; the earlier version of this
page was measured on a 2-core server, so the two cannot be compared line by line.

## Machine

| field | value |
|---|---|
| cpu | Intel64 Family 6 Model 142 Stepping 10, GenuineIntel |
| cores | 8 |
| python | 3.12.10 |
| platform | Windows-11-10.0.26300-SP0 |
| numpy | 2.5.5 |
| jax | 0.12.1 |
| seeds | 20 |
| samples per seed | 2000 (first 200 discarded) |

## Estimators

One predict (or score) and one learn of a sample with 4 features, on a stream with a sudden change.
Each cell is the median over the seeds.

| component | median µs | p99 µs | p99.9 µs | max µs |
|---|---|---|---|---|
| Hoeffding tree | 14.6 | 26.2 | 61.4 | 67.8 |
| Gaussian naive Bayes | 67.8 | 85.4 | 160.9 | 186.3 |
| Half-Space Trees (25 trees) | 193.6 | 445.6 | 536.7 | 655.0 |
| Adaptive random forest (10 models) | 451.9 | 806.4 | 1,107.8 | 1,325.3 |
| ADWIN (`update`) | 0.9 | 1.1 | 1.3 | 11.0 |

## Sparse models

One `predict_one` and one `learn_one` with `AdaGrad`, 10 features present out of 16,384.

| component | median µs | p99 µs | p99.9 µs | max µs |
|---|---|---|---|---|
| LinearRegression | 58.9 | 81.4 | 126.7 | 169.1 |
| LogisticRegression | 65.6 | 88.4 | 122.0 | 159.5 |
| FMClassifier (k=4) | 255.7 | 328.0 | 652.8 | 696.8 |
| FwFMClassifier (k=4, 10 fields) | 557.6 | 1,496.0 | 3,019.1 | 7,480.1 |
| HOFMClassifier (degree 3, k=2) | 639.1 | 831.3 | 1,386.8 | 2,266.3 |

## Robot side

One call, on fixed shapes. The inputs are those written in the script: 9 values, 9 joints, and the
Panda arm at the zero pose with `mass_matrix` and `gravity_forces` compiled with `jax.jit`.

| component | median µs | p99 µs | p99.9 µs | max µs |
|---|---|---|---|---|
| rate_limited_follower (9 values) | 70.6 | 154.2 | 213.8 | 325.9 |
| cbf_safety_filter | 0.6 | 1.0 | 1.4 | 33.4 |
| kinematic_tracking_controller (9 joints) | 17.6 | 25.3 | 48.7 | 95.8 |
| RigidBodyModel.mass_matrix (panda, jit) | 289.3 | 410.4 | 484.3 | 575.1 |
| RigidBodyModel.gravity_forces (panda, jit) | 84.0 | 117.1 | 157.9 | 226.7 |

Every median above is below 1 ms, the period of a 1 kHz control loop. Above it at the maximum:
FwFMClassifier (k=4, 10 fields), HOFMClassifier (degree 3, k=2). A maximum on a laptop with a general-purpose system is not a
guarantee for a control loop.

## Compiled core

Two small parts can be compiled, and the library uses them when they are there: the window of `ADWIN` and the descent of the trees of `HalfSpaceTrees`. Without the compiled parts the classes use their Python code and nothing changes. The compiled code makes the same operations in the same order, and the tests compare the flags of `ADWIN` and the scores and the counts of `HalfSpaceTrees` bit for bit.

From version 1.9.0 the wheels on PyPI already hold the compiled parts for Linux (x86_64), Windows (x86_64) and macOS (Intel and Apple Silicon), Python 3.10 to 3.13: `pip install dense-armor` is enough there. The other platforms get the pure-Python wheel.

From the sources (`pip install .`, or `pip install git+https://github.com/tatopenn-cell/Dense-Armor`) the compiled parts are built by default, when Cython and a C compiler are found. If either is missing the build goes on without them, with no error, and the classes use their Python code. Two variables change this:

    DENSE_ARMOR_CYTHON=0 pip install .    never compile
    DENSE_ARMOR_CYTHON=1 pip install .    compile, and stop with an error if the build fails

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

It writes `benchmarks/speed.json` and prints it. `benchmarks/speed_log.md` keeps the earlier runs.
