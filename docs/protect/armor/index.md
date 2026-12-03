# Armor

Dense-Armor is made of algorithms: detectors of anomalies and of drift, classifiers, regressors, and guards that say when a limit is violated. `Armor` is how you put one of them to work. You hand it an algorithm, and it gives you back an [Orca](../orca/index.md) that has that algorithm among its opinions, so that on every sample Orca reads what the algorithm says together with what the others say, puts it all into one label and proposes what to do. Your data is never changed: the proposal is a proposal, and the decision stays with you.

## The map of Armor

Click a page to open it.

<object type="image/svg+xml" data="../../assets/maps/armor.svg" style="width:100%"></object>

## Pages

- **[Call](../armor_call.md)** — `arm(thing, name, orca)`: what you pass, what you get back, and why you arm everything before the first sample.
- **[Kinds](../armor_kinds.md)** — what `arm` does with a guard, with an algorithm that needs the true value, and with anything else.
- **[Output](../armor_output.md)** — what comes out of Orca for an armed algorithm: a score and a flag under your name.

The algorithms themselves, the detectors, the classifiers and the guards, are described in their own sections of the library: this page is only about arming them.

## Details

### A wrong print

The script is `archive/armor_1d/armor_orca_1d.py`, run from the repository with `python -m archive.armor_1d.armor_orca_1d`. A close of the S&P 500 fixture is multiplied by 1.10 at 29 positions, one at a time; in the returns it becomes two large moves of opposite sign on consecutive days. Orca armed with a `HampelScorer` of window 10 labels `spike` a sample within one day of the error in 29 cases out of 29. On the same series without an error it labels 45 samples out of 1,253 as `spike`, about 3.6 %: each one is a proposal that you may refuse.

### Limits

- A classifier or a regressor armed without the true value gives no opinion. Their thresholds, 0.5 for the surprise and 3.0 for the robust z of the error, are choices of the library and have not been measured.
- Orca costs about 4 ms for a sample, 12 ms with the pressure valve: it is not for a tight control loop.
- `arm` returns a new `Orca` each time, with everything armed so far; arm everything before the first `update`.
- The measure above is one series, one size of error and one position grid: it shows what the tools do there, not a general rate.

## API reference

::: dense_armor.armor.Armor
    options:
      members:
        - arm

---

**See also**: [Orca](../orca/index.md) — the orchestrator that `arm` feeds.
