<p align="center">
<img width="1800" height="400" alt="banner_nuovo" src="https://github.com/user-attachments/assets/9557ee09-fc5d-4ae9-8e1a-684017013f6e" />
</p>

<p align="center">
  <img alt="tests" src="https://github.com/tatopenn-cell/Dense-Armor/actions/workflows/tests.yml/badge.svg">
  <a href="https://codecov.io/gh/tatopenn-cell/Dense-Armor"><img alt="codecov" src="https://codecov.io/gh/tatopenn-cell/Dense-Armor/branch/master/graph/badge.svg"></a>
  <a href="https://pypi.org/project/dense-armor"><img alt="pypi" src="https://img.shields.io/pypi/v/dense-armor.svg"></a>
  <a href="https://doi.org/10.5281/zenodo.24352804"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.24352804.svg"></a>
  <img alt="license" src="https://img.shields.io/badge/license-AGPL_3.0-blue.svg">
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-blue.svg">
  <img alt="vision" src="https://img.shields.io/badge/vision-native-9cf.svg">
  <img alt="robot control" src="https://img.shields.io/badge/robot%20control-rate%20limit%20%2B%20CBF-9cf.svg">
  <img alt="backend" src="https://img.shields.io/badge/backend-JAX-orange.svg">
  <img alt="nan" src="https://img.shields.io/badge/NaN--safe-yes-brightgreen.svg">
  <a href="https://tatopenn-cell.github.io/Dense-Armor/"><img alt="docs" src="https://img.shields.io/badge/docs-tatopenn--cell.github.io-00e5ff?style=flat-square"></a>
</p>

<h3 align="center">Primitives for streams that never stop, and Orca, the orchestrator that ties them together</h3>

<p align="center"><strong>One sample in, one answer out: online, deep and batch learning on JAX, in microseconds. Built to run inside the loop, and to be defended in front of a reviewer.</strong></p>

<p align="center">📖 <a href="https://tatopenn-cell.github.io/Dense-Armor/"><strong>Documentation, API reference, quick guide →</strong></a></p>

<p align="center"><a href="https://github.com/tatopenn-cell/Dense-Armor/archive/refs/heads/master.zip"><img alt="Download for Windows" src="https://img.shields.io/badge/Download-for_Windows-0078D4?style=for-the-badge&logo=windows&logoColor=white"></a> <a href="https://tatopenn-cell.github.io/Dense-Armor/finance/dashboard/"><img alt="How to run" src="https://img.shields.io/badge/Dashboard-how_to_run-2ea44f?style=for-the-badge&logo=gitbook&logoColor=white"></a></p>

<!-- usable-map:start -->
<p align="center"><a href="https://tatopenn-cell.github.io/Dense-Armor/api/general/"><img src="docs/assets/maps/jobs.png" alt="The map of Dense-Armor by job: what you want to do, and the domains that serve it" width="860"></a></p>
<!-- usable-map:end -->

---

## What it is

Dense-Armor is a low-level learning toolkit on three levels: online learning, deep learning and machine learning. The same `learn_one` / `predict_one` / `score_one` contract runs on a market tick, a neural network mini-batch, a drone sensor stream or a robot joint. It is for Python developers whose data arrives one sample at a time and whose model has to learn, or stay stable, while it runs.

**Orca** is the orchestrator. For each sample it reads the opinions of the tools of the library, gives one label (`clean`, `limit`, `deviating`, `spike`, `regime`, `unknown`) and proposes what to do about it. It never changes your data. [Orca guide →](https://tatopenn-cell.github.io/Dense-Armor/protect/orca/)

```bash
pip install dense-armor
```

Optional extras (`vision`, `dynamics`, `audio`, `ros`, the bridges) are in the [install guide](https://tatopenn-cell.github.io/Dense-Armor/install/).

**Start here:** [Robot](https://tatopenn-cell.github.io/Dense-Armor/robot/) · [Vision](https://tatopenn-cell.github.io/Dense-Armor/vision/) · [Finance](https://tatopenn-cell.github.io/Dense-Armor/finance/)

## Where to go next

- [Getting started](https://tatopenn-cell.github.io/Dense-Armor/getting-started/)
- [Why this library exists](https://tatopenn-cell.github.io/Dense-Armor/why/)
- [Speed table](benchmarks/speed_log.md)
- [Arm and Orca](https://tatopenn-cell.github.io/Dense-Armor/protect/orca/)
- [Finance](https://tatopenn-cell.github.io/Dense-Armor/finance/)
- [API reference](https://tatopenn-cell.github.io/Dense-Armor/api/)
- [Changelog](https://tatopenn-cell.github.io/Dense-Armor/changelog/)
- [Sister project (Dense-Evolution)](https://github.com/tatopenn-cell/Dense-Evolution)

## Citation, license, contact

Cite it with the [DOI](https://doi.org/10.5281/zenodo.24352804) (see [`CITATION.cff`](CITATION.cff)). License: AGPL 3.0, see [`LICENSE`](LICENSE). Maintained by [Salvatore Pennacchio](mailto:jtatopenn@libero.it); issues and pull requests on [GitHub](https://github.com/tatopenn-cell/Dense-Armor/issues), questions in [Discussions](https://github.com/tatopenn-cell/Dense-Armor/discussions). To contribute, see the [guide](https://tatopenn-cell.github.io/Dense-Armor/contributing/).
