# Install

Dense-Armor installs with one command. The core needs only NumPy, JAX, SciPy and psutil, and it works on Python 3.10 or later. JAX is the backend of every estimator.

```bash
pip install dense-armor
```

## Optional extras

An extra adds the packages that one part of the library needs. Install it with the name in square brackets, for example `pip install "dense-armor[vision]"`.

| Extra | What it adds |
|---|---|
| `dynamics` | robot controllers (OSQP) and `.xacro` files |
| `vision` | camera (OpenCV), image folder (Pillow), in-memory frames |
| `ros` | rosbag readers |
| `audio` and `data` | WAV, HDF5 and NetCDF |
| `graph` | networkx, for page rank and `to_networkx()` |
| `mcp` | the MCP server for LLM agents |
| `quantum` | Dense-Evolution (NISQ simulator) |
| `sklearn` | the scikit-learn bridge |
| `torch` | the PyTorch bridge |
| `tensorflow` | the TensorFlow bridge |
| `nautilus` | the NautilusTrader bridge (Python 3.12 or newer) |

Two extras go in one command with a comma: `pip install "dense-armor[audio,data]"`.

## Details

`pyproject.toml` defines other extras too: `biomedical`, `causal`, `dag`, `dev`, `docs`, `drone`, `finance-ops`, `finance-stream`, `iot`, `llm`, `mqtt`, `onto` and `river`. This page does not describe them; read their dependencies in `pyproject.toml`.
