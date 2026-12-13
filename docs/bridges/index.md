# Bridges: using Dense-Armor with other libraries

Dense-Armor estimates one sample at a time; scikit-learn estimates in a `fit` over the whole table. A bridge lets each side use the other without rewriting an algorithm.

## What a bridge is

A bridge does not replace an algorithm. It makes a Dense-Armor object usable where the other library expects its own interface, and the other way round, with a test that the numbers agree.

## Available bridges

| Library | Page | Extra |
|---|---|---|
| scikit-learn | [sklearn](sklearn.md) | `pip install dense-armor[sklearn]` |
| PyTorch | [torch](torch.md) | `pip install dense-armor[torch]` |
| TensorFlow | [tensorflow](tensorflow.md) | `pip install dense-armor[tensorflow]` |
| river | [river](river.md) | `pip install dense-armor[river]` |
| MQTT | [mqtt](mqtt.md) | `pip install dense-armor[mqtt]` |
| NautilusTrader | [nautilus](nautilus.md) | `pip install dense-armor[nautilus]` (Python 3.12 or newer) |
| LLM agents | [llm](llm.md) | none: `embed` is supplied by the caller |
| Boost.Math (Padua points) | [boost_math](boost_math.md) | none: it uses the compiled `boost.math.interpolators` if it is installed, and NumPy if not |
| scikit-learn tools on the classes of `ml/` | [ml/sklearn](../ml/sklearn.md) | `pip install dense-armor[sklearn]` |

The imports of a bridge are optional: `import dense_armor` works without the other library installed, and the bridge module raises a `ModuleNotFoundError` that names the extra when the other library is missing. The Boost.Math bridge is the exception: without the compiled module it falls back to NumPy.
