# Padua points: how do I rebuild a function on a rectangle or a box from a few samples, and integrate it?

A sensor, a pricing model or a simulation gives you a smooth function only at the points you ask for, and each point costs something. The Padua points are a way to choose those points: `(n+1)(n+2)/2` points of a rectangle from which a polynomial of total degree `n` is rebuilt exactly, about half of the `(n+1)^2` of a tensor grid. `Padua2DInterpolator` does this in two variables. `Padua3DStackInterpolator` does it in three, with `(n+1)(n+2)(n+3)/6` points of a box. Both follow the same steps: ask for the `nodes()`, measure there, `fit` the values, then `predict` anywhere, `integrate` the interpolant or use the `cubature_weights()` as the weights of an integral over the whole region.

Both classes compute in float64 whatever the default dtype of the library is, and return NumPy arrays. They are batch tools: there is no `learn_one`.

## 1. A function on a rectangle

`Padua2DInterpolator(degree, family, domain)` takes the degree `n`, the family (0 to 3, the points rotated by that many times 90 degrees) and the rectangle `(a1, b1, a2, b2)`. Here `exp(x + y)` on `[0, 2] x [-1, 3]` at degree 20.

```python
import numpy as np
from dense_armor.core.signals.padua import Padua2DInterpolator

f = Padua2DInterpolator(degree=20, family=0, domain=(0.0, 2.0, -1.0, 3.0))
nodes = f.nodes()
f.fit(lambda x, y: np.exp(x + y))
q = np.random.default_rng(0).uniform([0.0, -1.0], [2.0, 3.0], size=(1000, 2))
err = np.abs(f.predict(q) / np.exp(q.sum(axis=1)) - 1).max()
exact = (np.exp(2) - 1) * (np.exp(3) - np.exp(-1))
print(len(nodes), f"{err:.1e}", f"{abs(f.integrate() / exact - 1):.1e}")
```

```
231 2.1e-14 2.2e-16
```

The function is called once with the 231 nodes; `fit` also takes the array of the 231 values, in the order of `nodes()`. The largest relative error on 1000 random points is 2.1e-14, and the integral of the interpolant matches the exact one to 2.2e-16. A point outside the rectangle gives `nan`, not an error: `f.predict([[1.0, 1.0], [3.0, 1.0]])` returns `[7.3890561, nan]`.

## 2. The cubature weights

`cubature_weights()` returns one weight per node such that the sum of `weight * value` is the integral of the interpolant over the rectangle, exact for the polynomials of total degree at most `n`. The nodes and the weights discretise an integral equation on the rectangle.

```python
w = f.cubature_weights()
print(round(float(w.sum()), 12), f"{abs(w @ np.exp(nodes.sum(axis=1)) / exact - 1):.1e}", int((w < 0).sum()))
```

```
8.0 2.2e-16 2
```

The weights add up to the area of the rectangle, 8. Two of the 231 are negative: the weights are not all positive.

## 3. A volatility surface in strike and maturity

An implied-volatility surface is smooth in the strike `K` and the maturity `T`, and each quote has a cost. With 91 quotes at the Padua nodes of `[80, 120] x [0.25, 2]` the surface is rebuilt at any `(K, T)`, and its total variance integrated.

```python
import numpy as np
from dense_armor.core.signals.padua import Padua2DInterpolator


def sigma(k, t):
    return 0.2 + 0.05 * np.exp(-t) + 0.0004 * (k - 100.0) ** 2 / 100.0 * np.exp(-t / 2) - 0.0002 * (k - 100.0)


surface = Padua2DInterpolator(degree=12, domain=(80.0, 120.0, 0.25, 2.0))
nodes = surface.nodes()
quotes = sigma(nodes[:, 0], nodes[:, 1])
surface.fit(quotes)
k, t = np.meshgrid(np.linspace(80, 120, 41), np.linspace(0.25, 2.0, 15))
print(len(nodes), f"{np.abs(surface.predict(k, t) - sigma(k, t)).max():.1e}")
w = surface.cubature_weights()
print(round(float(w @ (quotes**2 * nodes[:, 1])), 6))
```

```
91 3.3e-16
```
```
3.634364
```

The surface of this example is smooth (a quadratic in the strike, exponentials in the maturity), so 91 quotes reproduce it to 3.3e-16. For a real surface the error is the error of the interpolation of your function, and it is not known in advance.

## 4. A field in a box

`Padua3DStackInterpolator(degree, domain, rotations)` takes the box `(a1, b1, a2, b2, a3, b3)`. A drone flies in a volume of 20 m by 10 m by 5 m, and a smooth field (a concentration, a wind component, a potential) is sampled at the 1771 nodes of degree 20.

First the nodes. The plot below is interactive: drag it to rotate, scroll to zoom, and use the buttons to switch between five sets of 286 points (degree 10): the stack of Padua curves with Leja heights, which is what `Padua3DStackInterpolator` uses, the same stack with Lobatto heights, a parity lattice, the approximate Fekete points and their permutation-symmetric selection. The last four are the constructions that the paper compares the stack with. The colour is the height `z`. The plot loads Plotly from a CDN, so it needs a connection.

<iframe src="../../assets/padua/cube_geometric.html" width="100%" height="560" style="border: 1px solid #ccc;" title="Interactive 3D plot of the point sets for degree 10"></iframe>

![A stack of Padua curves with Leja heights for degree 10: the curve of each layer, from the layer of degree 10 at the top to the single point of degree 0, and the 286 points on them](../assets/padua/stack_n10.png)

The same stack, one layer per height, and the other constructions of the paper at degree 8 (165 points):

![The point sets for degree 8: stacked Padua layers, approximate Fekete points and the Fekete points forced to be symmetric under permutations of the coordinates; each set has 165 points](../assets/padua/points_n8.png)

```python
import time
import numpy as np
from dense_armor.core.signals.padua import Padua3DStackInterpolator


def field(x, y, z):
    return np.exp(-((x - 12.0) ** 2 + (y - 4.0) ** 2) / 60.0 - z / 5.0) * (1.0 + 0.3 * np.sin(x / 4.0))


box = (0.0, 20.0, 0.0, 10.0, 0.0, 5.0)
f = Padua3DStackInterpolator(degree=20, domain=box)
t0 = time.time()
f.fit(field)
print(f.n_nodes, f"{time.time() - t0:.2f} s")
q = np.random.default_rng(6).uniform(box[::2], box[1::2], size=(1000, 3))
print(f"{np.abs(f.predict(q) - field(*q.T)).max():.1e}")
print(round(f.integrate(), 6), round(float(f.cubature_weights() @ field(*f.nodes().T)), 6))
```

```
1771 0.04 s
2.1e-08
354.843432 354.843432
```

The field is rebuilt from 1771 samples to an absolute error of 2.1e-8 at 1000 random points, in 0.04 s. The integral over the volume is 354.843432 both from the coefficients (`integrate()`) and from the weights. A tensor Gauss-Legendre rule with 40 points per axis differs from it by a relative 1.2e-9, which is the error of the interpolation itself.

## 5. Cubature in three variables, and the machine epsilon

The cubature weights of the stack are computed layer by layer. For `exp(x + y + z)` on the cube `[-1, 1]^3`, whose integral is `(2 sinh 1)^3`:

```python
import time
import numpy as np
from dense_armor.core.signals.padua import Padua3DStackInterpolator

exact = (2 * np.sinh(1.0)) ** 3
for n in (12, 16, 20):
    f = Padua3DStackInterpolator(degree=n)
    t0 = time.time()
    w = f.cubature_weights()
    dt = time.time() - t0
    s = float(w @ np.exp(f.nodes().sum(axis=1)))
    print(n, f.n_nodes, f"{abs(s / exact - 1):.1e}", round(float(np.abs(w).sum()), 1), f"{dt:.3f} s")
```

```
12 455 5.9e-10 24.6 0.028 s
16 969 7.5e-13 33.8 0.018 s
20 1771 1.1e-16 39.4 0.031 s
```

The columns are the degree, the number of nodes, the relative error of the integral, the sum of the absolute values of the weights, and the time of the weights. The error falls to the machine epsilon at degree 20 for this function.

![Left: the error of the integral of exp(x+y+z) over the cube against the degree, layer by layer and with the dense solve, with one family and with the cycle of four rotations; the dotted line is the machine epsilon times the integral. Right: the time of the weights against the number of nodes](../assets/padua/cubature.png)

The figure is the measurement of the paper up to degree 30 (5456 nodes): the error comes within a few units of the machine epsilon from degree 20 and stays there, the layer-by-layer weights are more accurate than the dense ones, and the time of the weights grows much more slowly than that of the dense solve.

## Details

### References

- Caliari, M., De Marchi, S., Sommariva, A. and Vianello, M. (2008). *Near-optimal interpolation and quadrature in two variables: the Padua points.* Poster, 5th European Congress of Mathematics, Amsterdam. The points, the weights `w`, the interpolant with the halved coefficient `(n, 0)` and the cubature weights are the ones of the poster.
- Pennacchio, S. (2026). *The Padua points in two variables, a fast implementation, and stacks of Padua curves in three variables.* [Paper](https://tatopenn-cell.github.io/Dense-Evolution-Discovery/papers/padua_points/). The cosine sums by the FFT, the stack with Leja heights and the layer-by-layer reconstruction and weights are the ones of that paper, with the measurements quoted here.

### Choices stated explicitly

- **Construction.** In two variables the coefficients are computed with two cosine transforms along the grid, each by a real FFT, in `O(n^2 log n)` operations; the evaluation takes `O(n^2)` per point, and `integrate()` takes `O(n^2)` from the coefficients. The cubature weights take `O(n^2 log n)`.
- **The stack.** The layer `i` of `n + 1` holds the Padua points of degree `n - i` at the height `z_i`, a Leja sequence of `[-1, 1]` (it starts at 1 and each next height maximises the product of the distances to the previous ones), mapped to the box. With `rotations="cycle"` (the default) the layer is rotated by `90 * (i mod 4)` degrees; `"fixed"` uses no rotation. The set is unisolvent for any distinct heights. `fit` writes the interpolant in the Newton form in `z`: each layer is a two-variable Padua interpolation once the lower layers are subtracted, so the matrix of `N x N` is never built. The cost is `O(n^6)` operations in the worst case, with small matrices.
- **Parameters.** `degree`, `family`, `domain` and `rotations` are stored as given. A degree below 1, a family outside 0 to 3, a `rotations` that is neither `"cycle"` nor `"fixed"`, or a domain that is not a finite box with `a < b` raises `ValueError` when the object is made; `fit` raises it on a wrong number of values, and `predict` and `integrate` raise it before `fit`.
- **Learned state.** The coefficients are in `coef_`, so `state_dict`, `clone` and pickling work as in the rest of the library.
- **Float64 and JAX.** The classes compute in float64 and return NumPy arrays. A JAX array is accepted as input and converted with `numpy.asarray`; the interpolators are not differentiable through JAX.

### Measured cost

On the machine of this page: the 3D fit at degree 20 (1771 nodes) takes 0.04 s. In the measurements of the paper on a cloud CPU, the cubature weights of the stack at degree 30 (5456 nodes) take 0.14 s against 4.1 s for a dense solve of the interpolation matrix, with the same weights to 3.3e-15, and the reconstruction takes 0.09 s.

### Not covered

- **The cubature of the stack is not stable as the two-variable one is.** For `exp(x + y + z)` on the cube the integral has an error of 3.6e-15 at degree 20 and at most 1.4e-14 up to degree 30 (paper), but the weights are not positive: the sum of their absolute values is 27 to 61 for degrees 20 to 30 in a cube of volume 8, and does not tend to 8. The error quoted is that of one smooth function; no bound for other integrands is claimed.
- **The Lebesgue constant of the stack** was measured, not proved: between 0.67 and 1.19 times that of the approximate Fekete points for degrees 4 to 30 (737 against 784 at degree 30). It is a lower bound taken at test points.
- **Degrees above 30** in three variables were not run. The interpolation error of a function that is not smooth (a kink, a jump) is not reduced by the degree as fast as the examples above, and was not measured.
- **The choice of Leja heights and of the rotation cycle** was made by measuring (paper); nothing in the library or the paper explains it.

The Lebesgue constant of the stack against the degree, measured up to degree 30, with the approximate Fekete points in black (a lower bound at test points; the parity lattice was measured with earlier test points, as the legend of the figure says): the stack with Leja heights follows it, the stacks with Lobatto or Gauss-Chebyshev heights and the parity lattice do not.

![The Lebesgue constant of the stacks of Padua curves, of the parity lattice and of the approximate Fekete points against the degree](../assets/padua/geometric_convergence.png)
