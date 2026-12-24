# 01: a tiny autograd engine

Build what PyTorch's `.backward()` does, for single numbers first, then train a small neural net with it.

## Order

1. **Concepts:** derivatives as sensitivity, the chain rule, computation graphs, why gradients add up,
   and why backward needs a topological order.
2. **Build:** `engine.py` (stage 1), then `nn.py` (stage 2).
3. **Notebook:** `notes.ipynb`, the concepts and the code in my own words, including what broke.

## Run the checks

```
python3 check.py          # everything
python3 check.py engine   # stage 1
python3 check.py nn       # stage 2
```

Gradients are checked against finite differences, so any correct design passes.

## Stage 1: `engine.py`

A class `Value` that wraps one float and remembers how it was made, so gradients can flow back through it.

The checks use this interface:

- `Value(3.0)` stores the number in `.data` and starts `.grad` at `0.0`
- `+  -  *  /` between two Values, and with a plain number on either side (`2 * v`, `1 - v`, `2 / v`)
- `-v`, and `v ** k` where `k` is an int or float (not a Value)
- `v.tanh()`, `v.relu()`, `v.exp()`, each returning a new Value
- `out.backward()` fills `.grad` on every Value that `out` depends on, with `out.grad` set to 1

What the checks will catch:

- A Value used twice (`a + a`, `a * a`) must collect gradient from both uses.
- A node may send its gradient back only after everything that uses it has sent theirs.
- A chain of 500 operations must work.

## Stage 2: `nn.py`

- `Neuron(nin, nonlin=True)`: weights and a bias as Values, random in [-1, 1]. Called on `nin` inputs,
  it returns one Value (tanh if `nonlin`, linear otherwise).
- `Layer(nin, nout, nonlin=True)`: `nout` neurons. Returns a list, or one Value when `nout == 1`.
- `MLP(nin, nouts)`: layers `nin -> nouts[0] -> nouts[1] -> ...`, tanh in hidden layers, linear last layer.
- Each has `parameters()` (flat list of Values) and `zero_grad()`.

Done when the checks pass and a training loop gets MSE under 0.01 on:

```
xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]
```

## Stage 3 (stretch): the same engine on numpy arrays

`Tensor` with matmul, elementwise ops and `sum()`. The hard part is broadcasting: a gradient has to be
summed back down to the shape of the input it belongs to.
