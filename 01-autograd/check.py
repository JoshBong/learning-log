"""Checks for project 1. Usage: python3 check.py [engine | nn]   (default: both)

Gradients are compared against finite differences, so any correct design passes.
"""

import importlib
import math
import os
import random
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("AUTOGRAD_DIR", HERE))
sys.setrecursionlimit(max(sys.getrecursionlimit(), 3000))

H = 1e-6
TOL = 1e-4


def close(a, b, tol=TOL):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def grad_check(f, xs):
    """f takes a list of Values and returns one Value. Compares autograd with finite differences."""
    from engine import Value

    vals = [Value(x) for x in xs]
    out = f(vals)
    out.backward()
    plain = lambda zs: f([Value(z) for z in zs]).data
    for i, x in enumerate(xs):
        up = list(xs); up[i] = x + H
        dn = list(xs); dn[i] = x - H
        num = (plain(up) - plain(dn)) / (2 * H)
        assert close(vals[i].grad, num), f"input {i}: autograd grad {vals[i].grad:.6f}, expected {num:.6f}"
    return out


# ---------------- stage 1: engine ----------------

def t_value_basics():
    from engine import Value
    v = Value(3.0)
    assert v.data == 3.0, ".data should hold the number"
    assert v.grad == 0.0, ".grad should start at 0.0"


def t_forward():
    from engine import Value
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    d = a * b + c
    assert close(d.data, 4.0), f"2*-3+10 should be 4, got {d.data}"


def t_simple_grads():
    from engine import Value
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    d = a * b + c
    d.backward()
    assert close(d.grad, 1.0), "the output's own grad should be 1"
    assert close(a.grad, -3.0), f"dd/da should be -3, got {a.grad}"
    assert close(b.grad, 2.0), f"dd/db should be 2, got {b.grad}"
    assert close(c.grad, 1.0), f"dd/dc should be 1, got {c.grad}"


def t_reuse_accumulates():
    from engine import Value
    a = Value(3.0)
    (a + a).backward()
    assert close(a.grad, 2.0), f"a + a: grad should be 2, got {a.grad}"
    b = Value(3.0)
    (b * b).backward()
    assert close(b.grad, 6.0), f"b * b: grad should be 6, got {b.grad}"


def t_constants_both_sides():
    grad_check(lambda v: 2 * v[0] + v[0] * 3 + 1 - v[0] + (v[0] - 4), [1.5])
    grad_check(lambda v: 1 - v[0], [0.7])
    grad_check(lambda v: v[0] / 2 + 2 / v[0], [1.3])
    grad_check(lambda v: -v[0], [2.0])


def t_pow():
    grad_check(lambda v: v[0] ** 3, [1.7])
    grad_check(lambda v: v[0] ** -1, [0.8])
    grad_check(lambda v: v[0] ** 0.5, [2.5])


def t_division_between_values():
    grad_check(lambda v: v[0] / v[1], [3.0, -1.5])


def t_activations():
    grad_check(lambda v: v[0].tanh(), [0.4])
    grad_check(lambda v: v[0].exp(), [-0.6])
    grad_check(lambda v: v[0].relu(), [1.2])
    grad_check(lambda v: v[0].relu(), [-1.2])
    from engine import Value
    assert Value(-2.0).relu().data == 0.0, "relu(-2) should be 0"


def t_big_expression():
    def f(v):
        a, b = v
        c = a + b
        d = a * b + b ** 3
        c = c + c + 1
        c = c + 1 + c + (-a)
        d = d + d * 2 + (b + a).relu()
        d = d + 3 * d + (b - a).relu()
        e = c - d
        f_ = e ** 2
        g = f_ / 2.0
        g = g + 10.0 / f_
        return g.tanh() + (a * 0.1).exp() * g * 0.001
    grad_check(f, [-4.0, 2.0])


def t_shared_middle_node():
    # e is used by two later nodes; order of backward matters here.
    def f(v):
        a, b = v
        e = a * b
        return (e + a) * (e.tanh() - b)
    grad_check(f, [0.9, -0.4])


def t_long_chain():
    from engine import Value
    a = Value(0.5)
    x = a
    for _ in range(500):
        x = x + a * 0.001
    x.backward()
    assert close(a.grad, 1.5), f"grad after 500-step chain should be 1.5, got {a.grad}"


# ---------------- stage 2: nn ----------------

def t_param_count():
    import nn
    random.seed(0)
    m = nn.MLP(3, [4, 4, 1])
    n = len(m.parameters())
    assert n == 41, f"MLP(3, [4, 4, 1]) should have 41 parameters, got {n}"
    n2 = len(nn.Layer(2, 5).parameters())
    assert n2 == 15, f"Layer(2, 5) should have 15 parameters, got {n2}"


def t_output_shapes():
    import nn
    from engine import Value
    random.seed(1)
    out = nn.MLP(3, [4, 1])([1.0, -2.0, 0.5])
    assert isinstance(out, Value), "an MLP ending in 1 neuron should return one Value"
    outs = nn.Layer(3, 2)([1.0, -2.0, 0.5])
    assert isinstance(outs, list) and len(outs) == 2, "Layer(3, 2) should return a list of 2 Values"


def t_init_range():
    import nn
    random.seed(2)
    ps = nn.MLP(4, [8, 8, 1]).parameters()
    assert all(-1.0 <= p.data <= 1.0 for p in ps), "initial weights and biases should be in [-1, 1]"
    assert len({round(p.data, 9) for p in ps}) > len(ps) // 2, "weights should be random, not all equal"


def t_last_layer_linear():
    import nn
    random.seed(3)
    m = nn.MLP(2, [3, 1])
    for p in m.parameters():
        p.data = 2.0
    out = m([1.0, 1.0]).data
    assert out > 1.0, "the last layer should be linear (no tanh), so its output can go past 1"


def t_zero_grad():
    import nn
    random.seed(4)
    m = nn.MLP(2, [3, 1])
    m([0.5, -0.5]).backward()
    assert any(p.grad != 0.0 for p in m.parameters()), "backward through the MLP should set some grads"
    m.zero_grad()
    assert all(p.grad == 0.0 for p in m.parameters()), "zero_grad should set every grad to 0"


def t_grads_match_finite_diff():
    import nn
    random.seed(5)
    m = nn.MLP(2, [3, 1])
    x = [0.3, -0.8]
    ps = m.parameters()
    m.zero_grad()
    m(x).backward()
    auto = [p.grad for p in ps]
    for i, p in enumerate(ps):
        orig = p.data
        p.data = orig + H; up = m(x).data
        p.data = orig - H; dn = m(x).data
        p.data = orig
        num = (up - dn) / (2 * H)
        assert close(auto[i], num), f"parameter {i}: autograd {auto[i]:.6f}, expected {num:.6f}"


def t_sgd_step_lowers_loss():
    import nn
    random.seed(6)
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]
    m = nn.MLP(3, [4, 4, 1])

    def loss():
        total = None
        for x, y in zip(xs, ys):
            term = (m(x) - y) ** 2
            total = term if total is None else total + term
        return total

    l0 = loss()
    m.zero_grad()
    l0.backward()
    for p in m.parameters():
        p.data -= 0.01 * p.grad
    l1 = loss().data
    assert l1 < l0.data, f"one SGD step should lower the loss ({l0.data:.4f} -> {l1:.4f})"


STAGES = {
    "engine": [t_value_basics, t_forward, t_simple_grads, t_reuse_accumulates, t_constants_both_sides,
               t_pow, t_division_between_values, t_activations, t_big_expression, t_shared_middle_node,
               t_long_chain],
    "nn": [t_param_count, t_output_shapes, t_init_range, t_last_layer_linear, t_zero_grad,
           t_grads_match_finite_diff, t_sgd_step_lowers_loss],
}


def main():
    picked = sys.argv[1:] or list(STAGES)
    passed = total = 0
    for stage in picked:
        print(f"\n== {stage} ==")
        for t in STAGES[stage]:
            total += 1
            name = t.__name__[2:]
            try:
                for mod in ("nn", "engine"):
                    if mod in sys.modules:
                        importlib.reload(sys.modules[mod])
                t()
                passed += 1
                print(f"  PASS  {name}")
            except AssertionError as e:
                print(f"  FAIL  {name}: {e}")
            except Exception as e:
                last = traceback.extract_tb(e.__traceback__)[-1]
                print(f"  ERROR {name}: {type(e).__name__}: {e}  ({os.path.basename(last.filename)}:{last.lineno})")
    print(f"\n{passed}/{total} passed")


if __name__ == "__main__":
    main()
