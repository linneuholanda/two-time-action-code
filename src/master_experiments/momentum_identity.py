"""Exact form of the look-ahead over the momentum time in pipelined training (Sec. IV D of the paper).

Pipelined heavy ball with both passes at the predicted parameters u = W + e (W - W_old), as in lookahead_momentum.py.
For e = beta/(1 - beta) at every layer, u follows pipelined gradient descent (e = 0) with the step ht/(1 - beta),
for the full nonlinear network, and W = (1 - beta) u + beta W_old is the exponential moving average of u.
Checked here:
  (1) the identity on the deep tanh network far from the minimum (N = 16, from the smooth initial fields):
      the predicted parameters, activations and errors of the heavy ball against pipelined gradient descent;
  (2) Nesterov's horizon e = beta as a control (it does not reduce);
  (3) thresholds of the linearized N = 64 pipeline in the effective G = 2 D kappa_max/(c (1 - beta)),
      beta = 1 - 1/(2 N m): heavy ball (e = 0), Nesterov (e = beta) and the momentum time (e = beta/(1 - beta)).
Writes results/master_momentum_identity.json.
"""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from . import delay as dl  # noqa: E402
from .deepnet import D, fields, loss, make_problem, pipeline_init  # noqa: E402
from .delay import S, minimum  # noqa: E402
from .lookahead import tick_la  # noqa: E402
from .lookahead_momentum import network_threshold, tick_hb  # noqa: E402
from .common import ROOT  # noqa: E402

RES = ROOT / "results" / "master_momentum_identity.json"
tm = jax.tree_util.tree_map


def _maxdiff(a, b):
    return float(max(jnp.max(jnp.abs(x - y)) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b))))


def _scale(a):
    return float(max(jnp.max(jnp.abs(x)) for x in jax.tree_util.tree_leaves(a)))


def identity_run(N=16, c=4.0, beta=0.9, e_val=None, n_ticks=3000):
    """Heavy ball with horizon e (default beta/(1 - beta)) against pipelined GD at ht/(1 - beta), same start."""
    X, Y, coeffs = make_problem(dl.n, dl.m, S, 0)
    dt = D / N
    p0 = fields(coeffs, N)                       # smooth initial fields, far from the minimum
    hs0, ds0 = pipeline_init(p0, X, Y, dt)
    ht = dt / c
    ee = beta / (1 - beta) if e_val is None else e_val
    e = ee * np.ones(N)
    hb = jax.jit(lambda p, po, h, d: tick_hb(p, po, h, d, X, Y, dt, ht, e, beta))
    gd = jax.jit(lambda p, po, h, d: tick_la(p, po, h, d, X, Y, dt, ht / (1 - beta), np.zeros(N)))
    W, Wo, h1, d1 = p0, p0, hs0, ds0             # zero initial velocity: u_0 = W_0
    U, Uo, h2, d2 = p0, p0, hs0, ds0
    du = dema = dh = dd = 0.0
    for _ in range(n_ticks):
        Wn, _, h1, d1 = hb(W, Wo, h1, d1)
        U, Uo, h2, d2 = gd(U, Uo, h2, d2)
        u = tm(lambda a, b: a + ee * (a - b), Wn, W)
        ema = tm(lambda a, b: (1 - beta) * a + beta * b, u, W)
        du = max(du, _maxdiff(u, U) / _scale(U))
        dema = max(dema, _maxdiff(ema, Wn) / _scale(Wn))
        dh, dd = max(dh, _maxdiff(h1, h2)), max(dd, _maxdiff(d1, d2))
        Wo, W = W, Wn
    return dict(N=N, c=c, beta=beta, e=ee, n_ticks=n_ticks,
                loss_start=float(loss(p0, X, Y, dt)), loss_end_gd=float(loss(U, X, Y, dt)),
                loss_end_hb=float(loss(W, X, Y, dt)), rel_param_change=_maxdiff(U, p0) / _scale(p0),
                max_rel_u_vs_gd=du, max_rel_ema=dema, max_abs_activations=dh, max_abs_errors=dd)


def main() -> None:
    res = {}
    res["identity"] = r1 = identity_run()
    print(f"(1) e = beta/(1 - beta): u vs GD {r1['max_rel_u_vs_gd']:.2e}, EMA {r1['max_rel_ema']:.2e}, "
          f"activations {r1['max_abs_activations']:.2e}, errors {r1['max_abs_errors']:.2e}; "
          f"loss {r1['loss_start']:.4f} -> {r1['loss_end_gd']:.2e}, parameters moved {r1['rel_param_change']:.2f}")
    res["nesterov_control"] = r2 = identity_run(e_val=0.9)
    print(f"(2) e = beta (Nesterov): u vs GD {r2['max_rel_u_vs_gd']:.2e}, EMA {r2['max_rel_ema']:.2e}, "
          f"activations {r2['max_abs_activations']:.2e}, errors {r2['max_abs_errors']:.2e}")
    mn = minimum(64)
    N = 64
    Gs = np.linspace(0.3, 4.0, 75)
    rows = []
    for m in (0.5, 1.0, 2.0):
        beta = 1 - 1 / (2 * N * m)
        g_hb, _ = network_threshold(mn, 0.0, m, Gs, family="constant")
        g_nag, _ = network_threshold(mn, beta / (2 * N), m, Gs, family="constant")            # e = 2 a N = beta
        g_mom, _ = network_threshold(mn, beta / (1 - beta) / (2 * N), m, Gs, family="constant")
        rows.append(dict(m=m, beta=beta, heavy_ball=g_hb, nesterov=g_nag, momentum_time=g_mom))
        print(f"(3) m = {m}: heavy ball {g_hb:.5f}, Nesterov {g_nag:.5f}, momentum-time look-ahead {g_mom:.5f}")
    res["thresholds_N64"] = rows
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(res, indent=1))
    print(f"wrote {RES}")


if __name__ == "__main__":
    main()
