"""Continuum limit of the pipelined heavy ball at finite c.

Pipeline of deepnet.py (one layer per tick, no weight stashing, step h = dtau/c) with the heavy-ball update
    W_k <- W_k + beta (W_k - W_k^old) - (h^2/mu) (df/dW)_k^T delta_k,   beta = 1 - h gamma/mu,
the Polyak form with the depth-scaled rate alpha = h^2/(mu dtau) applied to the gradient dtau (df/dW)^T delta.
Its continuum limit at fixed c should be mu W_tt + gamma W_t = -(df/dW)^T delta with the transport equations
(d_t + c d_tau) h = c f, (d_t - c d_tau) delta = c J^T delta. Test: from rest and from the filled pipeline,
same network, data and initial fields as deepnet.py, mu = 1, gamma = 2, c = 2, up to T = 4; successive differences
of the parameter fields of N and 2N layers at common depths (L2 over depth, max over the sampled times, relative to
the field scale) for N = 16 ... 256, which should halve with N (first order in dtau).
Writes results/master_pipeline_hb.json.
"""
from __future__ import annotations

import json

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from .deepnet import D, fields, make_problem, pipeline_init, pipeline_tick  # noqa: E402
from .deeptests import ratios, rel_diffs  # noqa: E402
from .common import ROOT  # noqa: E402

RES = ROOT / "results" / "master_pipeline_hb.json"
n, m, S = 4, 8, 16
X, Y, COEFFS = make_problem(n, m, S)


def train_pipeline_hb(N, c, mu, gam, T, T_S):
    dt = D / N
    h = dt / c
    alpha, beta = h * h / mu, 1 - h * gam / mu
    p0 = fields(COEFFS, N)
    hs0, ds0 = pipeline_init(p0, X, Y, dt)

    def step(carry, _):
        p, p_old, hs, ds = carry
        p_gd, hs, ds = pipeline_tick(p, hs, ds, X, Y, dt, alpha)        # p - alpha (df/dW)^T delta
        p_new = jax.tree_util.tree_map(lambda a, b, q: a + beta * (b - q), p_gd, p, p_old)
        return (p_new, p, hs, ds), None

    every = int(round(T_S / h))

    def chunk(carry, _):
        carry, _ = jax.lax.scan(step, carry, None, length=every)
        return carry, carry[0]
    _, traj = jax.jit(lambda c0: jax.lax.scan(chunk, c0, None, length=int(round(T / T_S))))((p0, p0, hs0, ds0))
    return traj


def main() -> None:
    mu, gam, c, T, T_S = 1.0, 2.0, 2.0, 4.0, 0.25
    Ns = (16, 32, 64, 128, 256)
    trajs = {N: train_pipeline_hb(N, c, mu, gam, T, T_S) for N in Ns}
    r, rT = rel_diffs(trajs, Ns), rel_diffs(trajs, Ns, final=True)
    res = dict(mu=mu, gamma=gam, c=c, T=T, N=list(Ns[:-1]), norm="L2 over depth, relative",
               rel_diff=r, ratios=ratios(r), rel_diff_T=rT, ratios_T=ratios(rT))
    print(f"pipelined heavy ball (mu = {mu}, gamma = {gam}, c = {c}): rel. differences {['%.2e' % v for v in r]}, "
          f"ratios {[round(v, 2) for v in ratios(r)]}; at T: {['%.2e' % v for v in rT]}, "
          f"ratios {[round(v, 2) for v in ratios(rT)]}")
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(res, indent=1))
    print(f"wrote {RES}")


if __name__ == "__main__":
    main()
