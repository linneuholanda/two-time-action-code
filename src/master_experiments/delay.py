"""Stability of pipelined training of deep networks: delayed neural tangent kernel.

At an interpolating minimum (errors delta* = 0) the linearized pipelined gradient flow is
    gamma u_t(tau, t) = -G(tau)^T H int G(sigma) u(sigma, t - (2D - tau - sigma)/c) dsigma,
with G(sigma) = d h(D) / d W(sigma) (per unit depth) and H the Hessian of the cost at the output.
Off the neutral directions (int G u = 0) its modes u ~ e^{st} obey
    det[gamma s + M(s) H] = 0,   M(s) = int Theta(sigma) e^{-2 s (D - sigma)/c} dsigma,   Theta = G G^T,
and M(0) = K is the neural tangent kernel. Sufficient condition for stability (any network):
    2 D kappa_max / (gamma c) < pi/2,   kappa_max = largest eigenvalue of K H.

Discrete pipeline of deepnet.py (one layer per tick, tick ht = dtau/c, gamma = 1): exact reduced
characteristic equation
    det[(Lam - 1) I + (ht/dtau) sum_k Lam^{-2(N-k+1)} J_k J_k^T H] = 0,   J_k = d h_N / d theta_k,
with Lam = e^{s ht}. Checked here:
  (a) its roots = the non-neutral, nonzero eigenvalues of the Jacobian of the full tick map (N = 8);
  (b) rightmost root vs the continuum root, and the Hopf threshold, for N = 32, 64, 128;
  (c) growth rates of the nonlinear pipeline started near the minimum, below and above threshold.

Writes figures/master_delay.pdf and results/master_delay.json.
"""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.optimize import brentq

jax.config.update("jax_enable_x64", True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .deepnet import D, fields, forward_all, make_problem, pipeline_init, pipeline_tick  # noqa: E402
from .common import ROOT  # noqa: E402

FIG = ROOT / "figures" / "master_delay.pdf"
RES = ROOT / "results" / "master_delay.json"
n, m, S = 4, 8, 4


# ---------------------------------------------------------------- interpolating minimum
def minimum(N, seed=0):
    """Gauss-Newton (minimum-norm steps) from the smooth initial fields: an interpolating minimum."""
    X, Y, coeffs = make_problem(n, m, S, seed)
    dt = D / N
    flat, unflat = ravel_pytree(fields(coeffs, N))
    res = jax.jit(lambda f: forward_all(unflat(f), X, dt)[-1][:, 0] - Y)
    jac = jax.jit(jax.jacfwd(lambda f: forward_all(unflat(f), X, dt)[-1][:, 0]))
    for _ in range(40):
        r = res(flat)
        if float(jnp.max(jnp.abs(r))) < 1e-15:
            break
        J = jac(flat)
        flat = flat - J.T @ jnp.linalg.solve(J @ J.T, r)
    r = res(flat)
    J = np.asarray(jac(flat))
    sizes = np.asarray(ravel_pytree(jax.tree_util.tree_map(lambda a: a[0], unflat(flat)))[0]).size
    # per-layer output Jacobians J_k (S x p): parameters of layer k are the k-th slices of U, V, b
    idx = np.asarray(ravel_pytree(jax.tree_util.tree_map(lambda a: jnp.broadcast_to(
        jnp.arange(N).reshape((N,) + (1,) * (a.ndim - 1)), a.shape), unflat(flat)))[0]).astype(int)
    Jk = [J[:, idx == k] for k in range(N)]
    assert all(j.shape[1] == sizes for j in Jk)
    return dict(X=X, Y=Y, dt=dt, flat=flat, unflat=unflat, residual=float(jnp.max(jnp.abs(r))), Jk=Jk)


def kernels(mn):
    """Theta_k = G_k G_k^T per unit depth (G_k = J_k / dtau), K = sum dtau Theta_k, H = I/S."""
    dt = mn["dt"]
    Th = np.array([j @ j.T for j in mn["Jk"]]) / dt**2
    K = dt * Th.sum(0)
    H = np.eye(S) / S
    Hh = np.sqrt(1 / S) * np.eye(S)
    kap = np.linalg.eigvalsh(Hh @ K @ Hh)
    return Th, K, H, kap


# ---------------------------------------------------------------- characteristic equations
def discrete_roots(mn, c):
    """Roots Lam of det[Lam^{2N+1} - Lam^{2N} + alpha sum_k Lam^{2(k-1)} A_k] (k = 1..N), alpha = ht/dtau."""
    Th, K, H, _ = kernels(mn)
    N, dt = len(Th), mn["dt"]
    ht = dt / c
    alpha = ht / dt
    A = [dt**2 * Th[k] @ H for k in range(N)]                  # J_k J_k^T H
    deg = 2 * N + 1
    C = [np.zeros((S, S)) for _ in range(deg + 1)]
    C[deg] += np.eye(S); C[deg - 1] -= np.eye(S)
    for k in range(1, N + 1):
        C[2 * (k - 1)] += alpha * A[k - 1]
    # block companion of the monic matrix polynomial
    comp = np.zeros((S * deg, S * deg))
    comp[:-S, S:] = np.eye(S * (deg - 1))
    for j in range(deg):
        comp[-S:, j * S:(j + 1) * S] = -C[j]
    lam = np.linalg.eigvals(comp)
    lam = lam[np.abs(lam) > 1e-12]
    return lam, ht


def rightmost_discrete(mn, c):
    lam, ht = discrete_roots(mn, c)
    s = np.log(lam.astype(complex)) / ht
    return s[np.argmax(s.real)]


def continuum_det(s, Th, H, dt, c, gam=1.0):
    N = len(Th)
    sig = dt * np.arange(1, N + 1)
    M = dt * np.einsum("k,kab->ab", np.exp(-2 * s * (D - sig) / c), Th)
    return np.linalg.det(gam * s * np.eye(S) + M @ H)


def newton_root(s0, Th, H, dt, c, tol=1e-13):
    s = complex(s0)
    for _ in range(100):
        f = continuum_det(s, Th, H, dt, c)
        e = 1e-7 * max(1.0, abs(s))
        df = (continuum_det(s + e, Th, H, dt, c) - continuum_det(s - e, Th, H, dt, c)) / (2 * e)
        ds = f / df
        s -= ds
        if abs(ds) < tol * max(1.0, abs(s)):
            break
    return s


def G_crit(mn):
    """Hopf threshold in G_max = 2 D kappa_max / c (gamma = 1) of the discrete pipeline."""
    *_, kap = kernels(mn)
    f = lambda G: rightmost_discrete(mn, 2 * D * kap[-1] / G).real
    return brentq(f, 0.6, 6.0, xtol=1e-10)


# ---------------------------------------------------------------- full tick-map Jacobian (check of the reduction)
def tick_map_check(N=8, c=1.3):
    mn = minimum(N)
    X, Y, dt, unflat = mn["X"], mn["Y"], mn["dt"], mn["unflat"]
    params = unflat(mn["flat"])
    hs, ds = pipeline_init(params, X, Y, dt)
    z0, unz = ravel_pytree((params, hs, ds))
    ht = dt / c
    Fz = lambda z: ravel_pytree(pipeline_tick(*unz(z), X, Y, dt, ht))[0]
    fix = float(jnp.max(jnp.abs(Fz(z0) - z0)))
    Jac = np.asarray(jax.jacfwd(Fz)(z0))
    ev = np.linalg.eigvals(Jac)
    nonneutral = ev[np.abs(ev - 1) > 1e-6]
    lam, _ = discrete_roots(mn, c)
    d1 = max(np.min(np.abs(nonneutral - l)) for l in lam)
    # the remaining eigenvalues come from nilpotent Jordan blocks (pure transport along the pipeline),
    # split by round-off onto small circles; all tick eigenvalues with |Lam| > 0.3 are reduced roots
    big = nonneutral[np.abs(nonneutral) > 0.3]
    d2 = max(np.min(np.abs(lam - e)) for e in big)
    rest = np.array([e for e in nonneutral if np.min(np.abs(lam - e)) > 1e-8])
    return dict(N=N, c=c, dim=int(Jac.shape[0]), fixed_point_residual=fix, n_reduced=int(lam.size),
                n_neutral=int(np.sum(np.abs(ev - 1) <= 1e-6)), max_dist_reduced_to_tick=float(d1),
                n_tick_large=int(big.size), max_dist_large_tick_to_reduced=float(d2),
                max_modulus_unmatched=float(np.abs(rest).max()), min_modulus_reduced=float(np.abs(lam).min()))


# ---------------------------------------------------------------- nonlinear pipeline near the minimum
def nonlinear_rate(mn, c, T, period, eps=1e-6, seed=3):
    X, Y, dt, unflat, flat = mn["X"], mn["Y"], mn["dt"], mn["unflat"], mn["flat"]
    rng = np.random.default_rng(seed)
    pert = jnp.array(rng.normal(size=flat.size))
    params = unflat(flat + eps * pert / jnp.linalg.norm(pert))
    ht = dt / c
    hs, ds = pipeline_init(params, X, Y, dt)
    n_ticks = int(round(T / ht))
    every = max(1, n_ticks // 400)

    def step(carry, _):
        return pipeline_tick(*carry, X, Y, dt, ht), None

    def chunk(carry, _):
        carry, _ = jax.lax.scan(step, carry, None, length=every)
        p = carry[0]
        return carry, jnp.linalg.norm(forward_all(p, X, dt)[-1][:, 0] - Y)
    _, r = jax.jit(lambda c0: jax.lax.scan(chunk, c0, None, length=n_ticks // every))((params, hs, ds))
    t = ht * every * np.arange(1, n_ticks // every + 1)
    r = np.asarray(r)
    # envelope: maximum over one period of the rightmost mode, fitted over the second half
    win = max(1, int(round(period / (t[1] - t[0]))))
    env = np.array([r[i:i + win].max() for i in range(len(r) - win)])
    te = t[:len(env)]
    w = te > 0.5 * te[-1]
    rate = np.polyfit(te[w], np.log(env[w]), 1)[0]
    return t, r, float(rate)


def main() -> None:
    print("Pipelined training of deep networks: delayed neural tangent kernel and the stability bound")
    out = {"tick_map": tick_map_check()}
    tm = out["tick_map"]
    print(f"  reduction vs full tick map (N = {tm['N']}, dimension {tm['dim']}, {tm['n_neutral']} neutral): "
          f"{tm['n_reduced']} reduced roots are tick eigenvalues to {tm['max_dist_reduced_to_tick']:.1e}; the "
          f"{tm['n_tick_large']} tick eigenvalues with |Lam| > 0.3 are reduced roots to "
          f"{tm['max_dist_large_tick_to_reduced']:.1e}; unmatched |Lam| <= {tm['max_modulus_unmatched']:.3f} "
          f"(transport, round-off), reduced |Lam| >= {tm['min_modulus_reduced']:.3f}; "
          f"fixed point residual {tm['fixed_point_residual']:.1e}")
    out["N"] = {}
    for N in (32, 64, 128):
        mn = minimum(N)
        Th, K, H, kap = kernels(mn)
        Gc = G_crit(mn)
        cc = 2 * D * kap[-1] / Gc
        sd = rightmost_discrete(mn, cc)
        sc = newton_root(sd, Th, H, mn["dt"], cc)
        # continuum threshold: bisection on the continuum rightmost root (seeded by the discrete one)
        fcont = lambda G: newton_root(rightmost_discrete(mn, 2 * D * kap[-1] / G), Th, H, mn["dt"], 2 * D * kap[-1] / G).real
        Gc_cont = brentq(fcont, 0.8 * Gc, 1.25 * Gc, xtol=1e-10)
        prof = np.einsum("kab,ba->k", Th, H) / np.trace(K @ H)
        out["N"][N] = dict(residual=mn["residual"], kappa=kap.tolist(), G_crit=Gc, G_crit_continuum=Gc_cont,
                           omega_crit=float(sd.imag), omega_crit_T=float(sd.imag * 2 * D / cc),
                           s_continuum_at_crit=[float(sc.real), float(sc.imag)], profile=prof.tolist())
        print(f"  N = {N}: residual {mn['residual']:.1e}, kappa(KH) = {np.round(kap, 4).tolist()}, "
              f"G_crit = {Gc:.4f} (discrete pipeline), {Gc_cont:.4f} (continuum); omega T at crit = "
              f"{out['N'][N]['omega_crit_T']:.4f}; bound pi/2 = {np.pi / 2:.4f}")
    # sweep and nonlinear test at N = 64
    N = 64
    mn = minimum(N)
    Th, K, H, kap = kernels(mn)
    Gs = np.linspace(0.2, 5.4, 45)
    sweep = []                       # G, then (discrete, continuum) for the real and the oscillatory branch
    for G in Gs:
        cG = 2 * D * kap[-1] / G
        lam, ht = discrete_roots(mn, cG)
        s_all = np.log(lam.astype(complex)) / ht
        real_b = s_all[np.abs(s_all.imag) < 1e-9]
        osc_b = s_all[s_all.imag > 1e-9]
        sr, so = real_b[np.argmax(real_b.real)], osc_b[np.argmax(osc_b.real)]
        cr, co = newton_root(sr, Th, H, mn["dt"], cG), newton_root(so, Th, H, mn["dt"], cG)
        sweep.append((float(G), float(sr.real), float(cr.real), float(so.real), float(co.real), float(so.imag)))
    out["sweep"] = dict(N=N, kappa_max=float(kap[-1]), rows=sweep)
    nl = {}
    Gc = out["N"][N]["G_crit"]
    for frac in (0.8, 1.2):
        G = frac * Gc
        cG = 2 * D * kap[-1] / G
        sd = rightmost_discrete(mn, cG)
        T = 8.0 / abs(sd.real)
        t, r, rate = nonlinear_rate(mn, cG, T, 2 * np.pi / abs(sd.imag) if abs(sd.imag) > 1e-9 else T / 50)
        nl[frac] = dict(G=float(G), c=float(cG), rate_nonlinear=rate, rate_predicted=float(sd.real), omega_predicted=float(sd.imag),
                        t=t[::4].tolist(), r=r[::4].tolist())
        print(f"  nonlinear pipeline at G = {frac} G_crit: growth rate {rate:.4f}, predicted s = {sd.real:.4f} + {abs(sd.imag):.4f}i")
    out["nonlinear"] = nl

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5})
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3))
    sig = D / N * np.arange(1, N + 1)
    ax[0].plot(sig, np.array(out["N"][N]["profile"]), "-", lw=1.0)
    ax[0].axhline(1 / D, color="k", ls=":", lw=0.7)
    ax[0].set_xlabel(r"depth $\sigma$"); ax[0].set_title(r"(a) NTK profile $\mathrm{tr}\,\Theta H / \mathrm{tr}\,KH$")
    ax[0].set_ylim(bottom=0)
    rows = np.array(sweep)
    ax[1].plot(rows[:, 0], rows[:, 4] / kap[-1], "-", color="C0", lw=1.0, label="oscillatory, continuum")
    ax[1].plot(rows[:, 0], rows[:, 3] / kap[-1], "o", color="C0", ms=2.2, mfc="none", label=f"oscillatory, pipeline $N = {N}$")
    ax[1].plot(rows[:, 0], rows[:, 2] / kap[-1], "-", color="C1", lw=1.0, label="real, continuum")
    ax[1].plot(rows[:, 0], rows[:, 1] / kap[-1], "s", color="C1", ms=2.0, mfc="none", label="real, pipeline")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].axvline(np.pi / 2, color="C3", ls="--", lw=0.8, label=r"bound $\pi/2$")
    ax[1].axvline(Gc, color="0.4", ls="-.", lw=0.8, label=r"$G_c$")
    ax[1].axvline(np.pi**2 / 2, color="C2", ls=":", lw=0.8, label=r"uniform profile $\pi^2/2$")
    ax[1].set_ylim(-1.0, 0.25)
    ax[1].set_xlabel(r"$G = 2D\kappa_{\max}/(\gamma c)$"); ax[1].set_title(r"(b) rightmost roots, $\mathrm{Re}\,s/\kappa_{\max}$")
    ax[1].legend(frameon=False, fontsize=4.8, loc="lower right")
    for frac, ls in ((0.8, "-"), (1.2, "--")):
        d = nl[frac]
        ax[2].semilogy(np.array(d["t"]) * kap[-1], d["r"], ls, lw=0.8,
                       label=fr"$G = {frac}\,G_c$")
    ax[2].set_xlabel(r"$\kappa_{\max} t$"); ax[2].set_title("(c) residual, nonlinear pipeline")
    ax[2].set_ylim(1e-13, 1e-2)
    ax[2].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG)
    RES.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(f"  wrote {FIG.relative_to(ROOT)} and {RES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
