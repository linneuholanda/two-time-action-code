"""Look-ahead (weight prediction) in pipelined training of deep networks: stability near a minimum.

Each layer evaluates the forward (and backward) pass at predicted parameters
    Y_k = W_k + e_k (W_k - W_k^old),   e_k = eps_k / ht,
an estimate of W_k(t + eps_k) from the last update (gradient descent, gamma = 1). In the continuum,
Y = W + eps(sigma) W_t, and the delayed neural tangent kernel of delay.py becomes
    det[gamma s + M_eps(s) H] = 0,   M_eps(s) = int Theta(sigma) (1 + eps(sigma) s) e^{-2 s (D - sigma)/c} dsigma.
Two families of look-ahead, with the round trip T = 2D/c:
    constant:      eps = a T                      (e_k = 2 a N)
    proportional:  eps(sigma) = a 2(D - sigma)/c  (each layer predicts a fraction a of its own round trip;
                                                   e_k = 2 a (N - k + 1); a = 1 is linear weight prediction)
Discrete pipeline, exact reduced characteristic equation (Lam = e^{s ht}, alpha = ht/dtau):
    det[(Lam - 1) I + alpha sum_k (1 + e_k (1 - 1/Lam)) Lam^{-2(N-k+1)} J_k J_k^T H] = 0.
Checked here:
  (a) its roots against the eigenvalues of the Jacobian of the full tick map with prediction (N = 8);
  (b) thresholds G_c(a) of the discrete pipeline and of the continuum, N = 64, both families;
  (c) scalar profiles (input-concentrated, uniform): G_c(a) of the continuum;
  (d) nonlinear pipeline with prediction started near the minimum: growth rates of the velocity estimate
      |W - W_old| vs the rightmost discrete root.
The pipeline has, besides the continuum branch, the alternating mode Lam = -1 of the velocity estimate
W - W_old, which loses stability when alpha sum_k (1 + 2 e_k) J_k J_k^T H has the eigenvalue 2: for the constant
family G_N = 1/(a (1 + 1/(4 a N))), independent of the kernel; it limits large look-aheads.

Writes figures/master_lookahead.pdf and results/master_lookahead.json.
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

from .deepnet import D, block, ell, forward_all, pipeline_init  # noqa: E402
from .delay import S, kernels, minimum  # noqa: E402
from .common import ROOT  # noqa: E402

FIG = ROOT / "figures" / "master_lookahead.pdf"
RES = ROOT / "results" / "master_lookahead.json"


def e_ticks(N, a, family):
    k = np.arange(1, N + 1)
    return 2 * a * N * np.ones(N) if family == "constant" else 2 * a * (N - k + 1.0)


# ---------------------------------------------------------------- pipeline with prediction
def tick_la(params, p_old, hs, ds, X, Y, dt, ht, e):
    """One tick of the pipeline of deepnet.py, with the passes evaluated at Y = W + e (W - W_old)."""
    ee = jnp.asarray(e)
    pred = jax.tree_util.tree_map(lambda a, b: a + ee.reshape((-1,) + (1,) * (a.ndim - 1)) * (a - b), params, p_old)
    hin = jnp.concatenate([X[None], hs[:-1]])
    h_new = hin + dt * jax.vmap(block)(pred, hin)
    gl = jax.grad(ell)(hs[-1], Y)
    p_next = jax.tree_util.tree_map(lambda a: a[1:], pred)

    def vjp_h(th, hh, dd):
        return jax.vjp(lambda x_: block(th, x_), hh)[1](dd)[0]
    d_new = jnp.concatenate([ds[1:] + dt * jax.vmap(vjp_h)(p_next, hs[:-1], ds[1:]), gl[None]])

    def vjp_th(th, hh, dd):
        return jax.vjp(lambda t_: block(t_, hh), th)[1](dd)[0]
    gr = jax.vmap(vjp_th)(pred, hin, ds)
    new = jax.tree_util.tree_map(lambda a, b: a - ht * b, params, gr)
    return new, params, h_new, d_new


# ---------------------------------------------------------------- characteristic equations
def discrete_roots(mn, c, e):
    """Roots of Lam^{2N+2} - Lam^{2N+1} + alpha sum_k [(1 + e_k) Lam^{2k-1} - e_k Lam^{2k-2}] A_k."""
    Th, K, H, _ = kernels(mn)
    N, dt = len(Th), mn["dt"]
    ht = dt / c
    alpha = ht / dt
    A = [dt**2 * Th[k] @ H for k in range(N)]
    deg = 2 * N + 2
    C = [np.zeros((S, S)) for _ in range(deg + 1)]
    C[deg] += np.eye(S); C[deg - 1] -= np.eye(S)
    for k in range(1, N + 1):
        C[2 * k - 1] += alpha * (1 + e[k - 1]) * A[k - 1]
        C[2 * k - 2] -= alpha * e[k - 1] * A[k - 1]
    comp = np.zeros((S * deg, S * deg))
    comp[:-S, S:] = np.eye(S * (deg - 1))
    for j in range(deg):
        comp[-S:, j * S:(j + 1) * S] = -C[j]
    lam = np.linalg.eigvals(comp)
    return lam[np.abs(lam) > 1e-12], ht


def rightmost_discrete(mn, c, e, branch="all"):
    """Rightmost root s = log(Lam)/ht. branch = "low": only |Im s| ht < pi/2 (the continuum branch);
    "nyquist": only roots near the alternating mode Lam = -1 (|Im s| ht > pi/2)."""
    lam, ht = discrete_roots(mn, c, e)
    s = np.log(lam.astype(complex)) / ht
    s = s[np.abs(s) > 1e-9]                                     # drop the root Lam = 1 of the prediction (s = 0)
    if branch == "low":
        s = s[np.abs(s.imag) * ht < np.pi / 2]
    elif branch == "nyquist":
        s = s[np.abs(s.imag) * ht >= np.pi / 2]
    return s[np.argmax(s.real)]


def nyquist_threshold(mn, a, family):
    """Alternating mode Lam = -1: det[-2 + alpha sum_k (1 + 2 e_k) A_k] = 0, A_k = dtau^2 Theta_k H, alpha = 1/c.
    alpha sum_k (1 + 2 e_k) A_k = (dtau/c) Q with Q = dtau sum_k (1 + 2 e_k) Theta_k H, so c = dtau lam_max(Q)/2 and
    G_N = 2 D kappa_max/c = 4 D kappa_max/(dtau lam_max(Q))."""
    Th, K, H, kap = kernels(mn)
    N, dt = len(Th), mn["dt"]
    e = e_ticks(N, a, family)
    Q = dt * np.einsum("k,kab->ab", 1 + 2 * e, Th) @ H
    lq = np.max(np.linalg.eigvals(Q).real)
    return float(4 * D * kap[-1] / (dt * lq))


def continuum_det(s, Th, H, dt, c, a, family):
    N = len(Th)
    sig = dt * np.arange(1, N + 1)
    eps = a * 2 * D / c * np.ones(N) if family == "constant" else a * 2 * (D - sig) / c
    M = dt * np.einsum("k,kab->ab", (1 + eps * s) * np.exp(-2 * s * (D - sig) / c), Th)
    return np.linalg.det(s * np.eye(S) + M @ H)


def newton_root(s0, f, tol=1e-13):
    s = complex(s0)
    for _ in range(100):
        e = 1e-7 * max(1.0, abs(s))
        ds = f(s) / ((f(s + e) - f(s - e)) / (2 * e))
        s -= ds
        if abs(ds) < tol * max(1.0, abs(s)):
            break
    return s


def first_crossing(g, Gs):
    vals = [g(G) for G in Gs]
    for i in range(1, len(Gs)):
        if vals[i - 1] < 0 <= vals[i]:
            return brentq(g, Gs[i - 1], Gs[i], xtol=1e-9)
    return None


def thresholds(mn, a, family, Gs):
    """Thresholds in G of the discrete pipeline (all roots), of its low-frequency branch, of the continuum
    (seeded by the low-frequency discrete roots), and the alternating-mode formula."""
    Th, K, H, kap = kernels(mn)
    N, dt = len(Th), mn["dt"]
    cof = lambda G: 2 * D * kap[-1] / G
    e = e_ticks(N, a, family)
    G_all = first_crossing(lambda G: rightmost_discrete(mn, cof(G), e).real, Gs)
    G_low = first_crossing(lambda G: rightmost_discrete(mn, cof(G), e, "low").real, Gs)

    def gc(G):
        sd = rightmost_discrete(mn, cof(G), e, "low")
        return newton_root(sd, lambda s: continuum_det(s, Th, H, dt, cof(G), a, family)).real
    G_cont = first_crossing(gc, Gs)
    return dict(a=a, G_pipeline=G_all, G_pipeline_low=G_low, G_continuum=G_cont, G_nyquist=nyquist_threshold(mn, a, family))


# ---------------------------------------------------------------- scalar profiles (continuum)
def scalar_char(z, G, a, family, profile, q=400):
    """z + G int rho(u) (1 + eps s) e^{-z u} du with z = sT; eps s = a z (constant) or a z u (proportional)."""
    if profile == "input":
        return z + G * (1 + a * z) * np.exp(-z)                 # both families coincide
    u = (np.arange(q) + 0.5) / q                                 # uniform rho = 1 on [0, 1] (midpoint rule)
    fac = (1 + a * z) if family == "constant" else (1 + a * z * u)
    return z + G * np.mean(fac * np.exp(-z * u))


def scalar_threshold(a, family, profile, Gmax=30.0):
    def rightmost(G):
        best = -np.inf
        for y0 in np.linspace(0.3, 14, 30):
            z = complex(0.0, y0)
            for _ in range(80):
                f = scalar_char(z, G, a, family, profile)
                h = 1e-7
                z = z - f / ((scalar_char(z + h, G, a, family, profile) - f) / h)
                if abs(z) > 60:
                    break
            if abs(scalar_char(z, G, a, family, profile)) < 1e-10 and abs(z.imag) > 1e-6 and abs(z) < 60:
                best = max(best, z.real)
        return best
    return first_crossing(rightmost, np.linspace(0.3, Gmax, 120))


# ---------------------------------------------------------------- full tick map (check of the reduction)
def tick_map_check(N=8, c=1.3, a=0.5, family="proportional"):
    mn = minimum(N)
    X, Y, dt, unflat = mn["X"], mn["Y"], mn["dt"], mn["unflat"]
    params = unflat(mn["flat"])
    hs, ds = pipeline_init(params, X, Y, dt)
    z0, unz = ravel_pytree((params, params, hs, ds))
    ht = dt / c
    e = e_ticks(N, a, family)
    Fz = lambda z: ravel_pytree(tick_la(*unz(z), X, Y, dt, ht, e))[0]
    fix = float(jnp.max(jnp.abs(Fz(z0) - z0)))
    ev = np.linalg.eigvals(np.asarray(jax.jacfwd(Fz)(z0)))
    lam, _ = discrete_roots(mn, c, e)
    lam = lam[np.abs(lam - 1) > 1e-9]
    d1 = max(np.min(np.abs(ev - l)) for l in lam)
    big = ev[(np.abs(ev) > 0.3) & (np.abs(ev - 1) > 1e-6)]
    d2 = max(np.min(np.abs(lam - x)) for x in big)
    return dict(N=N, c=c, a=a, family=family, dim=int(ev.size), fixed_point_residual=fix, n_reduced=int(lam.size),
                max_dist_reduced_to_tick=float(d1), n_tick_large=int(big.size), max_dist_large_tick_to_reduced=float(d2))


# ---------------------------------------------------------------- nonlinear pipeline with prediction
def nonlinear_rate(mn, c, a, family, T, period, eps=1e-9, seed=3):
    X, Y, dt, unflat, flat = mn["X"], mn["Y"], mn["dt"], mn["unflat"], mn["flat"]
    N = int(round(D / dt))
    rng = np.random.default_rng(seed)
    pert = jnp.array(rng.normal(size=flat.size))
    params = unflat(flat + eps * pert / jnp.linalg.norm(pert))
    pert2 = jnp.array(rng.normal(size=flat.size))                # a small initial velocity, W - W_old
    p_old = unflat(flat + eps * pert / jnp.linalg.norm(pert) - eps * pert2 / jnp.linalg.norm(pert2))
    ht = dt / c
    hs, ds = pipeline_init(params, X, Y, dt)
    e = e_ticks(N, a, family)
    n_ticks = int(round(T / ht))
    every = max(1, n_ticks // 400)

    def step(carry, _):
        return tick_la(*carry, X, Y, dt, ht, e), None

    def chunk(carry, _):
        carry, _ = jax.lax.scan(step, carry, None, length=every)
        v = ravel_pytree(carry[0])[0] - ravel_pytree(carry[1])[0]      # velocity estimate W - W_old (all modes)
        return carry, jnp.linalg.norm(v)
    _, r = jax.jit(lambda c0: jax.lax.scan(chunk, c0, None, length=n_ticks // every))((params, p_old, hs, ds))
    t = ht * every * np.arange(1, n_ticks // every + 1)
    r = np.asarray(r)
    win = max(1, int(round(period / (t[1] - t[0]))))
    env = np.array([r[i:i + win].max() for i in range(len(r) - win)])
    te = t[:len(env)]
    w = te > 0.5 * te[-1]
    return t, r, float(np.polyfit(te[w], np.log(env[w]), 1)[0])


def main() -> None:
    print("Look-ahead (weight prediction) in pipelined training: stability near a minimum")
    out = {"tick_map": [tick_map_check(a=0.5, family="proportional"), tick_map_check(a=0.3, family="constant")]}
    for tm in out["tick_map"]:
        print(f"  reduction vs tick map ({tm['family']}, a = {tm['a']}, N = {tm['N']}, dim {tm['dim']}): "
              f"{tm['n_reduced']} reduced roots are tick eigenvalues to {tm['max_dist_reduced_to_tick']:.1e}; "
              f"{tm['n_tick_large']} tick eigenvalues with |Lam| > 0.3 are reduced roots to "
              f"{tm['max_dist_large_tick_to_reduced']:.1e}; fixed point {tm['fixed_point_residual']:.1e}")
    # scalar profiles
    As = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0]
    sc = {}
    for prof, fam in (("input", "proportional"), ("uniform", "constant"), ("uniform", "proportional")):
        sc[f"{prof}/{fam}"] = [scalar_threshold(a, fam, prof) for a in As]
        print(f"  scalar {prof}, {fam}: G_c = {[None if g is None else round(g, 4) for g in sc[f'{prof}/{fam}']]}")
    out["scalar"] = dict(a=As, Gmax=30.0, **sc)
    # deep network, N = 64
    N = 64
    mn = minimum(N)
    Gs = np.linspace(0.3, 12.0, 60)
    net = {}
    for fam in ("constant", "proportional"):
        rows = []
        for a in As:
            r = thresholds(mn, a, fam, Gs)
            rows.append(r)
            f = lambda v: "none" if v is None else f"{v:.4f}"
            print(f"  network N = {N}, {fam}, a = {a}: G_c pipeline {f(r['G_pipeline'])}, low-frequency branch "
                  f"{f(r['G_pipeline_low'])}, continuum {f(r['G_continuum'])}; alternating mode {f(r['G_nyquist'])}")
        net[fam] = rows
    out["network"] = dict(N=N, Gmax=float(Gs[-1]), **net)
    # nonlinear test at G = 1.2 G_c(0): no prediction (unstable) vs the best proportional prediction
    *_, kap = kernels(mn)
    Gc0 = net["constant"][0]["G_pipeline"]
    G = 1.2 * Gc0
    cG = 2 * D * kap[-1] / G
    nl = {}
    for a in (0.0, 0.25, 0.5):
        sd = rightmost_discrete(mn, cG, e_ticks(N, a, "constant"))
        T = min(8.0 / abs(sd.real), 400.0)
        t, r, rate = nonlinear_rate(mn, cG, a, "constant", T, 2 * np.pi / abs(sd.imag) if abs(sd.imag) > 1e-9 else T / 50,
                                    eps=1e-6 if sd.real < 0 else 1e-10)
        nl[a] = dict(G=float(G), rate_nonlinear=rate, rate_predicted=float(sd.real), omega=float(sd.imag),
                     omega_ht_over_pi=float(abs(sd.imag) * mn["dt"] / cG / np.pi), t=t[::4].tolist(), r=r[::4].tolist())
        print(f"  nonlinear pipeline, G = 1.2 G_c(0) = {G:.3f}, constant a = {a}: rate {rate:.4f}, "
              f"predicted {sd.real:.4f} + {abs(sd.imag):.4f}i (Im s ht/pi = {nl[a]['omega_ht_over_pi']:.3f})")
    out["nonlinear"] = nl

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5})
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3))
    A_ = np.array(As)
    for key, st, lab in (("input/proportional", "o-", "input"), ("uniform/constant", "s--", "uniform, constant"),
                         ("uniform/proportional", "^:", "uniform, proportional")):
        v = np.array([np.nan if g is None else g for g in sc[key]])
        ax[0].plot(A_, v, st, ms=3, lw=0.9, label=lab)
    ax[0].axhline(np.pi / 2, color="C3", ls="--", lw=0.6)
    ax[0].set_yscale("log"); ax[0].set_xlabel("look-ahead $a$"); ax[0].set_title(r"(a) $G_c$, scalar profiles")
    ax[0].legend(frameon=False, fontsize=6)
    nan = lambda v: np.nan if v is None else v
    for fam, col in (("constant", "C0"), ("proportional", "C1")):
        rows = net[fam]
        ax[1].plot(A_, [nan(r["G_continuum"]) for r in rows], "-", color=col, lw=1.0, label=f"{fam}, continuum")
        ax[1].plot(A_, [nan(r["G_pipeline"]) for r in rows], "o", color=col, ms=3, mfc="none", label=f"{fam}, pipeline")
        ax[1].plot(A_[1:], [nan(r["G_nyquist"]) for r in rows[1:]], ":", color=col, lw=0.8, label=f"{fam}, alternating mode")
    ax[1].set_ylim(0, 7.5)
    ax[1].axhline(np.pi / 2, color="C3", ls="--", lw=0.6, label=r"$\pi/2$")
    ax[1].set_xlabel("look-ahead $a$"); ax[1].set_title(f"(b) $G_c$, deep network $N = {N}$")
    ax[1].legend(frameon=False, fontsize=4.6, ncol=2, loc="upper center", columnspacing=0.6, handlelength=1.6)
    for a, ls in ((0.0, "-"), (0.25, "--"), (0.5, ":")):
        d = nl[a]
        ax[2].semilogy(np.array(d["t"]) * kap[-1], d["r"], ls, lw=0.8, label=f"$a = {a:g}$")
    ax[2].set_xlabel(r"$\kappa_{\max} t$"); ax[2].set_title(r"(c) $|W - W^{\rm old}|$, $G = 1.2\,G_c(0)$")
    ax[2].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG)
    RES.write_text(json.dumps(out, indent=2, default=lambda x: None if x is None else float(x)) + "\n")
    print(f"  wrote {FIG.relative_to(ROOT)} and {RES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
