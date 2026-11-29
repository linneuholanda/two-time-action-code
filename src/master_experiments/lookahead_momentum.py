"""Look-ahead with momentum (heavy ball) in pipelined training of deep networks: stability near a minimum.

Pipelined heavy ball with the passes at predicted parameters Y_k = W_k + e_k (W_k - W_k^old):
    W_k <- W_k + beta (W_k - W_k^old) - ht grad_k(Y),
with W - W_old the last update (for the heavy ball, the momentum). Reduced characteristic equation
(Lam = e^{s ht}, alpha = ht/dtau = 1/c, A_k = J_k J_k^T H), the GD equation of lookahead.py with
(Lam - 1) replaced by (Lam - 1)(Lam - beta)/Lam:
    det[(Lam - 1)(Lam - beta)/Lam + alpha sum_k (1 + e_k (1 - 1/Lam)) Lam^{-2(N-k+1)} A_k] = 0.
Exact factorization: for e_k = beta/(1 - beta) at every layer, 1 + e (1 - 1/Lam) = (Lam - beta)/((1 - beta) Lam), so
    (Lam - beta)/Lam x det[(Lam - 1) + alpha/(1 - beta) sum_k Lam^{-2(N-k+1)} A_k] = 0:
a look-ahead over the momentum time 1/(1 - beta) turns the pipelined heavy ball into pipelined gradient descent
with the effective rate alpha/(1 - beta), for any network (continuum: eps = mu/gamma, (1 + eps s)[gamma s + M H]).
Thresholds are given in the effective G = 2 D kappa_max (1 - beta)^{-1}/c; the momentum enters through
m = mu/(gamma T) = 1/((1 - beta) 2N), the momentum time in units of the round trip.
Checked here:
  (a) the reduced equation against the eigenvalues of the Jacobian of the full tick map (N = 8); the neutral
      modes, which do not move the output, have Lam = 1 and Lam = beta;
  (b) the factorization on the N = 64 network: roots = {beta} and the GD pipeline roots at c (1 - beta);
  (c) thresholds of the N = 64 network for the proportional family (a = 1: linear weight prediction over each
      layer's delay) at m = 0, 0.5, 1, 2;
  (d) the single-delay setting of Kosson et al. (delay 5, momentum 0.9): thresholds vs horizon T, and the
      convergence time on a quadratic with condition number 1e3 when the step and the momentum are tuned.
Writes figures/master_lookahead_momentum.pdf and results/master_lookahead_momentum.json.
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

from .deepnet import D, pipeline_init  # noqa: E402
from .delay import S, kernels, minimum  # noqa: E402
from .delay import discrete_roots as gd_roots  # noqa: E402
from .lookahead import e_ticks, first_crossing, tick_la  # noqa: E402
from .common import ROOT  # noqa: E402

FIG = ROOT / "figures" / "master_lookahead_momentum.pdf"
RES = ROOT / "results" / "master_lookahead_momentum.json"


def tick_hb(params, p_old, hs, ds, X, Y, dt, ht, e, beta):
    """One tick of the pipelined heavy ball with prediction: the GD tick of lookahead.py plus beta (W - W_old)."""
    new, _, h_new, d_new = tick_la(params, p_old, hs, ds, X, Y, dt, ht, e)
    new = jax.tree_util.tree_map(lambda n, a, b: n + beta * (a - b), new, params, p_old)
    return new, params, h_new, d_new


def hb_roots(mn, c, e, beta):
    """Roots of Lam^{2N+1}(Lam - 1)(Lam - beta) + alpha sum_k [(1 + e_k) Lam^{2k} - e_k Lam^{2k-1}] A_k."""
    Th, K, H, _ = kernels(mn)
    N, dt = len(Th), mn["dt"]
    alpha = 1.0 / c
    A = [dt**2 * Th[k] @ H for k in range(N)]
    deg = 2 * N + 3
    C = [np.zeros((S, S)) for _ in range(deg + 1)]
    C[deg] += np.eye(S); C[deg - 1] -= (1 + beta) * np.eye(S); C[deg - 2] += beta * np.eye(S)
    for k in range(1, N + 1):
        C[2 * k] += alpha * (1 + e[k - 1]) * A[k - 1]
        C[2 * k - 1] -= alpha * e[k - 1] * A[k - 1]
    comp = np.zeros((S * deg, S * deg))
    comp[:-S, S:] = np.eye(S * (deg - 1))
    for j in range(deg):
        comp[-S:, j * S:(j + 1) * S] = -C[j]
    lam = np.linalg.eigvals(comp)
    return lam[np.abs(lam) > 1e-12]


def tick_map_check(N=8, c=1.3, beta=0.6, e_const=0.7):
    mn = minimum(N)
    X, Y, dt, unflat = mn["X"], mn["Y"], mn["dt"], mn["unflat"]
    params = unflat(mn["flat"])
    hs, ds = pipeline_init(params, X, Y, dt)
    z0, unz = ravel_pytree((params, params, hs, ds))
    ht = dt / c
    out = []
    for e in (e_const * np.ones(N), beta / (1 - beta) * np.ones(N)):
        Fz = lambda z: ravel_pytree(tick_hb(*unz(z), X, Y, dt, ht, e, beta))[0]
        ev = np.linalg.eigvals(np.asarray(jax.jacfwd(Fz)(z0)))
        lam = hb_roots(mn, c, e, beta)
        lam = lam[np.abs(lam - 1) > 1e-9]
        d1 = max(np.min(np.abs(ev - l)) for l in lam)
        neutral = np.abs(ev - beta) < 1e-6                 # neutral modes (int J u = 0): Lam = beta, and Lam = 1, 0
        big = ev[(np.abs(ev) > 0.3) & (np.abs(ev - 1) > 1e-6) & ~neutral]
        d2 = max(np.min(np.abs(lam - x)) for x in big)
        out.append(dict(N=N, c=c, beta=beta, e=float(e[0]), dim=int(ev.size), n_reduced=int(lam.size),
                        n_neutral_beta=int(neutral.sum()),
                        max_dist_reduced_to_tick=float(d1), n_tick_large=int(big.size),
                        max_dist_large_tick_to_reduced=float(d2)))
    return out


def factorization_check(mn, beta=0.95, G=2.0):
    """Roots of the heavy ball with e = beta/(1 - beta) vs {beta} and the GD pipeline at c (1 - beta)."""
    *_, kap = kernels(mn)
    N = len(mn["Jk"])
    c_eff = 2 * D * kap[-1] / G                      # GD pipeline at the effective rate
    c = c_eff / (1 - beta)
    lam_hb = hb_roots(mn, c, beta / (1 - beta) * np.ones(N), beta)
    lam_gd, _ = gd_roots(mn, c_eff)
    ref = np.concatenate([lam_gd, beta * np.ones(S)])
    d1 = max(np.min(np.abs(ref - l)) for l in lam_hb)
    d2 = max(np.min(np.abs(lam_hb - l)) for l in ref)
    return dict(N=N, beta=beta, G=G, n_hb=int(lam_hb.size), n_ref=int(ref.size), max_dist=float(max(d1, d2)))


def spectral_radius(mn, c, e, beta):
    lam = hb_roots(mn, c, e, beta)
    lam = lam[np.abs(lam - 1) > 1e-9]
    return float(np.max(np.abs(lam)))


def network_threshold(mn, a, m, Gs, family="proportional"):
    """Threshold in the effective G = 2 D kappa_max/(c (1 - beta)), with beta = 1 - 1/(2 N m) (beta = 0 at m = 0)."""
    *_, kap = kernels(mn)
    N = len(mn["Jk"])
    beta = 0.0 if m == 0 else 1 - 1 / (2 * N * m)
    e = e_ticks(N, a, family)
    cof = lambda G: 2 * D * kap[-1] / (G * (1 - beta))
    return first_crossing(lambda G: np.log(spectral_radius(mn, cof(G), e, beta)), Gs), beta


# ---------------------------------------------------------------- continuum, kernel at a single delay
def single_delay_threshold(m, b):
    """First crossing of m z^2 + z + G (1 + b z) e^{-z} = 0 on z = i y."""
    F = lambda y: -m * y * (np.sin(y) - b * y * np.cos(y)) + (np.cos(y) + b * y * np.sin(y))
    ys = np.linspace(1e-6, 3 * np.pi, 30000)
    v = F(ys)
    best = np.inf
    for i in np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]:
        y = brentq(F, ys[i], ys[i + 1])
        G = y / (np.sin(y) - b * y * np.cos(y))
        if G > 0:
            best = min(best, G)
    return float(best)


# ---------------------------------------------------------------- Kosson et al.: one delay, momentum
def kosson_poly(Dk, beta, T, g):
    """z^{D+2} - (1 + beta) z^{D+1} + beta z^D + g (1 + T) z - g T (Kosson et al., Eq. 22)."""
    c = np.zeros(Dk + 3)
    c[0], c[1], c[2] = 1, -(1 + beta), beta
    c[-2] += g * (1 + T); c[-1] -= g * T
    return c


def kosson_rmax(Dk, beta, T, g):
    return float(np.max(np.abs(np.roots(kosson_poly(Dk, beta, T, g)))))


def kosson_threshold(Dk, beta, T):
    gs = np.geomspace(1e-6, 50, 2000)
    prev = gs[0]
    for gg in gs:
        if kosson_rmax(Dk, beta, T, gg) >= 1:
            a, b = prev, gg
            for _ in range(50):
                c = (a + b) / 2
                a, b = (c, b) if kosson_rmax(Dk, beta, T, c) < 1 else (a, c)
            return b
        prev = gg
    return None


def kosson_convergence(Dk, T, betas, kappa=1e3, n_lam=40, n_eta=30):
    """Best convergence time (steps) over the step and the momentum, for eigenvalues in [1/kappa, 1]."""
    lams = np.geomspace(1 / kappa, 1, n_lam)
    best = (np.inf, None)
    for beta in betas:
        gc = kosson_threshold(Dk, beta, T)
        for eta in np.linspace(0.05, 1, n_eta) * gc:
            r = max(kosson_rmax(Dk, beta, T, eta * lam) for lam in lams)
            if r < best[0]:
                best = (r, beta)
    return float(-1 / np.log(best[0])), best[1]


def main() -> None:
    print("Look-ahead with momentum (heavy ball) in pipelined training: stability near a minimum")
    out = {"tick_map": tick_map_check()}
    for tm in out["tick_map"]:
        print(f"  reduction vs tick map (beta = {tm['beta']}, e = {tm['e']:.3f}, N = {tm['N']}, dim {tm['dim']}): "
              f"{tm['n_reduced']} reduced roots are tick eigenvalues to {tm['max_dist_reduced_to_tick']:.1e}; "
              f"{tm['n_tick_large']} tick eigenvalues with |Lam| > 0.3 are reduced roots to "
              f"{tm['max_dist_large_tick_to_reduced']:.1e} (besides {tm['n_neutral_beta']} neutral modes at Lam = beta)")
    N = 64
    mn = minimum(N)
    fc = factorization_check(mn)
    out["factorization"] = fc
    print(f"  factorization, N = {N}, beta = {fc['beta']}, e = beta/(1 - beta): {fc['n_hb']} roots = beta and the GD "
          f"pipeline roots at c (1 - beta) to {fc['max_dist']:.1e}")
    # deep network thresholds
    ms = [0.0, 0.5, 1.0, 2.0]
    As = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5]
    Gs = np.linspace(0.3, 12.0, 80)
    net = {}
    for m in ms:
        rows = []
        for a in As:
            G, beta = network_threshold(mn, a, m, Gs)
            rows.append(G)
        net[str(m)] = dict(beta=beta, G=rows)
        print(f"  network N = {N}, m = {m} (beta = {beta:.5f}), proportional: G_c = "
              f"{[None if g is None else round(g, 4) for g in rows]}")
    G_cancel = {}
    for m in ms[1:]:
        beta = 1 - 1 / (2 * N * m)
        *_, kap = kernels(mn)
        cof = lambda G: 2 * D * kap[-1] / (G * (1 - beta))
        G_cancel[str(m)] = first_crossing(
            lambda G: np.log(spectral_radius(mn, cof(G), beta / (1 - beta) * np.ones(N), beta)), Gs)
    print(f"  network N = {N}, constant e = beta/(1 - beta): G_c = {G_cancel} (gradient descent: 2.7063)")
    out["network"] = dict(N=N, a=As, m=ms, Gmax=float(Gs[-1]), proportional=net, cancel=G_cancel)
    # continuum, single delay
    bs = np.linspace(0, 2, 81)
    sd = {str(m): [single_delay_threshold(m, b) for b in bs] for m in ms}
    best_b = {m: float(bs[int(np.argmax(v))]) for m, v in sd.items()}
    print(f"  single delay, continuum: best b = {best_b}; G_c(b = 1) = "
          f"{ {m: round(single_delay_threshold(float(m), 1.0), 4) for m in sd} }")
    out["single_delay"] = dict(b=bs.tolist(), G=sd, best_b=best_b)
    # Kosson et al. setting
    Ts = list(range(0, 16))
    kth = [kosson_threshold(5, 0.9, T) for T in Ts]
    print(f"  Kosson setting, delay 5, momentum 0.9: thresholds eta*lam = {[round(g, 5) for g in kth]} for T = 0..15")
    conv = {}
    for Dk, betas in ((5, [0.95, 0.97, 0.98, 0.985, 0.99, 0.993, 0.995, 0.997]),
                      (10, [0.98, 0.99, 0.993, 0.995, 0.997, 0.998])):
        rows = []
        for f in (0.5, 1.0, 1.25, 1.5, 2.0, 2.5):
            tconv, beta = kosson_convergence(Dk, f * Dk, betas)
            rows.append(dict(T_over_D=f, steps=tconv, beta=beta))
        conv[str(Dk)] = rows
        print(f"  Kosson setting, delay {Dk}, kappa = 1e3, tuned step and momentum: convergence time "
              f"{[(r['T_over_D'], round(r['steps']), r['beta']) for r in rows]}")
    out["kosson"] = dict(T=Ts, threshold_D5_beta09=kth, convergence=conv)

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5})
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.9))
    for i, m in enumerate(ms):
        ax[0].plot(bs, sd[str(m)], "-", color=f"C{i}", lw=0.9, label=f"$m = {m:g}$")
        if m > 0:
            ax[0].plot([m], [np.pi / 2], "o", color=f"C{i}", ms=3)
        ax[1].plot(As, [np.nan if g is None else g for g in net[str(m)]["G"]], "o-", color=f"C{i}", ms=2.5, lw=0.8)
    ax[0].set_xlabel("look-ahead $b = \\varepsilon/T$"); ax[0].set_title("(a) single delay")
    ax[0].set_ylim(0, 3.5); ax[0].legend(frameon=False, fontsize=5.5, loc="upper right")
    ax[1].set_xlabel("look-ahead $a$"); ax[1].set_title(f"(b) deep network $N = {N}$")
    ax[0].set_ylabel("$G_c$")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG)
    RES.write_text(json.dumps(out, indent=2, default=lambda x: None if x is None else float(x)) + "\n")
    print(f"  wrote {FIG.relative_to(ROOT)} and {RES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
