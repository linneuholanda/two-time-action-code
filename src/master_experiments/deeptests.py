"""Deep residual networks: convergence tests of the continuum limit (Fig. 2 of the paper).

Same network, data and initial fields as the tracking test of deepnet.py: width n = 4, blocks
U tanh(V h + b) with hidden width m = 8, 16 samples, D = 1, smooth initial parameter fields.

(1) Heavy ball and Nesterov's method in the Coulomb limit, Polyak form with the depth-scaled rates,
        W[n+1] = W[n] + beta (W[n] - W[n-1]) - alpha grad L / dtau,  alpha = h^2/mu, beta = 1 - h gamma/mu,
    and Nesterov's method (gradient at the look-ahead point W[n] + beta (W[n] - W[n-1])),
    mu = 1, gamma = 2, h = 0.01, from rest: convergence in N (successive differences of the
    trained fields, max over t in [0, T], relative to the field scale).
(2) Pipelined gradient descent at N = 64 for c = 1/4 ... 32 against synchronous gradient flow at the
    same N (integrated accurately): deviation of the loss, max over t, ~ 1/c; oscillation at small c.
(3) Continuum limit at c = 1: the pipeline (one layer per tick) and an independent upwind
    discretization of the transport equations with Courant number nu = 1/2,
        h_k <- (1 - nu) h_k + nu (h_{k-1} + dtau f(theta_k, h_{k-1})),   likewise for the errors,
        h_t = nu dtau / c,
    both started from the filled pipeline: convergence in N, and the distance between the schemes.

Writes figures/master_deeptests.pdf and results/master_deeptests.json.
"""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.ticker
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.integrate import solve_ivp

jax.config.update("jax_enable_x64", True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .deepnet import D, block, ell, fields, loss, make_problem, pipeline_init  # noqa: E402
from .common import ROOT  # noqa: E402

FIG = ROOT / "figures" / "master_deeptests.pdf"
RES = ROOT / "results" / "master_deeptests.json"
n, m, S = 4, 8, 16
X, Y, COEFFS = make_problem(n, m, S)


def field_norm(p, N):
    """L2 norm over depth of all parameter fields at each sampled time: sqrt(dtau sum_k |theta_k|^2)."""
    return np.sqrt(sum(np.sum(np.asarray(v).reshape(v.shape[0], N, -1) ** 2, axis=(1, 2)) for v in p.values()) * D / N)


def rel_diffs(trajs, Ns, final=False):
    """Relative distance of the trained fields of N and 2N layers at common depths, in the L2 norm over
    depth, max over the sampled times (or at the final time)."""
    scale = float(np.max(field_norm(trajs[Ns[-1]], Ns[-1])))
    out = []
    for N in Ns[:-1]:
        a, b = trajs[N], trajs[2 * N]
        diff = field_norm({k: a[k] - b[k][:, 1::2] for k in a}, N) / scale
        out.append(float(diff[-1] if final else np.max(diff)))
    return out


def ratios(v):
    return [v[i] / v[i + 1] for i in range(len(v) - 1)]


# ---------------------------------------------------------------- (1) heavy ball
def train_heavy_ball(N, h, mu, gam, T, T_S, nesterov=False):
    """Polyak's heavy ball or, with nesterov=True, Nesterov's method (gradient at the look-ahead point
    p + beta (p - p_old)), both with the depth-scaled rates."""
    dt = D / N
    alpha, beta = h * h / mu, 1 - h * gam / mu
    g = jax.grad(loss)
    p0 = fields(COEFFS, N)

    def step(carry, _):
        p, p_old = carry
        if nesterov:
            y = jax.tree_util.tree_map(lambda a, b: a + beta * (a - b), p, p_old)
            gr = g(y, X, Y, dt)
            p_new = jax.tree_util.tree_map(lambda a, c: a - alpha * c / dt, y, gr)
        else:
            gr = g(p, X, Y, dt)
            p_new = jax.tree_util.tree_map(lambda a, b, c: a + beta * (a - b) - alpha * c / dt, p, p_old, gr)
        return (p_new, p), None

    every = int(round(T_S / h))

    def chunk(carry, _):
        carry, _ = jax.lax.scan(step, carry, None, length=every)
        return carry, carry[0]
    _, traj = jax.jit(lambda c0: jax.lax.scan(chunk, c0, None, length=int(round(T / T_S))))((p0, p0))
    return traj


# ---------------------------------------------------------------- (2), (3) pipeline and upwind scheme
def tick(params, hs, ds, dt, ht, nu):
    hin = jnp.concatenate([X[None], hs[:-1]])
    h_adv = hin + dt * jax.vmap(block)(params, hin)
    gl = jax.grad(ell)(hs[-1], Y)
    p_next = jax.tree_util.tree_map(lambda a: a[1:], params)

    def vjp_h(th, hh, dd):
        return jax.vjp(lambda x_: block(th, x_), hh)[1](dd)[0]
    d_adv = jnp.concatenate([ds[1:] + dt * jax.vmap(vjp_h)(p_next, hs[:-1], ds[1:]), gl[None]])

    def vjp_th(th, hh, dd):
        return jax.vjp(lambda t_: block(t_, hh), th)[1](dd)[0]
    gr = jax.vmap(vjp_th)(params, hin, ds)
    params = jax.tree_util.tree_map(lambda a, b: a - ht * b, params, gr)
    return params, (1 - nu) * hs + nu * h_adv, (1 - nu) * ds + nu * d_adv


def train_transport(N, c, T, T_S, nu=1.0):
    """nu = 1: the pipeline of deepnet.py; nu < 1: upwind scheme with Courant number nu."""
    dt = D / N
    ht = nu * dt / c
    p0 = fields(COEFFS, N)
    hs, ds = pipeline_init(p0, X, Y, dt)
    every = int(round(T_S / ht))
    assert abs(every * ht - T_S) < 1e-9 * T_S, "h_t must divide T_S"

    def step(carry, _):
        return tick(*carry, dt, ht, nu), None

    def chunk(carry, _):
        carry, _ = jax.lax.scan(step, carry, None, length=every)
        return carry, carry[0]
    _, traj = jax.jit(lambda c0: jax.lax.scan(chunk, c0, None, length=int(round(T / T_S))))((p0, hs, ds))
    return traj


def losses(traj, N):
    k0 = next(iter(traj))
    return np.array([float(loss(jax.tree_util.tree_map(lambda a: a[i], traj), X, Y, D / N))
                     for i in range(traj[k0].shape[0])])


def sync_flow_losses(N, t_eval):
    dt = D / N
    p0 = fields(COEFFS, N)
    flat0, unflat = ravel_pytree(p0)
    L = lambda f: loss(unflat(f), X, Y, dt)
    gL = jax.jit(jax.grad(L))
    sol = solve_ivp(lambda t, y: -np.asarray(gL(jnp.array(y))) / dt, [0, t_eval[-1]], np.asarray(flat0),
                    t_eval=t_eval, rtol=1e-11, atol=1e-13, method="DOP853")
    return np.array([float(L(jnp.array(sol.y[:, i]))) for i in range(len(t_eval))])


def main() -> None:
    print("Deep residual networks: heavy ball, approach to c = infinity, independent discretization")
    res: dict = {"setup": dict(n=n, m=m, S=S, D=D, block="U tanh(V h + b)")}

    # (1) heavy ball, Coulomb limit
    T, T_S, h = 4.0, 0.25, 0.01
    Ns = (16, 32, 64, 128, 256, 512)
    hb = {N: train_heavy_ball(N, h, 1.0, 2.0, T, T_S) for N in Ns}
    r = rel_diffs(hb, Ns)
    rT = rel_diffs(hb, Ns, final=True)
    L_hb = losses(hb[Ns[-1]], Ns[-1])
    nag = {N: train_heavy_ball(N, h, 1.0, 2.0, T, T_S, nesterov=True) for N in Ns}
    rn = rel_diffs(nag, Ns)
    L_nag = losses(nag[Ns[-1]], Ns[-1])
    res["nesterov"] = dict(mu=1.0, gamma=2.0, h=h, T=T, N=list(Ns[:-1]), rel_diff=rn, ratios=ratios(rn),
                           loss_T=float(L_nag[-1]))
    print(f"  Nesterov: rel. differences {['%.2e' % e for e in rn]}, ratios {[round(x, 2) for x in ratios(rn)]}; "
          f"loss at T {L_nag[-1]:.4f} (heavy ball {L_hb[-1]:.4f})")
    res["heavy_ball"] = dict(mu=1.0, gamma=2.0, h=h, T=T, N=list(Ns[:-1]), rel_diff=r, ratios=ratios(r),
                             rel_diff_T=rT, ratios_T=ratios(rT),
                             loss_T=float(L_hb[-1]), loss_0=float(loss(fields(COEFFS, Ns[-1]), X, Y, D / Ns[-1])))
    print(f"  heavy ball: rel. differences {['%.2e' % e for e in r]}, ratios {[round(x, 2) for x in ratios(r)]}; "
          f"at T: {['%.2e' % e for e in rT]}, ratios {[round(x, 2) for x in ratios(rT)]}")

    # (2) approach to c = infinity at N = 64
    N, T2, T_S2 = 64, 4.0, 0.0625
    t_eval = np.round(np.arange(0, T2 + 1e-9, T_S2), 10)
    L_sync = sync_flow_losses(N, t_eval)
    cs = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)
    Lc = {c: np.concatenate([[L_sync[0]], losses(train_transport(N, c, T2, T_S2), N)]) for c in cs}
    dev = [float(np.max(np.abs(Lc[c] - L_sync))) for c in cs]
    res["c_sweep"] = dict(N=N, T=T2, c=list(cs), max_loss_dev=dev, ratios=ratios(dev),
                          loss_T=[float(Lc[c][-1]) for c in cs], loss_T_sync=float(L_sync[-1]),
                          monotone=[bool(np.all(np.diff(Lc[c]) <= 1e-12)) for c in cs])
    print(f"  N = {N}: max_t |L_c - L_sync| = {['%.2e' % e for e in dev]}, ratios {[round(x, 2) for x in ratios(dev)]}")
    print(f"    L(T) = {['%.4f' % x for x in res['c_sweep']['loss_T']]} (sync {L_sync[-1]:.4f}); "
          f"monotone {res['c_sweep']['monotone']}")

    # (3) c = 1: pipeline and upwind scheme
    T3, T_S3 = 2.0, 0.25
    Ns3 = (32, 64, 128, 256, 512)
    runs = {nu: {N: train_transport(N, 1.0, T3, T_S3, nu) for N in Ns3} for nu in (1.0, 0.5)}
    conv = {nu: rel_diffs(runs[nu], Ns3) for nu in runs}
    convT = {nu: rel_diffs(runs[nu], Ns3, final=True) for nu in runs}
    scale = float(np.max(field_norm(runs[1.0][Ns3[-1]], Ns3[-1])))
    gap = [float(np.max(field_norm({k: runs[1.0][N][k] - runs[0.5][N][k] for k in runs[1.0][N]}, N))) / scale
           for N in Ns3]
    res["c1"] = dict(T=T3, N=list(Ns3), pipeline=dict(rel_diff=conv[1.0], ratios=ratios(conv[1.0]),
                                                           rel_diff_T=convT[1.0], ratios_T=ratios(convT[1.0])),
                     upwind_half=dict(rel_diff=conv[0.5], ratios=ratios(conv[0.5]),
                                      rel_diff_T=convT[0.5], ratios_T=ratios(convT[0.5])),
                     scheme_gap=gap, scheme_gap_ratios=ratios(gap))
    for nu, name in ((1.0, "pipeline"), (0.5, "upwind nu = 1/2")):
        print(f"  c = 1, {name}: rel. differences {['%.2e' % e for e in conv[nu]]}, "
              f"ratios {[round(x, 2) for x in ratios(conv[nu])]}; at T: {['%.2e' % e for e in convT[nu]]}, "
              f"ratios {[round(x, 2) for x in ratios(convT[nu])]}")
    print(f"  c = 1, pipeline vs upwind: {['%.2e' % g for g in gap]}, ratios {[round(x, 2) for x in ratios(gap)]}")

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5})
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3))
    Na = np.array(Ns[:-1])
    ax[0].loglog(Na, r, "o-", ms=3, label="heavy ball")
    ax[0].loglog(Na, rn, "s--", ms=3, label="Nesterov")
    ax[0].loglog(Na, r[0] * Na[0] / Na, "k:", lw=0.7, label=r"$\propto 1/N$")
    ax[0].set_xticks(list(Na)); ax[0].set_xticklabels([str(v) for v in Na])
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_xlabel("$N$"); ax[0].set_title(r"(a) Coulomb limit, $|\theta_N - \theta_{2N}|$"); ax[0].legend(frameon=False)
    cols = plt.cm.plasma(np.linspace(0, 0.8, 4))
    axin = ax[1].inset_axes([0.6, 0.5, 0.38, 0.36])
    for c, cc in zip((0.25, 0.5, 1.0, 4.0), cols):
        axin.semilogy(t_eval, Lc[c], color=cc, lw=0.7, label=f"{c:g}")
    axin.semilogy(t_eval, L_sync, "k--", lw=0.7)
    axin.tick_params(labelsize=5); axin.set_ylabel("loss", fontsize=5.5, labelpad=1)
    cs_a = np.array(cs)
    ax[1].loglog(cs_a, dev, "o-", ms=3, label=r"$\max_t|L_c - L_\infty|$")
    ax[1].loglog(cs_a, dev[-1] * cs_a[-1] / cs_a, "k:", lw=0.7, label=r"$\propto 1/c$")
    ax[1].set_xlabel("$c$"); ax[1].set_title(f"(b) pipeline, $N$ = {N}"); ax[1].legend(frameon=False, loc="lower left")
    N3 = np.array(Ns3)
    ax[2].loglog(N3[:-1], conv[1.0], "o-", ms=3, label="pipeline")
    ax[2].loglog(N3[:-1], conv[0.5], "s--", ms=3, label=r"upwind, $\nu = 1/2$")
    ax[2].loglog(N3, gap, "^:", ms=3, label="pipeline vs upwind")
    ax[2].loglog(N3[:-1], conv[1.0][0] * N3[0] / N3[:-1], "k:", lw=0.7, label=r"$\propto 1/N$")
    ax[2].set_xticks(list(N3)); ax[2].set_xticklabels([str(v) for v in N3])
    ax[2].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[2].set_xlabel("$N$"); ax[2].set_title("(c) continuum limit at $c$ = 1"); ax[2].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG)
    RES.write_text(json.dumps(res, indent=2, default=float) + "\n")
    print(f"  wrote {FIG.relative_to(ROOT)} and {RES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
