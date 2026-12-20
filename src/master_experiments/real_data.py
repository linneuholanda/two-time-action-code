"""The stability bound of pipelined training on real data: MNIST, Fashion-MNIST and CIFAR-10.

Same residual blocks and pipeline as deepnet.py and delay.py (one layer per tick, tick ht = dtau/c,
gamma = 1), now trained on S = 120 images (12 per class) of each dataset:
  - input h(0): the first n = 16 principal components of the image (fixed, not trained), unit variance;
  - output: the first 10 coordinates of h(D), squared error to the one-hot label, so that H = I/S;
  - an interpolating minimum (all R = 10 S residuals zero) found by Gauss-Newton with minimum-norm steps.
At the minimum: the kernel K = sum_k dtau Theta_k (Theta_k = G_k G_k^T, G_k = J_k/dtau), its largest
eigenvalue kappa_max of K H, and the bound G = 2 D kappa_max / c < pi/2 (lr < pi/(4 D kappa_max)).
The threshold G_c of the pipeline is measured directly as the zero of its leading Lyapunov exponent at the
minimum (renormalized deviations of the full pipeline state, so they stay in the linear regime).
The depth profile q_k = v^T H^1/2 Theta_k H^1/2 v of the top mode v (normalized, sum dtau q_k = 1) shows
where the kernel sits: a profile at the input gives G_c = pi/2, at the output no threshold.

Data (not in the repository; see README.md): data/{mnist,fashion}/train-{images-idx3,labels-idx1}-ubyte.gz and
data/cifar10/cifar-10-batches-bin/data_batch_1.bin, from the official sources.
Writes results/real_data.json (the numbers of Sec. V D) and figures/real_data.pdf (Fig. 6 of the paper).
"""
from __future__ import annotations

import gzip
import json
import sys
import time

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.optimize import brentq

jax.config.update("jax_enable_x64", True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import deepnet as dn  # noqa: E402
from .deepnet import D, fields, forward_all, pipeline_init, pipeline_tick  # noqa: E402
from .common import ROOT  # noqa: E402

DATA = ROOT / "data"
RES = ROOT / "results" / "real_data.json"
FIG = ROOT / "figures" / "real_data.pdf"
n, m, PER_CLASS, NOUT = 16, 32, 12, 10
S = PER_CLASS * NOUT


# ---------------------------------------------------------------- data
def _idx(path):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def load(name):
    if name in ("mnist", "fashion"):
        X = _idx(DATA / name / "train-images-idx3-ubyte.gz").reshape(-1, 784).astype(float)
        y = _idx(DATA / name / "train-labels-idx1-ubyte.gz").astype(int)
    else:
        raw = np.fromfile(DATA / "cifar10" / "cifar-10-batches-bin" / "data_batch_1.bin", dtype=np.uint8)
        rec = raw.reshape(-1, 3073)
        y, X = rec[:, 0].astype(int), rec[:, 1:].astype(float)
    return X / 255.0, y


def problem(name, seed=0):
    """S images (PER_CLASS per class), PCA to n components fitted on 5000 images, one-hot targets."""
    X, y = load(name)
    rng = np.random.default_rng(seed)
    fit = X[rng.choice(len(X), 5000, replace=False)]
    mean = fit.mean(0)
    _, _, Vt = np.linalg.svd(fit - mean, full_matrices=False)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == k), PER_CLASS, replace=False) for k in range(NOUT)])
    Z = (X[idx] - mean) @ Vt[:n].T
    Z = Z / Z.std(0)
    Y = np.eye(NOUT)[y[idx]]
    return jnp.array(Z), jnp.array(Y)


def ell10(hN, Y):
    return 0.5 * jnp.mean(jnp.sum((hN[:, :NOUT] - Y) ** 2, axis=1))


# ---------------------------------------------------------------- interpolating minimum
def init_coeffs(seed):
    rng = np.random.default_rng(seed)
    return {k: [rng.normal(size=shape) * s / np.sqrt(shape[-1]) for s in (1.0, 0.5, 0.3)]
            for k, shape in (("U", (n, m)), ("V", (m, n)), ("b", (m, 1)))}


def minimum(name, N, seed=0, iters=60, tol=1e-12):
    X, Y = problem(name, seed)
    dt = D / N
    co = init_coeffs(seed + 1)
    co["b"] = [a[:, 0] for a in co["b"]]
    flat, unflat = ravel_pytree(fields(co, N))
    out = lambda f: forward_all(unflat(f), X, dt)[-1][:, :NOUT].reshape(-1)
    res = jax.jit(lambda f: out(f) - Y.reshape(-1))
    R, CH = S * NOUT, 100                              # Jacobian in chunks of CH rows (bounded memory)

    @jax.jit
    def jac(f):
        _, vjp = jax.vjp(out, f)
        E = jnp.eye(R).reshape(R // CH, CH, R)
        return jax.lax.map(lambda e: jax.vmap(lambda v: vjp(v)[0])(e), E).reshape(R, -1)
    r = res(flat)
    hist = [float(jnp.max(jnp.abs(r)))]
    for _ in range(iters):
        if hist[-1] < tol:
            break
        J = jac(flat)
        step = J.T @ jnp.linalg.solve(J @ J.T + 1e-14 * jnp.eye(J.shape[0]), r)
        a = 1.0
        while a > 1e-4:
            new = flat - a * step
            rn = res(new)
            if float(jnp.max(jnp.abs(rn))) < hist[-1]:
                break
            a /= 2
        flat, r = new, rn
        hist.append(float(jnp.max(jnp.abs(r))))
    J = np.asarray(jac(flat))
    idx = np.asarray(ravel_pytree(jax.tree_util.tree_map(lambda a: jnp.broadcast_to(
        jnp.arange(N).reshape((N,) + (1,) * (a.ndim - 1)), a.shape), unflat(flat)))[0]).astype(int)
    return dict(X=X, Y=Y, dt=dt, N=N, flat=flat, unflat=unflat, residual=hist[-1], gn_iters=len(hist) - 1,
                J=J, idx=idx, n_params=int(flat.size))


def kernel(mn):
    """kappa_max of K H (H = I/S), the top mode v, and its depth profile q_k (sum dtau q_k = 1)."""
    J, idx, N, dt = mn["J"], mn["idx"], mn["N"], mn["dt"]
    K = J @ J.T / dt                                   # sum_k dtau Theta_k, Theta_k = J_k J_k^T / dtau^2
    kap, V = np.linalg.eigh(K / S)                     # H^1/2 K H^1/2 with H = I/S
    v = V[:, -1]
    q = np.array([np.sum((v @ J[:, idx == k]) ** 2) for k in range(N)]) / dt**2 / S / kap[-1]
    return float(kap[-1]), kap, q


def kappa_first_moment(mn):
    """Largest eigenvalue kappa_1 of K_1 H, K_1 = int (D - sigma) N(sigma) dsigma (sigma_k = k dtau), and the
    threshold it guarantees, G_1 = (pi/2) D kappa_max / kappa_1: the pipeline is stable for (2/c) kappa_1 < (pi/2) gamma,
    i.e. for G < G_1 (the bound pi/2 for a kernel at the input, (pi/2)/(1 - sigma) for a kernel at depth sigma)."""
    J, idx, N, dt = mn["J"], mn["idx"], mn["N"], mn["dt"]
    w = np.array([D - dt * (k + 1) for k in range(N)])[idx]
    kap1 = float(np.linalg.eigvalsh((J * w) @ J.T / dt / S)[-1])
    kap_max = float(np.linalg.eigvalsh(J @ J.T / dt / S)[-1])
    return kap1, np.pi / 2 * D * kap_max / kap1


# ---------------------------------------------------------------- pipeline near the minimum
def lyapunov_rate(mn, kap_max, G, rounds=100, eps=1e-7, seed=3):
    """Leading Lyapunov exponent of the pipeline at the minimum (a fixed point of the tick map), in units of
    1/T (T = 2D/c, one round trip), at G = 2 D kappa_max / c. The deviation of the full pipeline state
    (params, hs, ds) is rescaled to eps after every round trip (2N ticks), so it stays linear; the exponent is
    the mean log growth per round trip over the second half. It is the rightmost Re s of the exact discrete
    characteristic equation, slow modes included (a fit of the residual envelope saturates once the rate is
    large; single-mode analyses neglect the coupling of the modes, which matters on real data)."""
    X, Y, dt, unflat, flat, N = mn["X"], mn["Y"], mn["dt"], mn["unflat"], mn["flat"], mn["N"]
    c = 2 * D * kap_max / G
    ht = dt / c
    with cost10():
        p0 = unflat(flat)
        z0, unz = ravel_pytree((p0, *pipeline_init(p0, X, Y, dt)))

        def tick(z, _):
            return ravel_pytree(pipeline_tick(*unz(z), X, Y, dt, ht))[0], None
        trip = jax.jit(lambda z: jax.lax.scan(tick, z, None, length=2 * N)[0])
        u = jnp.array(np.random.default_rng(seed).normal(size=z0.size))
        z = z0 + eps * u / jnp.linalg.norm(u)
        logs = []
        for _ in range(rounds):
            d = trip(z) - z0
            nd = float(jnp.linalg.norm(d))
            logs.append(np.log(nd / eps))
            z = z0 + eps * d / nd
    return float(np.mean(logs[rounds // 2:]))


class cost10:
    """Use the 10-output cost in deepnet's pipeline (pipeline_init and pipeline_tick look up deepnet.ell)."""
    def __enter__(self):
        self.old, dn.ell = dn.ell, ell10

    def __exit__(self, *exc):
        dn.ell = self.old


def G_crit(mn, kap_max, lo=np.pi / 2, Gmax=512.0):
    """Zero of the Lyapunov rate in G: the bound is checked at lo = pi/2, the bracket is found by doubling.
    Below threshold the rate is that of the slowest mode (slightly negative), so the zero is reached where the
    oscillatory branch crosses it; the bias in G is of the order of xtol."""
    f = lambda G: lyapunov_rate(mn, kap_max, G)
    f_lo = f(lo)
    a, hi = lo, 2.0
    while True:
        f_hi = f(hi)
        if f_hi > 0 or hi >= Gmax:
            break
        a, hi = hi, 2 * hi
    if not (f_lo < 0 < f_hi):
        return None, dict(lo=lo, f_lo=f_lo, hi=hi, f_hi=f_hi)
    return brentq(f, a, hi, xtol=2e-2), dict(lo=lo, f_lo=f_lo, a=a, hi=hi, f_hi=f_hi)


def run(name, N, seed=0):
    t0 = time.time()
    mn = minimum(name, N, seed)
    kap_max, kap, q = kernel(mn)
    Gc, bracket = G_crit(mn, kap_max)
    kap1, G1 = kappa_first_moment(mn)
    out = dict(dataset=name, N=N, S=S, n=n, m=m, n_params=mn["n_params"], residual=mn["residual"],
               gn_iters=mn["gn_iters"], kappa_max=kap_max, kappa_top5=[float(k) for k in kap[-5:][::-1]],
               lr_bound=float(np.pi / (4 * D * kap_max)), G_c=Gc, lr_c=None if Gc is None else float(Gc / (2 * D * kap_max)),
               ratio_to_bound=None if Gc is None else float(Gc / (np.pi / 2)),
               profile=[float(x) for x in q], profile_mean_depth=float(np.sum(mn["dt"] * q * mn["dt"] * np.arange(1, N + 1))),
               kappa_1=kap1, G_1=G1, bracket=bracket, seconds=time.time() - t0)
    print(f"  {name:8s} N = {N:3d}: {mn['n_params']} params, residual {mn['residual']:.1e} ({mn['gn_iters']} GN), "
          f"kappa_max = {kap_max:.4g}, lr bound = {out['lr_bound']:.4g}, G_c = {Gc}, "
          f"G_c/(pi/2) = {out['ratio_to_bound']}, rate at pi/2 = {bracket['f_lo']:.4f}, {out['seconds']:.0f} s", flush=True)
    return out


def plot(results):
    """(a) Threshold against the mean depth of the top mode (filled) and the first-moment bound G_1 (open), with the
    threshold (pi/2)/(1 - sigma) of a kernel at a single depth and the bound pi/2; (b) depth profiles of the top modes at the largest N."""
    names = {"mnist": "MNIST", "fashion": "Fashion-MNIST", "cifar10": "CIFAR-10"}
    marks = {"mnist": "o", "fashion": "s", "cifar10": "^"}
    sizes = {16: 9, 32: 18, 64: 30}
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5})
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.75))
    sb = np.linspace(0, 0.9, 200)
    ax[0].plot(sb, 1 / (1 - sb), "k-", lw=0.8, label=r"kernel at depth $\bar\sigma$")
    ax[0].axhline(1, color="k", ls="--", lw=0.8, label=r"bound $\pi/2$")
    for nm, lab in names.items():
        rs = sorted([r for r in results if r["dataset"] == nm], key=lambda r: r["N"])
        if rs:
            ax[0].scatter([r["profile_mean_depth"] for r in rs], [r["ratio_to_bound"] for r in rs],
                          s=[sizes.get(r["N"], 20) for r in rs], marker=marks[nm], label=lab, zorder=3)
            ax[0].scatter([r["profile_mean_depth"] for r in rs], [r["G_1"] / (np.pi / 2) for r in rs],
                          s=[sizes.get(r["N"], 20) for r in rs], marker=marks[nm], facecolors="none",
                          edgecolors=ax[0].collections[-1].get_facecolor()[0], linewidths=0.7, zorder=3)
            r = rs[-1]
            sig = np.arange(1, r["N"] + 1) / r["N"]
            ax[1].plot(sig, r["profile"], label=lab)
    ax[0].set_xlim(0, 0.9); ax[0].set_ylim(0, 10)
    ax[0].set_xlabel(r"mean depth $\bar\sigma/D$"); ax[0].set_ylabel(r"$G_c/(\pi/2)$")
    ax[0].set_title("(a) threshold"); ax[0].legend(frameon=False, fontsize=4.8, loc="upper left")
    ax[1].set_xlabel(r"depth $\sigma/D$"); ax[1].set_title(f"(b) top mode, $N = {max(r['N'] for r in results)}$")
    ax[1].legend(frameon=False, fontsize=4.8, loc="upper left")
    fig.tight_layout(pad=0.3); FIG.parent.mkdir(parents=True, exist_ok=True); fig.savefig(FIG)
    print(f"wrote {RES} and {FIG}")


def main() -> None:
    """Arguments: datasets, each optionally with its depths, e.g. `mnist:16,32 fashion` (default: all three
    datasets at N = 16, 32, 64). Results are merged into results/real_data.json by (dataset, N), so the runs
    can be split into memory-capped jobs; the figure is drawn from everything in that file."""
    if sys.argv[1:] == ["--plot"]:
        return plot(json.loads(RES.read_text()))
    jobs = []
    for a in sys.argv[1:] or ["mnist", "fashion", "cifar10"]:
        nm, _, ns = a.partition(":")
        jobs += [(nm, int(N)) for N in (ns.split(",") if ns else (16, 32, 64))]
    print("Stability bound of pipelined training on real data (G = 2 D kappa_max / c < pi/2)")
    old = json.loads(RES.read_text()) if RES.exists() else []
    RES.parent.mkdir(parents=True, exist_ok=True)
    for nm, N in jobs:
        out = run(nm, N)
        old = [r for r in old if (r["dataset"], r["N"]) != (nm, N)] + [out]
        RES.write_text(json.dumps(old, indent=1))
    plot(old)


if __name__ == "__main__":
    main()
