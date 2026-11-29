"""Deep residual networks: Dirac flow of the doubled action, and tracking of the master equation.

Network: width n, N residual blocks f(theta_k, h) = U_k tanh(V_k h + b_k) with hidden width m,
h_k = h_{k-1} + dtau f(theta_k, h_{k-1}), dtau = D/N, input embedded as h_0 = (x, 0, ...), cost
ell = mean_s (h_N[s, 0] - y_s)^2 / 2. Parameter fields are smooth in depth, so that networks of
different depth sample the same continuum fields.

(a) Dirac-flow test, as in Sec. IV of N. L. Holanda and I. E. Cunha, "Backpropagation as Dirac-bracket
    dynamics of dissipative training". A generic Dirac flow
        zdot = Omega grad H - Omega J^T M^-1 J Omega grad H,   J = dTheta/dz,  M = J Omega J^T,
    of the doubled action (Secs. II B and IV B of the paper): Hamiltonian, constraints and all
    derivatives by automatic differentiation; no backward pass is coded. The errors on the
    constraint surface of the Coulomb limit are obtained by solving the (linear) adjoint
    constraint. Checked pointwise:
      Coulomb limit, off the physical limit: thetadot, Pdot equal Hamilton's equations of
        H_W + L(theta_1) - L(theta_2) with L by reverse-mode autodiff (backpropagation), and
        hdot equals the forward-mode Jacobian-vector product;
      finite c, crossed pairing, physical limit: the flow equals the pipeline (forward flow,
        retarded error flow, local force);
      negative control: the Poisson flow without constraints misses the gradient.
    Then integrated from the physical limit and compared with ordinary training.
(b) Tracking: synchronous and pipelined gradient flow for N = 8 ... 128 against N = 512.

Writes figures/master_deepnet.pdf and results/master_deepnet.json.
"""
from __future__ import annotations

import json
import time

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

from .common import ROOT  # noqa: E402

FIG = ROOT / "figures" / "master_deepnet.pdf"
RES = ROOT / "results" / "master_deepnet.json"
D = 1.0


# ---------------------------------------------------------------- network
def make_problem(n, m, S, seed=0):
    rng = np.random.default_rng(seed)
    X2 = rng.uniform(-1, 1, size=(S, 2))
    Y = np.sin(np.pi * X2[:, 0]) * X2[:, 1] + 0.3
    X = np.zeros((S, n)); X[:, :2] = X2
    coeffs = {k: [rng.normal(size=shape) * s for s in (0.6, 0.4, 0.3)]
              for k, shape in (("U", (n, m)), ("V", (m, n)), ("b", (m,)))}
    return jnp.array(X), jnp.array(Y), coeffs


def fields(coeffs, N):
    tau = D / N * jnp.arange(1, N + 1)
    basis = [jnp.ones_like(tau), jnp.sin(jnp.pi * tau), jnp.cos(2 * jnp.pi * tau)]
    out = {}
    for k, (a, b_, c_) in coeffs.items():
        out[k] = sum(bb[(...,) + (None,) * a.ndim] * jnp.array(cc) for bb, cc in zip(basis, (a, b_, c_)))
    return out                                      # U (N,n,m), V (N,m,n), b (N,m)


def block(th, h):                                   # h (S, n)
    return jnp.tanh(h @ th["V"].T + th["b"]) @ th["U"].T


def forward_all(params, X, dt):
    def step(h, th):
        h = h + dt * block(th, h)
        return h, h
    _, hs = jax.lax.scan(step, X, params)
    return hs                                       # (N, S, n): h_1 ... h_N


def ell(hN, Y):
    return 0.5 * jnp.mean((hN[:, 0] - Y) ** 2)


def loss(params, X, Y, dt):
    return ell(forward_all(params, X, dt)[-1], Y)


# ---------------------------------------------------------------- training
def train_sync(params, X, Y, dt, h, n_steps, every):
    g = jax.grad(loss)

    def step(p, _):
        gr = g(p, X, Y, dt)
        p = jax.tree_util.tree_map(lambda a, b: a - h / dt * b, p, gr)   # lambda = h/(gamma dtau), gamma = 1
        return p, None

    def chunk(p, _):
        p, _ = jax.lax.scan(step, p, None, length=every)
        return p, p
    _, traj = jax.jit(lambda p: jax.lax.scan(chunk, p, None, length=n_steps // every))(params)
    return traj


def pipeline_init(params, X, Y, dt):
    hs = forward_all(params, X, dt)
    gl = jax.grad(ell)(hs[-1], Y)
    N = hs.shape[0]
    hin = jnp.concatenate([X[None], hs[:-1]])

    def back(d_next, k):
        th = jax.tree_util.tree_map(lambda a: a[k], params)
        _, vjp = jax.vjp(lambda hh: block(th, hh), hin[k])
        return d_next + dt * vjp(d_next)[0], d_next

    _, ds_rev = jax.lax.scan(back, gl, jnp.arange(N - 1, 0, -1))
    ds = jnp.concatenate([ds_rev[::-1], gl[None]])   # d_1 ... d_N
    # ds_rev holds d_N, d_{N-1}, ..., d_2 before each update; rebuild exactly:
    d, out = gl, [gl]
    for k in range(N - 1, 0, -1):
        th = jax.tree_util.tree_map(lambda a: a[k], params)
        _, vjp = jax.vjp(lambda hh: block(th, hh), hin[k])
        d = d + dt * vjp(d)[0]
        out.append(d)
    ds = jnp.stack(out[::-1])
    return hs, ds


def pipeline_tick(params, hs, ds, X, Y, dt, ht):
    hin = jnp.concatenate([X[None], hs[:-1]])
    vblock = jax.vmap(block)
    h_new = hin + dt * vblock(params, hin)
    gl = jax.grad(ell)(hs[-1], Y)
    p_next = jax.tree_util.tree_map(lambda a: a[1:], params)

    def vjp_h(th, hh, dd):
        return jax.vjp(lambda x_: block(th, x_), hh)[1](dd)[0]
    d_adv = ds[1:] + dt * jax.vmap(vjp_h)(p_next, hs[:-1], ds[1:])
    d_new = jnp.concatenate([d_adv, gl[None]])

    def vjp_th(th, hh, dd):
        return jax.vjp(lambda t_: block(t_, hh), th)[1](dd)[0]
    gr = jax.vmap(vjp_th)(params, hin, ds)
    params = jax.tree_util.tree_map(lambda a, b: a - ht * b, params, gr)
    return params, h_new, d_new


def train_pipeline(params, X, Y, dt, c, n_ticks, every):
    ht = dt / c
    hs, ds = pipeline_init(params, X, Y, dt)

    def step(carry, _):
        p, hs_, ds_ = carry
        return pipeline_tick(p, hs_, ds_, X, Y, dt, ht), None

    def chunk(carry, _):
        carry, _ = jax.lax.scan(step, carry, None, length=every)
        return carry, carry[0]
    _, traj = jax.jit(lambda c0: jax.lax.scan(chunk, c0, None, length=n_ticks // every))((params, hs, ds))
    return traj


def tracking():
    """Successive differences of the parameter fields of N and 2N layers (common depths), in the L2 norm over
    depth, max over t and at t = 1, relative to the norm of the fields."""
    n, m, S = 4, 8, 16
    X, Y, coeffs = make_problem(n, m, S)
    T, T_S = 4.0, 0.25
    Ns = (16, 32, 64, 128, 256, 512)
    out = {}
    h = 0.01
    steps, every = int(round(T / h)), int(round(T_S / h))
    c = 2.0
    runs = {"sync": {N: train_sync(fields(coeffs, N), X, Y, D / N, h, steps, every) for N in Ns},
            "pipeline": {N: train_pipeline(fields(coeffs, N), X, Y, D / N, c, int(round(T * c * N)),
                                           int(round(T_S * c * N))) for N in Ns}}
    def fnorm(p, N):                                 # L2 norm over depth at each sampled time
        return np.sqrt(sum(np.sum(np.asarray(v).reshape(v.shape[0], N, -1) ** 2, axis=(1, 2)) for v in p.values()) * D / N)
    for k_, tr in runs.items():
        scale = float(np.max(fnorm(tr[Ns[-1]], Ns[-1])))
        per_t = np.array([fnorm({k: tr[N][k] - tr[2 * N][k][:, 1::2] for k in tr[N]}, N) / scale for N in Ns[:-1]])
        rel, rel1 = per_t.max(axis=1).tolist(), per_t[:, 3].tolist()          # max over t in [0, T]; t = 1
        out[k_] = dict(N=list(Ns[:-1]), h=h, T=T, c=(c if k_ == "pipeline" else None), norm="L2 over depth",
                       rel_diff=rel, ratios=[rel[i] / rel[i + 1] for i in range(len(rel) - 1)],
                       rel_diff_t1=rel1, ratios_t1=[rel1[i] / rel1[i + 1] for i in range(len(rel1) - 1)])
    lc = {k_: [float(loss(jax.tree_util.tree_map(lambda a: a[i], tr[Ns[-1]]), X, Y, D / Ns[-1]))
               for i in range(steps // every)] for k_, tr in runs.items()}
    out["loss_curves"] = dict(t=[T_S * (i + 1) for i in range(steps // every)], N=Ns[-1], **lc)
    return out


# ---------------------------------------------------------------- Dirac flow of the doubled action
class Doubled:
    """Phase space of the doubled theory for a small network; z = (q, p) flat."""

    def __init__(self, N, n, m, S, mu, gam, c, seed=1):
        self.N, self.n, self.S, self.mu, self.gam, self.c = N, n, S, mu, gam, c
        self.dt = D / N
        self.X, self.Y, coeffs = make_problem(n, m, S, seed)
        self.theta0 = fields(coeffs, N)
        flat, self.unflat = ravel_pytree(self.theta0)
        self.nth, self.nh = flat.size, N * S * n
        self.sizes = [self.nth, self.nth, self.nh, self.nh, self.nh, self.nh]
        self.nq = sum(self.sizes)

    def split(self, v):
        out, i = [], 0
        for s in self.sizes:
            out.append(v[i:i + s]); i += s
        return out

    def unpack(self, z):
        q, p = z[:self.nq], z[self.nq:]
        th1, th2, h1, h2, d1, d2 = self.split(q)
        P1, P2, pi1, pi2, rho1, rho2 = self.split(p)
        rs = lambda v: v.reshape(self.N, self.S, self.n)
        return (self.unflat(th1), self.unflat(th2), rs(h1), rs(h2), rs(d1), rs(d2)), (P1, P2, pi1, pi2, rho1, rho2), \
            (th1, th2)

    def H_W(self, th1, th2, P1, P2):
        mk, gk = self.mu * self.dt, self.gam * self.dt
        return (jnp.sum((P1 - gk / 2 * th2) ** 2) - jnp.sum((P2 + gk / 2 * th1) ** 2)) / (2 * mk)

    def phi(self, th, h):
        hin = jnp.concatenate([self.X[None], h[:-1]])
        return (h - hin) / self.dt - jax.vmap(block)(th, hin)

    def H(self, z):
        (t1, t2, h1, h2, d1, d2), (P1, P2, *_), (f1, f2) = self.unpack(z)
        Hc = self.H_W(f1, f2, P1, P2)
        Hc -= self.dt * jnp.sum(d1 * self.phi(t1, h1)) - self.dt * jnp.sum(d2 * self.phi(t2, h2))
        return Hc + ell(h1[-1], self.Y) - ell(h2[-1], self.Y)

    def theta_finite_c(self, z):
        _, (P1, P2, pi1, pi2, rho1, rho2), _ = self.unpack(z)
        d1, d2 = self.split(z[:self.nq])[4:6]
        return jnp.concatenate([pi1 + self.dt * d2 / self.c, pi2 - self.dt * d1 / self.c, rho1, rho2])

    def theta_coulomb(self, z):
        (t1, t2, h1, h2, d1, d2), (P1, P2, pi1, pi2, rho1, rho2), _ = self.unpack(z)
        gH = jax.grad(self.H)(z)
        gh1, gh2 = self.split(gH[:self.nq])[2:4]
        return jnp.concatenate([pi1, pi2, rho1, rho2, self.dt * self.phi(t1, h1).ravel(),
                                self.dt * self.phi(t2, h2).ravel(), gh1, gh2])

    def flow(self, z, Theta):
        g = jax.grad(self.H)(z)
        Og = jnp.concatenate([g[self.nq:], -g[:self.nq]])
        if Theta is None:
            return Og
        Jt = jax.jacfwd(Theta)(z)
        OJt = jnp.concatenate([Jt[:, self.nq:], -Jt[:, :self.nq]], axis=1).T     # Omega J^T
        M = Jt @ OJt
        return Og - OJt @ jnp.linalg.solve(M, Jt @ Og)

    def pack(self, th1, th2, h1, h2, d1, d2, P1, P2, pi1, pi2, rho1, rho2):
        return jnp.concatenate([th1, th2, h1.ravel(), h2.ravel(), d1.ravel(), d2.ravel(), P1, P2, pi1, pi2, rho1, rho2])

    def coulomb_point(self, th1, th2, P1, P2):
        """Point on the Coulomb-limit constraint surface: forward pass, errors from psi = 0."""
        h1 = forward_all(self.unflat(th1), self.X, self.dt)
        h2 = forward_all(self.unflat(th2), self.X, self.dt)
        zero = jnp.zeros(self.nh)
        z0 = self.pack(th1, th2, h1, h2, zero, zero, P1, P2, zero, zero, zero, zero)

        def psi(dd):                                   # psi_i = dH/dh_i, linear in the errors
            z = z0.at[self.nth * 2 + 2 * self.nh:self.nth * 2 + 4 * self.nh].set(dd)
            return self.split(jax.grad(self.H)(z)[:self.nq])[2:4]
        r0 = jnp.concatenate(psi(jnp.zeros(2 * self.nh)))
        Jd = jax.jacfwd(lambda dd: jnp.concatenate(psi(dd)))(jnp.zeros(2 * self.nh))
        dd = jnp.linalg.solve(Jd, -r0)
        return z0.at[self.nth * 2 + 2 * self.nh:self.nth * 2 + 4 * self.nh].set(dd)


def dirac_test():
    out = {}
    sysd = Doubled(N=4, n=3, m=3, S=4, mu=1.0, gam=2.0, c=1.5)
    key = np.random.default_rng(7)
    th0, _ = ravel_pytree(sysd.theta0)
    th1 = th0 + 0.1 * jnp.array(key.normal(size=sysd.nth))
    th2 = th0 + 0.1 * jnp.array(key.normal(size=sysd.nth))
    P1, P2 = (jnp.array(key.normal(size=sysd.nth)) * 0.1 for _ in range(2))
    # Coulomb limit, off the physical limit
    z = sysd.coulomb_point(th1, th2, P1, P2)
    fl = jax.jit(lambda zz: sysd.flow(zz, sysd.theta_coulomb))(z)
    L = lambda f: loss(sysd.unflat(f), sysd.X, sysd.Y, sysd.dt)
    Hred = lambda a, b, p1, p2: sysd.H_W(a, b, p1, p2) + L(a) - L(b)
    gr = jax.grad(Hred, argnums=(0, 1, 2, 3))(th1, th2, P1, P2)
    q = sysd.split(fl[:sysd.nq]); p = sysd.split(fl[sysd.nq:])
    err_th = max(float(jnp.max(jnp.abs(q[0] - gr[2]))), float(jnp.max(jnp.abs(q[1] - gr[3]))))
    err_P = max(float(jnp.max(jnp.abs(p[0] + gr[0]))), float(jnp.max(jnp.abs(p[1] + gr[1]))))
    jvp = jax.jvp(lambda f: forward_all(sysd.unflat(f), sysd.X, sysd.dt), (th1,), (q[0],))[1].ravel()
    err_h = float(jnp.max(jnp.abs(q[2] - jvp)))
    scale = float(jnp.max(jnp.abs(gr[0])))
    out["coulomb_pointwise"] = dict(theta_dot=err_th, P_dot=err_P, h_dot_vs_jvp=err_h, grad_scale=scale,
                                    copy_separation=float(jnp.max(jnp.abs(th1 - th2))))
    pf = sysd.flow(z, None)
    out["poisson_only"] = dict(h_dot_max=float(jnp.max(jnp.abs(sysd.split(pf[:sysd.nq])[2]))),
                               jvp_max=float(jnp.max(jnp.abs(jvp))))   # Poisson flow freezes the activations
    # finite c, crossed pairing, physical limit: flow = pipeline
    th = th1
    h = jnp.array(key.normal(size=(sysd.N, sysd.S, sysd.n))) * 0.5
    d = jnp.array(key.normal(size=(sysd.N, sysd.S, sysd.n))) * 0.1
    zero = jnp.zeros(sysd.nh)
    zc = sysd.pack(th, th, h, h, d, d, P1, -P1, -sysd.dt * d.ravel() / sysd.c, sysd.dt * d.ravel() / sysd.c, zero, zero)
    flc = jax.jit(lambda zz: sysd.flow(zz, sysd.theta_finite_c))(zc)
    q = sysd.split(flc[:sysd.nq]); p = sysd.split(flc[sysd.nq:])
    params = sysd.unflat(th)
    _, ht_rate, dt_rate = (None, None, None)
    ht_ = sysd.dt / sysd.c
    p_new, h_new, d_new = pipeline_tick(params, h, d, sysd.X, sysd.Y, sysd.dt, ht_)
    hdot_pipe = (h_new - h) / ht_
    ddot_pipe = (d_new - d) / ht_
    force = (ravel_pytree(p_new)[0] - th) / ht_                     # = -(df/dtheta)^T delta (gamma = 1 update)
    gW = jax.grad(sysd.H_W, argnums=(0, 1, 2, 3))(th, th, P1, -P1)
    Pdot_expect = -gW[0] + sysd.dt * force
    out["finite_c_pointwise"] = dict(
        h_dot=float(jnp.max(jnp.abs(q[2] - hdot_pipe.ravel()))), h_dot_copy2=float(jnp.max(jnp.abs(q[3] - hdot_pipe.ravel()))),
        delta_dot=float(jnp.max(jnp.abs(q[4] - ddot_pipe.ravel()))), delta_dot_copy2=float(jnp.max(jnp.abs(q[5] - ddot_pipe.ravel()))),
        theta_dot=float(jnp.max(jnp.abs(q[0] - gW[2]))), P_dot=float(jnp.max(jnp.abs(p[0] - Pdot_expect))),
        scale=float(jnp.max(jnp.abs(ddot_pipe))))
    # integration of the Coulomb-limit Dirac flow from the physical limit vs ordinary heavy ball
    T = 3.0
    gk0 = sysd.gam * sysd.dt
    z0 = sysd.coulomb_point(th0, th0, gk0 / 2 * th0, -gk0 / 2 * th0)   # zero velocity on the physical limit
    f_jit = jax.jit(lambda zz: sysd.flow(zz, sysd.theta_coulomb))
    t_ev = np.linspace(0, T, 31)
    t0 = time.time()
    sol = solve_ivp(lambda t, y: np.asarray(f_jit(jnp.array(y))), [0, T], np.asarray(z0), t_eval=t_ev,
                    rtol=1e-10, atol=1e-12, method="DOP853")
    mk, gk = sysd.mu * sysd.dt, sysd.gam * sysd.dt
    gL = jax.jit(jax.grad(L))

    def hb(t, y):
        x, v = y[:sysd.nth], y[sysd.nth:]
        return np.concatenate([v, (-gk * v - np.asarray(gL(jnp.array(x)))) / mk])
    ref = solve_ivp(hb, [0, T], np.concatenate([np.asarray(th0), np.zeros(sysd.nth)]), t_eval=t_ev,
                    rtol=1e-10, atol=1e-12, method="DOP853")
    avg = 0.5 * (sol.y[:sysd.nth] + sol.y[sysd.nth:2 * sysd.nth])
    sep = np.max(np.abs(sol.y[:sysd.nth] - sol.y[sysd.nth:2 * sysd.nth]), axis=0)
    viol = [float(jnp.max(jnp.abs(sysd.theta_coulomb(jnp.array(sol.y[:, i]))))) for i in range(len(t_ev))]
    L_dirac = [float(L(jnp.array(avg[:, i]))) for i in range(len(t_ev))]
    L_ref = [float(L(jnp.array(ref.y[:sysd.nth, i]))) for i in range(len(t_ev))]
    out["coulomb_integration"] = dict(T=T, max_param_dev=float(np.max(np.abs(avg - ref.y[:sysd.nth]))),
                                      max_constraint_violation=max(viol), max_copy_separation=float(np.max(sep)),
                                      seconds=time.time() - t0)
    dev = np.max(np.abs(avg - ref.y[:sysd.nth]), axis=0)
    out["curves"] = dict(t=list(t_ev), L_dirac=L_dirac, L_ref=L_ref, deviation=dev.tolist(), separation=sep.tolist(),
                         violation=viol)
    return out


def main() -> None:
    print("Deep residual networks: Dirac flow of the doubled action and tracking of the master equation")
    res = {"dirac": dirac_test()}
    d = res["dirac"]
    print(f"  Coulomb limit, off the physical limit (copies {d['coulomb_pointwise']['copy_separation']:.2f} apart): "
          f"|thetadot - dH/dP| = {d['coulomb_pointwise']['theta_dot']:.1e}, |Pdot + grad| = {d['coulomb_pointwise']['P_dot']:.1e} "
          f"(gradient scale {d['coulomb_pointwise']['grad_scale']:.1e}), |hdot - JVP| = {d['coulomb_pointwise']['h_dot_vs_jvp']:.1e}")
    print(f"  Poisson flow without constraints: max |hdot| = {d['poisson_only']['h_dot_max']:.1e} "
          f"(activations frozen; the Dirac flow gives the JVP, max {d['poisson_only']['jvp_max']:.1e})")
    fc = d["finite_c_pointwise"]
    print(f"  finite c, crossed, physical limit: hdot {fc['h_dot']:.1e}/{fc['h_dot_copy2']:.1e}, deltadot "
          f"{fc['delta_dot']:.1e}/{fc['delta_dot_copy2']:.1e}, thetadot {fc['theta_dot']:.1e}, Pdot {fc['P_dot']:.1e} "
          f"(scale {fc['scale']:.1e})")
    ci = d["coulomb_integration"]
    print(f"  Coulomb Dirac flow integrated to T = {ci['T']}: max |copy average - heavy ball| = {ci['max_param_dev']:.1e}, "
          f"constraints {ci['max_constraint_violation']:.1e}, copy separation {ci['max_copy_separation']:.1e} "
          f"({ci['seconds']:.0f} s)")
    res["tracking"] = tracking()
    for k in ("sync", "pipeline"):
        tr = res["tracking"][k]
        print(f"  tracking, {k}: max_t,tau |theta_N - theta_2N| / scale for N = {tr['N']}: "
              f"{['%.2e' % e for e in tr['rel_diff']]}, ratios {[round(r, 2) for r in tr['ratios']]}; at t = 1: "
              f"{['%.2e' % e for e in tr['rel_diff_t1']]}, ratios {[round(r, 2) for r in tr['ratios_t1']]}")

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5})
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for k, mk_, lab in (("sync", "o-", "sync."), ("pipeline", "s--", "pipe., $c = 2$")):
        tr = res["tracking"][k]
        ax[0].loglog(tr["N"], tr["rel_diff"], mk_, ms=3, label=lab + ", max over $t$")
        ax[0].loglog(tr["N"], tr["rel_diff_t1"], mk_, ms=3, mfc="none", lw=0.6, label=lab + ", $t = 1$")
    Ns = np.array(res["tracking"]["sync"]["N"])
    ax[0].loglog(Ns, res["tracking"]["sync"]["rel_diff"][0] * Ns[0] / Ns, "k:", lw=0.7, label=r"$\propto 1/N$")
    ax[0].set_xticks(list(Ns)); ax[0].set_xticklabels([str(v) for v in Ns])
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_ylim(1e-4, 1)
    ax[0].set_xlabel("$N$"); ax[0].set_title(r"(a) $|\theta_N - \theta_{2N}|$, relative"); ax[0].legend(frameon=False, fontsize=5.5, loc="upper right", ncol=1, handlelength=2.2)
    lc = res["tracking"]["loss_curves"]
    ax[1].semilogy(lc["t"], lc["sync"], "-", lw=0.9, label="synchronous")
    ax[1].semilogy(lc["t"], lc["pipeline"], "--", lw=0.9, label="pipelined, $c = 2$")
    ax[1].set_xlabel("training time $t$"); ax[1].set_ylabel("loss"); ax[1].set_title("(b) training, $N = 512$")
    ax[1].legend(frameon=False)
    cv = d["curves"]
    ax[2].semilogy(cv["t"][1:], np.maximum(cv["deviation"][1:], 1e-18), "o-", ms=2.5, lw=0.8, label="Dirac flow vs heavy ball")
    ax[2].semilogy(cv["t"][1:], np.maximum(cv["separation"][1:], 1e-18), ":", lw=0.9, label="copy separation")
    ax[2].semilogy(cv["t"][1:], np.maximum(cv["violation"][1:], 1e-18), "--", lw=0.9, label="constraint violation")
    ax[2].set_ylim(1e-17, 1e-8)
    ax[2].set_xlabel("training time $t$"); ax[2].set_title("(c) Dirac flow, Coulomb limit"); ax[2].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG)
    RES.write_text(json.dumps(res, indent=2, default=float) + "\n")
    print(f"  wrote {FIG.relative_to(ROOT)} and {RES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
