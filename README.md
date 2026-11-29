# Training time and depth as a 1+1 field theory: numerical tests

Code for the numerical tests (Sec. V) of

> N. L. Holanda and I. E. Cunha, *Training time and depth as a 1+1 field theory of learning* (in preparation).

The paper describes the training of a deep residual network as a field theory in 1+1 dimensions, with the depth of the network as space and the training time as time. Its field equations, the master system, are the continuum limit of gradient descent and of the heavy-ball method, and they are the Hamilton system of a Bateman–Galley doubled action. A finite speed of the signals along depth describes pipelined training. This code tests the theory on deep tanh residual networks: the continuum limit, the Dirac flow of the doubled action, the stability of pipelined training near a minimum, and weight prediction (look-ahead), with and without momentum.

## Running

This is a [uv](https://docs.astral.sh/uv/) project (Python ≥ 3.12, NumPy, SciPy, mpmath, JAX on CPU in double precision, Matplotlib). Each command prints its checks and results, writes the numbers quoted in the paper to `results/`, and, where the paper has a figure, writes it to `figures/`. All these files are included in the repository. Times are for a laptop CPU.

| Command | Paper | Output | Time |
|---|---|---|---|
| `uv run run-deepnet` | Fig. 1; Secs. V B, V C: convergence to the master system, Dirac flow of the doubled action | `figures/master_deepnet.pdf`, `results/master_deepnet.json` | 40 s |
| `uv run run-deeptests` | Fig. 2; Sec. V B: heavy ball and Nesterov's method, pipeline against 1/c, independent upwind scheme | `figures/master_deeptests.pdf`, `results/master_deeptests.json` | 2 min |
| `uv run run-pipeline-hb` | Sec. V B: continuum limit of the pipelined heavy ball | `results/master_pipeline_hb.json` | 10 s |
| `uv run run-delay` | Fig. 3; Sec. V D: stability of pipelined training near a minimum, the delayed neural tangent kernel | `figures/master_delay.pdf`, `results/master_delay.json` | 70 s |
| `uv run run-lookahead` | Fig. 4; Sec. V D: look-ahead (weight prediction) in pipelined gradient descent | `figures/master_lookahead.pdf`, `results/master_lookahead.json` | 10 min |
| `uv run run-lookahead-momentum` | Fig. 5; Sec. V D: look-ahead with momentum, and the single-delay setting of Kosson et al. | `figures/master_lookahead_momentum.pdf`, `results/master_lookahead_momentum.json` | 25 min |
| `uv run run-momentum-identity` | Sec. V D: the look-ahead over the momentum time on the nonlinear pipeline, and Nesterov's look-ahead | `results/master_momentum_identity.json` | 6 min |

Section and figure numbers refer to the version of the paper that this release accompanies.

## Network and data

All tests use the residual network of Sec. V A: width 4, blocks U tanh(V h + b) with hidden width 8, 16 samples with inputs in [−1, 1]², targets sin(π x₁) x₂ + 0.3, the squared-error cost, depth D = 1, and parameter fields that are smooth in depth, so that networks with different numbers of layers sample the same continuum fields.

## Layout

```
src/master_experiments/common.py              paths
src/master_experiments/deepnet.py             network, pipeline, Dirac flow, tracking (Fig. 1)
src/master_experiments/deeptests.py           convergence tests (Fig. 2)
src/master_experiments/pipeline_hb.py         pipelined heavy ball
src/master_experiments/delay.py               stability near a minimum (Fig. 3)
src/master_experiments/lookahead.py           look-ahead in pipelined gradient descent (Fig. 4)
src/master_experiments/lookahead_momentum.py  look-ahead with momentum (Fig. 5)
src/master_experiments/momentum_identity.py   look-ahead over the momentum time, nonlinear pipeline
results/                                      numbers quoted in the paper
figures/                                      figures of Sec. V
```

## License

MIT; see `LICENSE`.
