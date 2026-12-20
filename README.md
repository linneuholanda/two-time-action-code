# Training time and depth as a 1+1 field theory: numerical tests

Code for the numerical tests (Sec. V) of

> N. L. Holanda and I. E. Cunha, *Training time and depth as a 1+1 field theory of learning*, [arXiv:2611.40219](https://arxiv.org/abs/2611.40219).

The paper describes the training of a deep residual network as a field theory in 1+1 dimensions, with the depth of the network as space and the training time as time. Its field equations, the master system, are the continuum limit of gradient descent and of the heavy-ball method, and they are the Hamilton system of a Bateman–Galley doubled action. A finite speed of the signals along depth describes pipelined training. This code tests the theory on deep tanh residual networks: the continuum limit, the Dirac flow of the doubled action, the stability of pipelined training near a minimum, and weight prediction (look-ahead), with and without momentum; and it tests the stability bound on interpolating minima of MNIST, Fashion-MNIST and CIFAR-10.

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
| `uv run run-real-data` | Fig. 6; Sec. V D: the stability bound on real data (needs the datasets, see below) | `figures/real_data.pdf`, `results/real_data.json` | 1 h |

Section and figure numbers refer to the version of the paper that this release accompanies.

## Network and data

All tests use the residual network of Sec. V A: width 4, blocks U tanh(V h + b) with hidden width 8, 16 samples with inputs in [−1, 1]², targets sin(π x₁) x₂ + 0.3, the squared-error cost, depth D = 1, and parameter fields that are smooth in depth, so that networks with different numbers of layers sample the same continuum fields.

The test on real data (`run-real-data`, end of Sec. V D) trains the same network, with input width 16 and hidden width 32, to interpolating minima on 120 training images (12 per class) of each dataset, with the first 16 principal components of an image as input and the squared error of 10 outputs against the one-hot label as cost. The datasets are not part of this repository. Place the original files under `data/`:

```
data/mnist/train-images-idx3-ubyte.gz      MD5 f68b3c2dcbeaaa9fbdd348bbdeb94873
data/mnist/train-labels-idx1-ubyte.gz      MD5 d53e105ee54ea40749a09fcbcd1e9432
data/fashion/train-images-idx3-ubyte.gz    MD5 8d4fb7e6c68d591d4c3dfef9ec88bf0d
data/fashion/train-labels-idx1-ubyte.gz    MD5 25c81989df183df01b3e8a0aad5dffbe
data/cifar10/cifar-10-batches-bin/data_batch_1.bin   from cifar-10-binary.tar.gz, MD5 c32a1d4ab5d03f1284b67883e8d87530
```

MNIST is from the mirror `https://storage.googleapis.com/cvdf-datasets/mnist/`, Fashion-MNIST from `http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/` (the links of its README), and CIFAR-10 from `https://www.cs.toronto.edu/~kriz/cifar.html`. The nine runs (three datasets, N = 16, 32 and 64 layers) take about an hour in all (5 to 16 min each at N = 64). They can be split into separate jobs, for example `uv run run-real-data mnist:16,32 fashion`; each job merges its results into `results/real_data.json` by dataset and N, and `uv run run-real-data --plot` redraws the figure from that file.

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
src/master_experiments/real_data.py           stability bound on MNIST, Fashion-MNIST, CIFAR-10 (Fig. 6)
results/                                      numbers quoted in the paper
figures/                                      figures of Sec. V
data/                                         datasets for real_data.py (not included)
```

## License

MIT; see `LICENSE`.
