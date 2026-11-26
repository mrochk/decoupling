![Logo](images/logo.png)

# `Decoupling`: Fast tensor-based decoupling in Jax

Tensor decoupling is a methodology for decoupling multivariate functions using tensor decompositions.

This library aims to be the reference implementation of tensor decoupling algorithms.

### Usage

```python
import jax, jax.numpy as jnp
from decoupling import Algorithm, utils

def target(x): # define a simple polynomial
    return jnp.array([
        x[0]**3 + x[1]**2 + x[0]*x[1],
        x[1]**3 + x[0]**2 + x[0]*x[1],
    ])

key = jax.random.key(0)
rank = 4 

# collect information (inputs, outputs, jacobians)
samples = utils.collect_samples_from_random(key, target, ninputs=2, N=100)

decoupling = Algorithm(rank, key).fit(samples) # compute decoupling

e1, e2 = utils.function_error_from_callable(target, decoupling, samples.inputs)
print(f'Errors: e1={e1:.2f}, e2={e2:.2f}') # compare to target
# Errors: e1=1.20, e2=1.29 
```

### Installation

You can easily get `decoupling` from PyPI:
```bash
pip install decoupling
```
Otherwise to install from source:
```bash
git clone git@github.com:mrochk/decoupling.git
pip install decoupling
```

### Methodology

Tensor decoupling algorithms are used to find decoupled representations of target multivariate functions. This is illustrated below.

<p align="center">
<img src="images/decoupling.png" width=600>
</p>

This decoupled representation is a one-hidden-layer MLP, meaning that tensor decoupling approaches can be used to compress or build neural networks.

You can read more about the basic methodology in [this paper](https://arxiv.org/abs/1410.4060).

Our goal is to keep the source code as simple as possible, while being very fast by leveraging Jax's JIT compiler. 

### Context

The development of this library was started in the context of my master's [thesis](https://zenodo.org/records/23432244).

### Papers

`Decoupling` has been used for the experiments of the following papers:
- ***Making Tensor Decoupling More Robust and Less Parametric*** (https://arxiv.org/abs/2610.16937)
- ***Warm Starting Neural Dynamics Models From Few Jacobian Samples*** (https://arxiv.org/abs/2611.21465)

### Citing `Decoupling`

```
@software{decoupling2026github,
  author = {Maxime Rochkoulets},
  title = {Decoupling: Fast tensor-based decoupling in {JAX}.},
  url = {http://github.com/mrochk/decoupling},
  version = {0.0.9},
  year = {2026},
}
```

