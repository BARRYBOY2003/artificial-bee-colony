# Artificial Bee Colony (ABC)

A from-scratch Python implementation of the **Artificial Bee Colony** algorithm (Karaboga) for continuous minimisation. Evolutionary Computation course project, ENIS (01/2026).

## How it works

The colony keeps `SN = colony_size / 2` food sources (candidate solutions):

1. **Employed bees** move each source toward a random neighbour and keep the better one (greedy replacement).
2. **Onlooker bees** pick sources with probability proportional to fitness, `fit = 1 / (1 + f(x))`, and search around them.
3. **Scout bees** abandon a source after `limit` failed trials and re-seed it at random.

The best solution and its history across iterations are returned in an `ABCResult`.

## Usage

`abc` is also the name of a Python standard-library module, so copy the file as `abc_algo.py` before importing it:

```python
from abc_algo import abc_optimize, sphere

res = abc_optimize(objective=sphere, bounds=[(-5.0, 5.0)] * 10,
                   colony_size=40, limit=80, max_cycles=1000, seed=7)
print(res.best_objective, res.best_position)
```

Or run the built-in demo on the Sphere function:

```bash
python abc.py
```

Pure Python, no dependencies. Seeded `random.Random` for reproducible runs.
