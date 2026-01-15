
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, List, Tuple, Optional
import math
import random

Vector = List[float]
Bounds = List[Tuple[float, float]]
ObjectiveFn = Callable[[Vector], float]


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def random_vector(bounds: Bounds, rng: random.Random) -> Vector:
    return [rng.uniform(lo, hi) for lo, hi in bounds]


def fitness_from_objective(obj: float) -> float:
    """
    Standard ABC fitness for minimization.
    Higher fitness = better solution.
    Common choice:
      fit = 1 / (1 + obj)  if obj >= 0
      fit = 1 + abs(obj)   if obj < 0 (rare in many benchmarks)
    """
    if obj >= 0:
        return 1.0 / (1.0 + obj)
    return 1.0 + abs(obj)


@dataclass
class ABCResult:
    best_position: Vector
    best_objective: float
    history_best: List[float]


def abc_optimize(
    objective: ObjectiveFn,
    bounds: Bounds,
    colony_size: int = 40,
    limit: int = 100,
    max_cycles: int = 2000,
    seed: Optional[int] = 42,
) -> ABCResult:
    """
    Artificial Bee Colony optimizer (continuous, minimization).

    Args:
        objective: function f(x) to minimize
        bounds: [(lo, hi), ...] for each dimension
        colony_size: total bees (commonly even); number of food sources SN = colony_size/2
        limit: abandonment limit (trial count threshold)
        max_cycles: number of iterations
        seed: RNG seed for reproducibility

    Returns:
        ABCResult with best solution and best objective history.
    """
    if colony_size < 4 or colony_size % 2 != 0:
        raise ValueError("colony_size should be an even number >= 4.")

    rng = random.Random(seed)
    dim = len(bounds)
    SN = colony_size // 2  # number of food sources = employed bees = onlookers

    # --- Initialize food sources ---
    sources: List[Vector] = [random_vector(bounds, rng) for _ in range(SN)]
    objs: List[float] = [objective(x) for x in sources]
    fits: List[float] = [fitness_from_objective(o) for o in objs]
    trials: List[int] = [0 for _ in range(SN)]

    best_idx = min(range(SN), key=lambda i: objs[i])
    best_pos = sources[best_idx][:]
    best_obj = objs[best_idx]
    history_best: List[float] = [best_obj]

    def neighbor(i: int) -> Vector:
        """Generate neighbor solution for source i using standard ABC equation."""
        # Choose k != i
        k = i
        while k == i:
            k = rng.randrange(SN)

        j = rng.randrange(dim)  # pick a dimension to change
        phi = rng.uniform(-1.0, 1.0)

        v = sources[i][:]
        vj = sources[i][j] + phi * (sources[i][j] - sources[k][j])
        lo, hi = bounds[j]
        v[j] = clamp(vj, lo, hi)
        return v

    def greedy_replace(i: int, candidate: Vector) -> None:
        nonlocal best_pos, best_obj
        cand_obj = objective(candidate)
        if cand_obj < objs[i]:
            sources[i] = candidate
            objs[i] = cand_obj
            fits[i] = fitness_from_objective(cand_obj)
            trials[i] = 0
        else:
            trials[i] += 1

        # Update global best
        if objs[i] < best_obj:
            best_obj = objs[i]
            best_pos = sources[i][:]

    for _cycle in range(max_cycles):
        # --- Employed bee phase ---
        for i in range(SN):
            v = neighbor(i)
            greedy_replace(i, v)

        # --- Onlooker bee phase ---
        # Compute probabilities proportional to fitness
        fit_sum = sum(fits)
        if fit_sum == 0.0:
            probs = [1.0 / SN] * SN
        else:
            probs = [f / fit_sum for f in fits]

        # Roulette-wheel selection SN times
        for _ in range(SN):
            r = rng.random()
            cumulative = 0.0
            chosen = 0
            for i, p in enumerate(probs):
                cumulative += p
                if r <= cumulative:
                    chosen = i
                    break
            v = neighbor(chosen)
            greedy_replace(chosen, v)

        # --- Scout bee phase ---
        for i in range(SN):
            if trials[i] >= limit:
                sources[i] = random_vector(bounds, rng)
                objs[i] = objective(sources[i])
                fits[i] = fitness_from_objective(objs[i])
                trials[i] = 0
                if objs[i] < best_obj:
                    best_obj = objs[i]
                    best_pos = sources[i][:]

        history_best.append(best_obj)

    return ABCResult(best_position=best_pos, best_objective=best_obj, history_best=history_best)


# ------------------ DEMO ------------------
def sphere(x: Vector) -> float:
    return sum(v * v for v in x)


if __name__ == "__main__":
    # Example: minimize Sphere in 10D within [-5, 5]^10
    D = 10
    bounds = [(-5.0, 5.0) for _ in range(D)]

    res = abc_optimize(
        objective=sphere,
        bounds=bounds,
        colony_size=40,
        limit=80,
        max_cycles=1000,
        seed=7,
    )

    print("Best objective:", res.best_objective)
    print("Best position (first 5 dims):", res.best_position[:5])