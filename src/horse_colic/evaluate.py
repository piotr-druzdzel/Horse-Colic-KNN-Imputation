"""Judge imputers: hide values that are known, fill them in, compare; with honest intervals."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats


def hide_in_turn(known: np.ndarray, n_folds: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """Masks that hide every known value exactly once, a random 1/``n_folds`` at a time."""
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    cells = rng.permutation(np.argwhere(known))
    for fold in range(n_folds):
        mask = np.zeros(known.shape, dtype=bool)
        rows, columns = cells[fold::n_folds].T
        mask[rows, columns] = True
        yield mask


def borrow_gaps(known: np.ndarray, n_folds: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """Masks that give 1/``n_folds`` of the rows the gaps of another random row, on top of theirs.

    Real gaps come in groups: a horse without one finding often lacks the related ones too,
    so there is less left to fill it in from than when single values are hidden at random.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    order = rng.permutation(len(known))
    for fold in range(n_folds):
        rows = order[fold::n_folds]
        donors = rng.choice(len(known), size=len(rows))
        mask = np.zeros(known.shape, dtype=bool)
        mask[rows] = known[rows] & ~known[donors]
        yield mask


def recover(
    frame: pd.DataFrame,
    fill: Callable[[pd.DataFrame], pd.DataFrame],
    masks: Iterable[np.ndarray],
) -> pd.DataFrame:
    """What ``fill`` puts in place of each value while that value is hidden.

    For every mask the marked values are removed, ``fill`` completes the table, and its
    guesses are collected. Values that no mask hides are missing in the result.
    """
    guesses = {name: np.full(len(frame), None, dtype=object) for name in frame.columns}
    for mask in masks:
        filled = fill(frame.mask(mask))
        for position, name in enumerate(frame.columns):
            rows = mask[:, position]
            guesses[name][rows] = filled[name].to_numpy(dtype=object)[rows]
    return pd.DataFrame(guesses, index=frame.index)


def recovery_errors(
    truth: pd.DataFrame, recovered: pd.DataFrame, measurements: Sequence[str]
) -> pd.DataFrame:
    """The error of each guess: squared, in standard deviations, or 0 = right and 1 = wrong.

    Measurements get the squared difference in units of the column's standard deviation, so
    that always answering the mean scores about 1. Findings get 1 for the wrong category.
    """
    errors = {}
    for name in truth.columns:
        hidden = recovered[name].notna()
        if name in measurements:
            gap = recovered[name].astype(float) - truth[name]
            errors[name] = (gap / truth[name].std()) ** 2
        else:
            wrong = recovered[name].astype(object) != truth[name].astype(object)
            errors[name] = wrong.astype(float).where(hidden)
    return pd.DataFrame(errors)


def bootstrap_weights(n_rows: int, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """How often each row is drawn in each bootstrap sample (samples x rows)."""
    return rng.multinomial(n_rows, np.full(n_rows, 1 / n_rows), size=n_samples)


def pooled(rounds: Sequence[pd.DataFrame], weights: np.ndarray | None = None) -> pd.DataFrame:
    """Mean error per column over all rounds; with ``weights``, one row per bootstrap sample.

    The bootstrap draws whole rows, because the values of one horse are not independent.
    """
    stack = np.stack([errors.to_numpy(dtype=float) for errors in rounds])
    total, count = np.nansum(stack, axis=0), (~np.isnan(stack)).sum(axis=0)
    if weights is None:
        weights = np.ones((1, len(total)))
    return pd.DataFrame((weights @ total) / (weights @ count), columns=rounds[0].columns)


def interval(samples: ArrayLike, confidence: float = 0.95) -> tuple[float, float]:
    """The central ``confidence`` share of the bootstrap samples."""
    tail = (1 - confidence) / 2
    low, high = np.quantile(np.asarray(samples, dtype=float), [tail, 1 - tail])
    return float(low), float(high)


def corrected_interval(
    differences: ArrayLike, test_share: float, confidence: float = 0.95
) -> tuple[float, float, float]:
    """Mean and confidence interval of paired differences from repeated cross-validation.

    The folds of repeated cross-validation share most of their training data, so the plain
    standard error is far too small. This is the correction of Nadeau and Bengio (2003): the
    variance is multiplied by 1/n + test/train instead of 1/n. ``test_share`` is the share of
    the data in each test fold, 0.2 for five folds.
    """
    values = np.asarray(differences, dtype=float)
    if len(values) < 2 or not 0 < test_share < 1:
        raise ValueError("need at least two differences and a test share between 0 and 1")
    error = np.sqrt((1 / len(values) + test_share / (1 - test_share)) * values.var(ddof=1))
    half = float(stats.t.ppf(0.5 + confidence / 2, len(values) - 1) * error)
    mean = float(values.mean())
    return mean, mean - half, mean + half


def holm(p_values: ArrayLike) -> np.ndarray:
    """P-values adjusted for the number of tests (Holm's step-down method), in the same order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(stepped, 1.0)
    return adjusted
