"""Fill gaps in a table that mixes measurements and categories.

A k-nearest-neighbours imputer averages numbers. That is right for a pulse and wrong for a
colour coded 1 to 6: the average of "normal pink" (1) and "dark cyanotic" (6) is not
"pale cyanotic" (3.5). ``encode`` therefore gives every category a column of its own, with 1
for the recorded one. The average of such columns over some neighbours is the share of
neighbours in each category, in other words their votes, and ``decode`` takes the winner.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

SEPARATOR = "="


def encode(
    frame: pd.DataFrame, measurements: Sequence[str], findings: Mapping[str, Sequence[str]]
) -> pd.DataFrame:
    """Measurements as they are, then one 0/1 column per category; a gap stays a gap in each.

    The categories come from the documentation and not from the data, so nothing is learnt
    here and the result has the same columns for every subset of the rows.
    """
    columns: dict[str, np.ndarray] = {
        name: frame[name].to_numpy(dtype=float) for name in measurements
    }
    for name, categories in findings.items():
        values = frame[name]
        unknown = set(values.dropna().unique()) - set(categories)
        if unknown:
            raise ValueError(f"{name} has categories that are not listed: {sorted(unknown)}")
        for category in categories:
            votes = (values == category).to_numpy(dtype=float)
            columns[f"{name}{SEPARATOR}{category}"] = np.where(values.isna(), np.nan, votes)
    return pd.DataFrame(columns, index=frame.index)


def decode(
    encoded: pd.DataFrame, measurements: Sequence[str], findings: Mapping[str, Sequence[str]]
) -> pd.DataFrame:
    """The reverse of ``encode``: each finding becomes the category with the most votes."""
    columns: dict[str, Any] = {name: encoded[name].to_numpy(dtype=float) for name in measurements}
    for name, categories in findings.items():
        votes = encoded[[f"{name}{SEPARATOR}{category}" for category in categories]].to_numpy()
        gaps = np.isnan(votes).any(axis=1)
        best = np.nan_to_num(votes, nan=-np.inf).argmax(axis=1)
        winner = np.where(gaps, -1, best).astype(np.int64)
        columns[name] = pd.Categorical.from_codes(winner, categories=pd.Index(list(categories)))
    return pd.DataFrame(columns, index=encoded.index)


def standardiser(measurements: Sequence[str]) -> Any:
    """Scale the measurements to mean 0 and spread 1, and leave the 0/1 columns alone.

    Without it a neighbour would be a horse with a similar pulse and respiratory rate: they
    vary by tens, everything else by ones. Gaps are ignored in the fit and stay gaps.
    """
    return ColumnTransformer(
        [("measurements", StandardScaler(), list(measurements))],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def fill_gaps(
    frame: pd.DataFrame,
    imputer: Any,
    measurements: Sequence[str],
    findings: Mapping[str, Sequence[str]],
    scale: bool = True,
) -> pd.DataFrame:
    """The frame with every gap filled by ``imputer``, in the units and categories it came in."""
    encoded = encode(frame, measurements, findings)
    if scale:
        scaler = standardiser(measurements)
        table = scaler.fit_transform(encoded)
    else:
        table = encoded
    filled = pd.DataFrame(
        np.asarray(imputer.fit_transform(table)), columns=table.columns, index=table.index
    )
    if scale:
        inner = scaler.named_transformers_["measurements"]
        names = list(measurements)
        filled[names] = inner.inverse_transform(filled[names])
    return decode(filled, measurements, findings)


def blocks(columns: Sequence[str]) -> dict[str, list[int]]:
    """Positions of the columns that belong together: one per measurement, all of a finding."""
    found: dict[str, list[int]] = {}
    for position, column in enumerate(columns):
        found.setdefault(column.split(SEPARATOR)[0], []).append(position)
    return found


class ChainedImputer(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Predict every variable from all the others, in rounds (chained equations).

    scikit-learn's ``IterativeImputer`` does this column by column. On 0/1 columns that fails
    silently: the columns of one finding sum to 1, so each is predicted perfectly from its
    siblings, and where a finding is missing its siblings hold nothing but their means. The
    prediction is then the mean again. This class predicts all columns of a finding together,
    from the other variables only.

    ``estimator`` is any regressor that can predict several columns at once. ``X`` is a frame
    from ``encode``, with the measurements standardised.
    """

    def __init__(self, estimator: Any, n_rounds: int = 5) -> None:
        self.estimator = estimator
        self.n_rounds = n_rounds

    def fit(self, X: pd.DataFrame, y: Any = None) -> ChainedImputer:
        self._run(X, fit=True)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None) -> pd.DataFrame:
        return self._run(X, fit=True)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._run(X, fit=False)

    def _run(self, X: pd.DataFrame, fit: bool) -> pd.DataFrame:
        values = X.to_numpy(dtype=float)
        gaps = np.isnan(values)
        members = blocks(list(X.columns))
        if fit:
            recorded = (~gaps).sum(axis=0)
            self.means_ = np.where(gaps, 0.0, values).sum(axis=0) / np.maximum(recorded, 1)
            # The variables with the fewest gaps first: they lean least on the first guess.
            self.order_ = sorted(members, key=lambda name: int(gaps[:, members[name][0]].sum()))
            self.models_: dict[tuple[int, str], Any] = {}
        filled = np.where(gaps, self.means_, values)
        for step in range(self.n_rounds):
            for name in self.order_:
                own = members[name]
                others = np.delete(filled, own, axis=1)
                missing = gaps[:, own[0]]
                if fit and not missing.all():
                    target = values[np.ix_(~missing, own)]
                    model = clone(self.estimator)
                    model.fit(others[~missing], target if len(own) > 1 else target.ravel())
                    self.models_[step, name] = model
                if missing.any() and (step, name) in self.models_:
                    predicted = np.asarray(self.models_[step, name].predict(others[missing]))
                    filled[np.ix_(missing, own)] = predicted.reshape(-1, len(own))
        return pd.DataFrame(filled, columns=X.columns, index=X.index)
