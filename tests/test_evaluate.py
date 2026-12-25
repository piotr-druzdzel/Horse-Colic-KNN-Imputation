from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from horse_colic import (
    bootstrap_weights,
    borrow_gaps,
    corrected_interval,
    hide_in_turn,
    holm,
    interval,
    pooled,
    recover,
    recovery_errors,
)

KNOWN = np.random.default_rng(0).uniform(size=(40, 6)) < 0.7


def test_every_known_value_is_hidden_exactly_once() -> None:
    masks = list(hide_in_turn(KNOWN, 10, np.random.default_rng(1)))

    assert len(masks) == 10
    np.testing.assert_array_equal(np.sum(masks, axis=0), KNOWN.astype(int))
    sizes = [int(mask.sum()) for mask in masks]
    assert max(sizes) - min(sizes) <= 1


def test_borrowed_gaps_hide_only_known_values_and_each_row_at_most_once() -> None:
    masks = list(borrow_gaps(KNOWN, 5, np.random.default_rng(1)))

    assert not any((mask & ~KNOWN).any() for mask in masks)
    assert np.sum([mask.any(axis=1) for mask in masks], axis=0).max() == 1
    patterns = {tuple(row) for row in ~KNOWN}
    for mask in masks:
        for row in np.flatnonzero(mask.any(axis=1)):
            # Own gaps plus hidden values cover the complete gap pattern of some other row.
            gaps = ~KNOWN[row] | mask[row]
            assert any(all(gaps[np.array(pattern)]) for pattern in patterns)


@pytest.mark.parametrize("scheme", [hide_in_turn, borrow_gaps])
def test_a_single_fold_is_refused(scheme: object) -> None:
    assert callable(scheme)
    with pytest.raises(ValueError, match="n_folds"):
        next(scheme(KNOWN, 1, np.random.default_rng(0)))


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"pulse": [40.0, 60.0, 80.0, np.nan], "colour": ["red", "red", "pale", None]}
    )


def test_recover_collects_the_guess_made_while_a_value_was_hidden() -> None:
    seen = []

    def fill(holes: pd.DataFrame) -> pd.DataFrame:
        seen.append(int(holes.isna().sum().sum()))
        return holes.assign(
            pulse=holes["pulse"].fillna(holes["pulse"].mean()), colour=holes["colour"].fillna("red")
        )

    known = frame().notna().to_numpy()
    masks = [np.zeros_like(known), np.zeros_like(known)]
    masks[0][0, 0] = masks[0][2, 1] = True
    masks[1][1, 0] = True

    guesses = recover(frame(), fill, masks)

    assert seen == [4, 3]  # two gaps of its own, plus the hidden values
    assert guesses.loc[0, "pulse"] == 70  # the mean of the others, not of all
    assert guesses.loc[1, "pulse"] == 60
    assert guesses.loc[2, "colour"] == "red"
    assert int(guesses.notna().sum().sum()) == 3  # nothing else was hidden


def test_errors_are_squared_in_standard_deviations_or_right_and_wrong() -> None:
    guesses = pd.DataFrame(
        {"pulse": [60.0, None, 80.0, None], "colour": ["red", "pale", None, None]}
    )

    errors = recovery_errors(frame(), guesses, measurements=["pulse"])

    assert errors["pulse"].tolist()[0] == pytest.approx(1.0)  # 20 beats, and the sd is 20
    assert errors["pulse"].tolist()[2] == 0
    assert errors["colour"].tolist()[:2] == [0, 1]
    assert errors.isna().to_numpy().tolist() == [
        [False, False],
        [True, False],
        [False, True],
        [True, True],
    ]


def test_pooled_averages_over_rounds_and_weights_whole_rows() -> None:
    rounds = [
        pd.DataFrame({"a": [1.0, np.nan], "b": [0.0, 1.0]}),
        pd.DataFrame({"a": [3.0, 5.0], "b": [np.nan, 1.0]}),
    ]

    assert list(pooled(rounds).loc[0]) == pytest.approx([3.0, 2 / 3])
    weighted = pooled(rounds, np.array([[2, 0], [0, 2]]))
    assert weighted["a"].tolist() == pytest.approx([2.0, 5.0])
    assert weighted["b"].tolist() == pytest.approx([0.0, 1.0])


def test_bootstrap_weights_draw_as_many_rows_as_there_are() -> None:
    weights = bootstrap_weights(50, 200, np.random.default_rng(0))

    assert weights.shape == (200, 50)
    assert (weights.sum(axis=1) == 50).all()
    assert weights.mean() == pytest.approx(1.0)


def test_interval_is_the_central_share() -> None:
    assert interval(np.arange(101), confidence=0.9) == pytest.approx((5.0, 95.0))


def test_the_corrected_interval_is_much_wider_than_the_naive_one() -> None:
    differences = np.random.default_rng(0).normal(0.01, 0.02, size=50)

    mean, low, high = corrected_interval(differences, test_share=0.2)

    naive = 1.96 * differences.std(ddof=1) / np.sqrt(50)
    assert mean == pytest.approx(differences.mean())
    assert high - mean == pytest.approx(mean - low)
    assert (high - low) / 2 > 3 * naive


@pytest.mark.parametrize(("differences", "share"), [([0.1], 0.2), ([0.1, 0.2], 1.0)])
def test_impossible_inputs_are_refused(differences: list[float], share: float) -> None:
    with pytest.raises(ValueError, match="at least two"):
        corrected_interval(differences, share)


def test_holm_multiplies_the_smallest_p_value_by_the_number_of_tests() -> None:
    assert holm([0.04, 0.01, 0.5]).tolist() == pytest.approx([0.08, 0.03, 0.5])
    assert holm([0.02, 0.021, 0.9]).tolist() == pytest.approx([0.06, 0.06, 0.9])
