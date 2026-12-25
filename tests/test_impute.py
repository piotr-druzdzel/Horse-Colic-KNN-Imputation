from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from horse_colic import ChainedImputer, decode, encode, fill_gaps
from horse_colic.impute import blocks

MEASURED = ["pulse", "respiration"]
FOUND = {"colour": ["pink", "pale", "red"]}


def table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pulse": [40.0, 42.0, np.nan, 100.0, 102.0, 98.0],
            "respiration": [10.0, 12.0, 11.0, 50.0, np.nan, 52.0],
            "colour": pd.Categorical(
                ["pink", "pink", "pink", "red", "red", None], categories=FOUND["colour"]
            ),
        }
    )


def test_a_gap_stays_a_gap_in_every_column_of_its_finding() -> None:
    encoded = encode(table(), MEASURED, FOUND)

    assert list(encoded.columns) == [*MEASURED, "colour=pink", "colour=pale", "colour=red"]
    assert list(encoded.loc[0]) == [40, 10, 1, 0, 0]
    assert encoded.loc[5, ["colour=pink", "colour=pale", "colour=red"]].isna().all()


def test_decoding_reverses_encoding_gaps_included() -> None:
    frame = table()

    pd.testing.assert_frame_equal(decode(encode(frame, MEASURED, FOUND), MEASURED, FOUND), frame)


def test_an_unlisted_category_is_refused() -> None:
    with pytest.raises(ValueError, match="colour has categories that are not listed"):
        encode(table(), MEASURED, {"colour": ["pink", "pale"]})


def test_the_mean_of_the_encoded_columns_is_the_most_frequent_category() -> None:
    filled = fill_gaps(table(), SimpleImputer(), MEASURED, FOUND)

    assert filled.loc[5, "colour"] == "pink"
    assert filled.loc[2, "pulse"] == pytest.approx(np.mean([40, 42, 100, 102, 98]))


def test_the_neighbours_vote_on_a_category_and_average_a_measurement() -> None:
    filled = fill_gaps(table(), KNNImputer(n_neighbors=2), MEASURED, FOUND)

    assert filled.loc[5, "colour"] == "red"  # the neighbours are the two fast pulses
    assert filled.loc[2, "pulse"] == pytest.approx(41)
    assert filled.loc[4, "respiration"] == pytest.approx(51)
    known = table().notna()
    assert filled.where(known).equals(table().where(known))  # known values are untouched


def test_blocks_groups_the_columns_of_a_finding() -> None:
    columns = list(encode(table(), MEASURED, FOUND).columns)

    assert blocks(columns) == {"pulse": [0], "respiration": [1], "colour": [2, 3, 4]}


def linked(rows: int = 300) -> pd.DataFrame:
    # The colour follows from the pulse, and the respiration is a multiple of it.
    rng = np.random.default_rng(0)
    pulse = rng.uniform(30, 120, size=rows)
    colour = np.select([pulse < 60, pulse < 90], ["pink", "pale"], "red")
    return pd.DataFrame(
        {
            "pulse": pulse,
            "respiration": pulse / 3,
            "colour": pd.Categorical(colour, categories=FOUND["colour"]),
        }
    )


def test_the_chained_imputer_learns_a_finding_from_the_other_variables() -> None:
    truth = linked()
    holes = truth.copy()
    holes.loc[:29, "colour"] = np.nan
    holes.loc[30:59, "respiration"] = np.nan

    filled = fill_gaps(holes, ChainedImputer(KNeighborsRegressor()), MEASURED, FOUND)

    # Predicted from its own 0/1 columns, the colour would always be the most frequent one.
    right = filled["colour"].astype(str)[:30] == truth["colour"].astype(str)[:30]
    assert filled["colour"][:30].nunique() == 3
    assert right.mean() > 0.9
    np.testing.assert_allclose(filled["respiration"][30:60], truth["respiration"][30:60], rtol=0.05)
    assert filled.notna().all().all()


def test_the_chained_imputer_fills_new_rows_with_what_it_has_learnt() -> None:
    encoded = encode(linked(), MEASURED, FOUND)
    train, new = encoded[:200].copy(), encoded[200:].copy()
    train.loc[:19, "respiration"] = np.nan
    new["respiration"] = np.nan
    imputer = ChainedImputer(Ridge(alpha=0.1))

    first = imputer.fit_transform(train)
    again = imputer.transform(train)
    filled = imputer.transform(new)

    pd.testing.assert_frame_equal(first, again)
    np.testing.assert_allclose(filled["respiration"], encoded["respiration"][200:], rtol=0.1)
    assert new["respiration"].isna().all()  # the input is left as it was


def test_a_variable_complete_in_training_can_still_be_filled_later() -> None:
    encoded = encode(linked(), MEASURED, FOUND)
    new = encoded[200:].copy()
    new["pulse"] = np.nan

    filled = ChainedImputer(Ridge(alpha=0.1)).fit(encoded[:200]).transform(new)

    np.testing.assert_allclose(filled["pulse"], encoded["pulse"][200:], rtol=0.1)
