"""The README quotes numbers from results/summary.json, which the notebook writes.

Each expected snippet below is built from the results file, so a rerun of the notebook that
changes a number makes this test fail until the README says the same.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS: dict[str, Any] = json.loads((ROOT / "results" / "summary.json").read_text("utf-8"))

BASELINE, CHAINED, NATIVE = "Mean / most frequent", "Chained regression", "Gaps left in"
KNN_5, KNN_20 = "KNN, k = 5", "KNN, k = 20"
LOGISTIC, FOREST = "Logistic regression", "Random forest"
ERROR, FOUND = "Measurements: error | score", "Findings: recovered | score"
LESS, MORE = "Error reduced, % | gain", "More findings, points | gain"


def signed(value: float, digits: int = 3) -> str:
    text = f"{value:+.{digits}f}"
    return text[1:] if float(text) == 0 else text


def span(row: dict[str, float]) -> str:
    return f"{signed(row['difference'])} ({signed(row['low'])} to {signed(row['high'])})"


def treatment_row(label: str, key: str, bold: bool = False) -> str:
    row = RESULTS["treatments"][key]
    cells = [label, f"{row[FOUND]:.1%}", f"{row[ERROR]:.3f}"]
    return "| " + " | ".join(f"**{cell}**" if bold else cell for cell in cells) + " |"


def prediction_row(name: str) -> str:
    cells = [name]
    for model in (LOGISTIC, FOREST):
        score = RESULTS["prediction"].get(f"{model} | {name}")
        paired = RESULTS["paired_differences"].get(f"{model} | {name}")
        cells += [f"{score['ROC AUC']:.3f}" if score else "", span(paired) if paired else ""]
    return "|" + "|".join(f" {cell} " if cell else " " for cell in cells) + "|"


def snippets() -> list[str]:
    r = RESULTS
    data, ph, missing = r["data"], r["reflux_ph"], r["share_missing"]
    treatments, gains, realistic = r["treatments"], r["recovery_gains"], r["realistic_gains"]
    neighbours, by_k = r["neighbours"], r["neighbour_gains"]
    knn_columns, chained = r["columns"][KNN_20], r["chained_against_knn"]
    prediction, paired = r["prediction"], r["paired_differences"]
    pulse, temperature = r["peripheral_pulse"], r["missingness_and_outcome"]["rectal_temperature"]
    adjusted = temperature["p, adjusted"]
    lived_with = temperature["lived, value recorded"]
    lived_without = temperature["lived, value missing"]
    column_wise = r["iterative_column_by_column"]
    with_imputer = [
        prediction[f"{model} | {name}"]["ROC AUC"]
        for model in (LOGISTIC, FOREST)
        for name in (BASELINE, KNN_5, KNN_20, CHAINED)
    ]
    auc_range = f"between {min(with_imputer):.2f} and {max(with_imputer):.2f} after every imputer"
    flag, low, high = r["gap_indicators"]["difference"]
    raw_error, voted_error = by_k["1"][LESS], gains[KNN_20][LESS]

    return [
        # Header and hero
        f"records of {data['horses_analysed']} horses with colic",
        f"error on hidden measurements by {voted_error:.1f}% and recovers "
        f"{gains[KNN_20][MORE]:.1f} points more hidden findings, chained regression "
        f"{gains[CHAINED][LESS]:.1f}% and {gains[CHAINED][MORE]:.1f} points",
        # In short
        f"{data['share_missing']:.1%} of the examination values are missing, and only "
        f"{data['complete_horses']} of {data['horses_analysed']} horses have a complete record",
        f"it recovers {treatments['KNN, codes averaged'][FOUND]:.0%} of the hidden findings, less "
        f"than always answering the most frequent category ({treatments[BASELINE][FOUND]:.0%}). If "
        f"the neighbours vote, it recovers {treatments['KNN, neighbours vote'][FOUND]:.0%}",
        f"Twenty neighbours reduce the error by {voted_error:.1f}%; a regression model per "
        f"variable gets to {gains[CHAINED][LESS]:.1f}%",
        f"predicted with a ROC AUC {auc_range}",
        # Finding 1
        f"runs from {missing['pulse']:.0%} for the pulse to {missing['reflux_ph']:.0%} for the "
        "reflux pH",
        f"runs from {missing['pulse']:.0%} for the pulse to {missing['reflux_ph']:.0%} for the pH",
        f"recorded for {ph['reflux']['share recorded']:.0%} of the horses with reflux and for "
        f"{ph['no reflux']['share recorded']:.0%} of those without. Of its "
        f"{sum(row['pH missing'] for row in ph.values()):.0f} gaps, "
        f"{ph['no reflux']['pH missing']:.0f} belong to horses that had no reflux",
        # Finding 2
        f"rectal temperature, {lived_with:.0%} against {lived_without:.0%}, with an adjusted "
        f"p-value of {adjusted:.2f}",
        f"rectal temperature {lived_without:.0%} lived, of the others {lived_with:.0%}",
        f"(adjusted p = {adjusted:.2f} for the temperature)",
        f"ROC AUC of {r['only_the_gaps'][0]:.2f}, where guessing gives 0.50 (permutation test: "
        f"p = {r['gap_pattern']['p']:.2f})",
        f"(difference {signed(flag)}, 95% interval {signed(low)} to {signed(high)})",
        # Finding 3
        f'{pulse["filled_in"]["KNN, codes averaged"]["increased"]:.0%} of the gaps with "increased"'
        f", a finding of {pulse['filled_in']['recorded']['increased']:.0%} of the horses",
        f"from {treatments['Mean of the codes'][FOUND]:.0%} for the mean of the codes to "
        f"{treatments['KNN, neighbours vote'][FOUND]:.0%} for KNN with votes",
        f"into {pulse['filled_in']['KNN, codes averaged']['increased']:.0%} of the gaps, although "
        f"only {pulse['recorded_as_increased']} of {pulse['recorded']} horses have it",
        treatment_row("Mean / most frequent category", BASELINE),
        treatment_row("KNN, codes averaged", "KNN, codes averaged"),
        treatment_row(
            "KNN, codes sorted into clinical order, averaged",
            "KNN, codes in clinical order averaged",
        ),
        treatment_row("KNN, votes, measurements not scaled", "KNN, votes, measurements not scaled"),
        treatment_row("KNN, votes, measurements scaled", "KNN, neighbours vote", bold=True),
        # Finding 4
        f"from 100% to {neighbours['80']['Measurements: spread kept']:.0%} of the true spread",
        f"its error on measurements is {-raw_error:.0f}% larger",
        f"vary only {neighbours['20']['Measurements: spread kept']:.0%} as much",
        # Finding 5
        f"falls by {knn_columns['pulse']['gain']:.0f}% for the pulse and by "
        f"{knn_columns['packed_cell_volume']['gain']:.0f}% for the packed cell volume, and "
        f"{knn_columns['peripheral_pulse']['gain']:.0f} points more",
        f"as many findings as KNN ({signed(chained[MORE], 1)} points, interval "
        f"{signed(chained['More findings, points | low'], 1)} to "
        f"{signed(chained['More findings, points | high'], 1)})",
        f"(by {chained[LESS]:.1f}%, interval {chained['Error reduced, % | low']:.1f}% to "
        f"{chained['Error reduced, % | high']:.1f}%)",
        f"({column_wise['IterativeImputer, column by column'][FOUND]:.1%} against "
        f"{column_wise['The same two rounds: ' + BASELINE][FOUND]:.1%})",
        # Finding 6
        *[prediction_row(name) for name in (BASELINE, KNN_5, KNN_20, CHAINED, NATIVE)],
        auc_range,
        f"the same forest with the gaps left in at "
        f"{prediction[f'{FOREST} | {NATIVE}']['ROC AUC']:.2f}, gradient boosting at "
        f"{prediction[f'Gradient boosting | {NATIVE}']['ROC AUC']:.2f}, only the gaps at "
        f"{r['only_the_gaps'][0]:.2f}",
        f"right for {prediction[f'{LOGISTIC} | {KNN_20}']['Accuracy']:.1%} of the horses, against "
        f"{data['share_lived']:.1%} for always answering",
        # Method, limits
        f"documented codes<br/>{data['horses_analysed']} horses",
        f"{data['horses_with_two_records']} horses have two records, "
        f"{data['pairs_with_the_same_examination']} of them",
        f"g/dl for {data['protein_recorded'] - data['protein_in_grams_per_litre']} horses and in "
        f"g/l for {data['protein_in_grams_per_litre']}",
        f"a mean of {data['protein_raw_mean']:.1f}, a value between {data['protein_low_max']:.0f} "
        f"and {data['protein_high_min']:.0f}",
        f"the ROC AUC would rise by {r['known_in_retrospect']['difference'][0]:.3f}",
        f"(KNN: {realistic[KNN_20][LESS]:.1f}% and {realistic[KNN_20][MORE]:.1f} points; chained "
        f"regression: {realistic[CHAINED][LESS]:.1f}% and {realistic[CHAINED][MORE]:.1f} points)",
        f"up to about {paired[f'{LOGISTIC} | {KNN_20}']['high']:.3f} in ROC AUC",
        f"for the random forest, {paired[f'{FOREST} | {KNN_20}']['high']:.3f}",
    ]


@pytest.mark.parametrize("snippet", snippets())
def test_the_readme_quotes_the_results_of_the_notebook(snippet: str) -> None:
    assert snippet in README


def test_no_imputer_changes_the_prediction_measurably() -> None:
    # The README says "every interval contains zero", for the ROC AUC and for the accuracy.
    for table in (RESULTS["paired_differences"], RESULTS["paired_accuracy"]):
        assert all(row["low"] < 0 < row["high"] for row in table.values())


def test_the_statements_on_recovery_hold() -> None:
    by_k = RESULTS["neighbour_gains"]
    # "Five neighbours match the mean": the interval contains zero. "Twenty reduce the error."
    assert by_k["5"]["Error reduced, % | low"] < 0 < by_k["5"]["Error reduced, % | high"]
    assert by_k["20"]["Error reduced, % | low"] > 0
    assert all(by_k[k]["Error reduced, % | high"] < 0 for k in ("1", "2", "3"))
    # "Averaged codes recover less than always answering the most frequent category."
    assert RESULTS["treatment_gains"]["KNN, codes averaged"]["More findings, points | high"] < 0
    # "No method beats the mean" for two columns.
    for method in RESULTS["columns"].values():
        assert method["reflux_ph"]["gain"] < 0 and method["abdominal_fluid_protein"]["gain"] < 0


def test_no_gap_is_significant_after_the_adjustment() -> None:
    assert all(row["p, adjusted"] > 0.05 for row in RESULTS["missingness_and_outcome"].values())
