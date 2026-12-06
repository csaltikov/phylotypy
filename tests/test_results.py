import pandas as pd
import pytest

from phylotypy import results

CLASSIFIED = pd.DataFrame({
    "id": ["a", "b"],
    "classification": [
        "Bacteria(100);Bacillota(100);Bacilli(100);Lactobacillales(100);Streptococcaceae(99);Streptococcus(97)",
        "Bacteria(100);Bacteroidota(100);Bacteroidia(100);Bacteroidales(100);Bacteroidaceae(100);Bacteroidaceae_unclassified(100)",
    ],
})


def test_summarize_predictions_formats():
    out = results.summarize_predictions(CLASSIFIED)
    assert out.loc[0, "Genus"] == "Streptococcus"
    assert out.loc[0, "observed"] == "Bacteria;Bacillota;Bacilli;Lactobacillales;Streptococcaceae;Streptococcus"
    assert out.loc[1, "lineage"] == ("k__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Bacteroidales;"
                                     "f__Bacteroidaceae;g__Bacteroidaceae_unclassified")
    assert "Species" not in out.columns
    assert "Genus" not in CLASSIFIED.columns  # input left untouched


def test_summarize_predictions_accepts_a_dict():
    out = results.summarize_predictions(CLASSIFIED.to_dict("list"))
    assert out["Genus"].tolist() == ["Streptococcus", "Bacteroidaceae_unclassified"]


def test_summarize_predictions_warns_on_mismatched_n_levels():
    with pytest.warns(UserWarning, match="n_levels=7"):
        out = results.summarize_predictions(CLASSIFIED, n_levels=7)
    assert "Species" not in out.columns
