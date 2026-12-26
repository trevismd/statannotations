import matplotlib.pyplot as plt
import pandas as pd
import pytest

from statannotations.Annotator import Annotator

DATA = pd.DataFrame({
    "x": list("abc") * 10,
    "y": [value for i in range(10) for value in (i, i + 6, i + 12.5)],
})
PAIRS = [("a", "b"), ("b", "c")]


def _annotator(**kwargs):
    plt.close("all")
    annotator = Annotator(plt.gca(), PAIRS, data=DATA, x="x", y="y")
    annotator.configure(verbose=0, **kwargs)
    return annotator


def test_set_pvalues_bonferroni_uses_num_comparisons():
    annotator = _annotator(comparisons_correction="bonferroni")

    annotator.set_pvalues([0.001, 0.01], num_comparisons=20)

    results = [annotation.data for annotation in annotator.annotations]
    assert [result.pvalue for result in results] == pytest.approx([0.02, 0.2])
    assert [result.is_significant for result in results] == [True, False]


@pytest.mark.parametrize("correction", ["holm", "BH", "BY"])
def test_type1_corrections_use_num_comparisons(correction):
    annotator = _annotator(comparisons_correction=correction)

    annotator.set_pvalues([0.0001, 0.01], num_comparisons=20)
    set_results = [a.data.is_significant for a in annotator.annotations]

    annotator = _annotator(comparisons_correction=correction,
                           test="t-test_ind")
    annotator.apply_test()
    raw = [a.data.pvalue for a in annotator.annotations]
    # enough comparisons that the weaker result can no longer be significant
    assert all(a.data.is_significant for a in annotator.annotations)
    annotator.apply_test(num_comparisons=int(1 / max(raw)) * 10)
    test_results = [a.data.is_significant for a in annotator.annotations]

    assert set_results == [True, False]
    assert not all(test_results)


@pytest.mark.parametrize("correction", ["holm", "BH", "BY"])
def test_type1_corrections_with_fewer_comparisons_than_pairs(correction):
    annotator = _annotator(comparisons_correction=correction)
    with pytest.warns(UserWarning, match="Manually-specified"):
        annotator.set_pvalues([0.04, 0.06], num_comparisons=1)
    assert [a.data.is_significant for a in annotator.annotations] == [False, False]

    annotator = _annotator(comparisons_correction=correction,
                           test="t-test_ind")
    annotator.apply_test()
    expected = [a.data.is_significant for a in annotator.annotations]
    annotator.apply_test(num_comparisons=1)
    assert [a.data.is_significant for a in annotator.annotations] == expected
