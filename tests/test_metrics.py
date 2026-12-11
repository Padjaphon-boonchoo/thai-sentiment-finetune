from thai_sentiment.metrics import flat, score


def test_perfect_score():
    m = score([0, 1, 2, 3], [0, 1, 2, 3])
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["confusion_matrix"][3][3] == 1


def test_missing_class_counts_as_zero_f1():
    # class 3 ("q") never predicted: macro-F1 must drop, not ignore it
    m = score([0, 1, 2, 3], [0, 1, 2, 2])
    assert m["per_class"]["q"]["f1"] == 0.0
    assert m["macro_f1"] < m["accuracy"]


def test_flat_has_prefixed_scalars():
    out = flat(score([0, 1], [0, 1]), "test_")
    assert set(out) == {"test_accuracy", "test_macro_f1", "test_f1_pos", "test_f1_neu", "test_f1_neg", "test_f1_q"}
