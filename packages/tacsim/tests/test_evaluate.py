from tacsim.evaluate import wilson


def test_wilson_known_values():
    lo, hi = wilson(8, 10)
    assert abs(lo - 0.490) < 0.002 and abs(hi - 0.943) < 0.002
    assert wilson(0, 5)[0] == 0.0
