from tt_gdino.levels import spatial_shapes


def test_levels_at_the_two_sizes():
    assert spatial_shapes(480, 640) == [(60, 80), (30, 40), (15, 20), (8, 10)]
    assert spatial_shapes(800, 1066) == [(100, 134), (50, 67), (25, 34), (13, 17)]
