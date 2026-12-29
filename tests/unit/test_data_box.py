import pytest

from src.data.box import Box, BoxError


def test_parse_and_write_a_row():
    box = Box.parse(" 3 .5 .25 .2 .1 ")
    assert box == Box(3, 0.5, 0.25, 0.2, 0.1)
    assert box.is_valid
    assert Box.parse(box.to_row()) == box


@pytest.mark.parametrize(
    ("row", "category"),
    [
        ("3 .5 .5 .1", "invalid_row_format"),
        ("tea .5 .5 .1 .1", "non_numeric_value"),
        ("3 nan .5 .1 .1", "non_finite_value"),
        ("3.0 .5 .5 .1 .1", "invalid_class_id"),
        ("-1 .5 .5 .1 .1", "invalid_class_id"),
    ],
)
def test_malformed_row_gives_the_reason(row, category):
    with pytest.raises(BoxError) as error:
        Box.parse(row)
    assert error.value.category == category


def test_tolerance_applies_to_the_edges():
    box = Box(0, 0.5, 0.0999999, 0.2, 0.2)
    assert box.is_valid
    assert [category for category, _ in box.problems(0)] == ["box_out_of_bounds"]


def test_clip_only_fixes_tiny_overshoots():
    clipped = Box(0, 0.5, 0.1, 0.2, 0.2001).clip()
    assert clipped is not None
    assert clipped.is_valid
    assert clipped.edges[2] == pytest.approx(0)
    assert Box(0, 0.5, 0.1, 0.2, 0.21).clip() is None


@pytest.mark.parametrize(
    "box",
    [
        Box(0, 1.00001, 0.5, 0.1, 0.1),
        Box(0, 0.5, -0.00001, 0.1, 0.1),
        Box(0, 0.5, 0.5, 1.00001, 0.1),
        Box(0, 0.5, 0.5, 0.1, 0),
    ],
)
def test_clip_refuses_values_outside_the_limits(box):
    assert box.clip() is None
