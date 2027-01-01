"""The routing rules, including the one that ignores the score entirely.

The second argument of route() is the probability that the part is good.
"""
import numpy as np

from src.gate import NEVER_AUTO, route
from src.metrics.gate_sim import simulate
from src.schemas import CLASSES, DefectClass, Route


def test_a_part_that_is_almost_surely_good_is_auto_accepted():
    assert route(DefectClass.PASS, 0.995) is Route.AUTO_ACCEPT


def test_middle_band_goes_to_review():
    assert route(DefectClass.PASS, 0.70) is Route.REVIEW
    assert route(DefectClass.SCRATCH, 0.30) is Route.REVIEW


def test_a_part_that_is_almost_surely_bad_is_auto_rejected():
    assert route(DefectClass.SCRATCH, 0.01) is Route.AUTO_REJECT


def test_real_probabilities_can_reach_all_three_routes():
    """A regression test for a real bug.

    The gate used to read the top score of seven classes. That is never below
    1/7, so the reject route could not fire, and a certain scratch was accepted.
    """
    good = CLASSES.index(DefectClass.PASS)

    def one(top: DefectClass, p: float) -> Route:
        probs = np.full(len(CLASSES), (1 - p) / (len(CLASSES) - 1))
        probs[CLASSES.index(top)] = p
        return route(CLASSES[int(np.argmax(probs))], float(probs[good]))

    assert one(DefectClass.PASS, 0.995) is Route.AUTO_ACCEPT
    assert one(DefectClass.SCRATCH, 0.995) is Route.AUTO_REJECT
    assert one(DefectClass.SCRATCH, 0.60) is Route.REVIEW


def test_the_sweep_counts_both_kinds_of_mistake():
    got = simulate([0.99, 0.99, 0.01, 0.01, 0.50], [True, False, False, True, True],
                   0.98, 0.02)
    assert got["escaped_errors"] == 1
    assert got["good_parts_rejected"] == 1
    assert got["review_share"] == 0.2


def test_structural_defects_never_auto_accept():
    """The rule an optimisation will quietly remove.

    Someone measuring review volume will notice these are nearly always right at
    0.999 and widening the gate looks like free money. The saving is not the point.
    """
    for cls in NEVER_AUTO:
        assert route(cls, 0.999) is Route.REVIEW
        assert route(cls, 0.001) is Route.REVIEW


def test_every_class_routes_somewhere():
    for cls in DefectClass:
        assert isinstance(route(cls, 0.5), Route)
