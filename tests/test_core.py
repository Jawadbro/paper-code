import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "analysis"))
from vrag.core import Det, gate
from stats import holm, mcnemar

def test_gate():
    assert gate([], .6, .1)[0] is None
    assert gate([Det("a", .5)], .6, .1)[0] is None
    assert gate([Det("a", .8), Det("b", .75)], .6, .1)[0] is None
    assert gate([Det("a", .8), Det("a", .79)], .6, .1)[0] == "a"

def test_stats():
    assert mcnemar(0, 0) == 1 and mcnemar(10, 0) < .01
    assert holm([.01, .04, .03]) == [.03, .06, .06]
