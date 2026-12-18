import pytest

from marlin.ais.geo import haversine_distance_m


def test_zero_distance_for_same_point():
    assert haversine_distance_m(10.0, 20.0, 10.0, 20.0) == pytest.approx(0.0, abs=1e-6)


def test_one_degree_longitude_at_equator_is_about_111km():
    distance = haversine_distance_m(0.0, 0.0, 0.0, 1.0)
    assert distance == pytest.approx(111_195.0, rel=0.01)


def test_one_degree_latitude_is_about_111km():
    distance = haversine_distance_m(0.0, 0.0, 1.0, 0.0)
    assert distance == pytest.approx(111_195.0, rel=0.01)


def test_distance_is_symmetric():
    a = haversine_distance_m(10.0, 20.0, 15.0, 25.0)
    b = haversine_distance_m(15.0, 25.0, 10.0, 20.0)
    assert a == pytest.approx(b)
