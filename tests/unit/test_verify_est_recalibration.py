"""A cell's est_s is recalibrated from its stored wall times: ceil(1.25 x median), floor 1 s, fewer than 3 runs keep the value."""

from yunshu_verify import jobest


def test_new_est_is_ceil_of_1_25_times_the_median():
    out = jobest.recalibrate({"c": 99.0}, {"c": [10.0, 12.0, 14.0]})
    assert out == {"c": 15.0}  # median 12 x 1.25 = 15.0 exactly
    out = jobest.recalibrate({"c": 99.0}, {"c": [10.0, 11.0, 14.0]})
    assert out == {"c": 14.0}  # median 11 x 1.25 = 13.75, ceil 14


def test_even_count_median_is_the_mean_of_the_middle_pair():
    out = jobest.recalibrate({"c": 1.0}, {"c": [10.0, 20.0, 30.0, 40.0]})
    assert out == {
        "c": 32.0
    }  # median 25 x 1.25 = 31.25, ceil 32; not 1.25 x 20 or 1.25 x 30


def test_the_floor_is_one_second():
    assert jobest.recalibrate({"c": 9.0}, {"c": [0.0, 0.0, 0.0]}) == {
        "c": 1.0
    }  # ceil(0) = 0, floor 1
    assert jobest.recalibrate({"c": 9.0}, {"c": [0.1, 0.2, 0.1]}) == {"c": 1.0}


def test_fewer_than_three_stored_runs_keep_the_value():
    assert jobest.recalibrate({"c": 7.5}, {"c": [100.0, 100.0]}) == {"c": 7.5}
    assert jobest.recalibrate({"c": 7.5}, {}) == {"c": 7.5}


def test_an_outlier_does_not_move_the_median():
    out = jobest.recalibrate({"c": 1.0}, {"c": [10.0, 10.0, 1000.0]})
    assert out == {"c": 13.0}  # median 10, not the mean 340


def test_each_cell_is_recalibrated_on_its_own():
    out = jobest.recalibrate(
        {"a": 1.0, "b": 2.0, "c": 3.0},
        {"a": [4.0, 4.0, 4.0], "b": [8.0], "c": [20.0, 20.0, 20.0]},
    )
    assert out == {"a": 5.0, "b": 2.0, "c": 25.0}
