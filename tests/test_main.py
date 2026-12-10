"""Tests for the robot-arm IMU analysis."""

import pandas as pd
import pytest

import main


def test_magnitude_is_the_length_of_each_reading():
    readings = pd.DataFrame({"x": [3, 0], "y": [4, 0], "z": [0, 0]})
    assert list(main.magnitude(readings)) == [5.0, 0.0]


def test_remove_offset_centres_bmi_on_adxl():
    a = pd.DataFrame({"x": [1.0, 1.0, 1.0]})
    b = pd.DataFrame({"x": [2.0, 3.0, 4.0]})
    fixed = main.remove_offset(a, b)
    assert fixed["x"].mean() == pytest.approx(a["x"].mean())


def test_smoothed_accels_renames_axes():
    df = pd.DataFrame(
        {column: range(20) for column in main.ADXL_COLS + main.BMI_COLS}
    )
    a, b = main.smoothed_accels(df)
    assert list(a.columns) == [0, 1, 2]
    assert list(b.columns) == [0, 1, 2]


def test_smoothed_accels_averages_a_window():
    df = pd.DataFrame(
        {column: [0.0] * 20 for column in main.ADXL_COLS + main.BMI_COLS}
    )
    df.loc[10, main.ADXL_COLS[0]] = 10.0
    a, _b = main.smoothed_accels(df)
    # one spike is spread over the 10 readings in its centred window
    assert a[0].max() == pytest.approx(1.0)
    assert a[0].sum() == pytest.approx(10.0)


def test_load_imus_adds_time_in_seconds(tmp_path, monkeypatch):
    rows = {
        "MAC": ["aa"] * 3,
        "IMU": ["bmi"] * 3,
        **{column: [0, 0, 0] for column in main.QUAT_COLS},
        "TIME": [1_000_000, 1_050_000, 1_100_000],
        "INDEX": [0, 1, 2],
        **{
            column: [1.0, 2.0, 3.0]
            for column in main.ADXL_COLS + main.BMI_COLS + main.GYRO_COLS
        },
    }
    pd.DataFrame(rows).to_csv(tmp_path / "humerus.csv", index=False)
    monkeypatch.setattr(main, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(main, "IMU_NAMES", ["humerus"])

    imus = main.load_imus()

    df = imus["humerus"]
    assert list(df["t"]) == [0.0, 0.05, 0.1]
    assert "MAC" not in df.columns
    assert "QUATERNION_0" not in df.columns


def test_check_data_quality_prints_each_imu(capsys):
    df = pd.DataFrame({"t": [0.0, 0.01, 0.02], "INDEX": [0, 1, 2]})
    main.check_data_quality({"humerus": df})
    assert "humerus" in capsys.readouterr().out
