import numpy as np
import pytest

from tools.replay_live_recording import centre_times


def test_centre_times_matches_by_sensor_time_and_keeps_last_valid_delay(tmp_path):
    path = tmp_path / "frames.csv"
    path.write_text("frame_number,sensor_timestamp_ns,exposure_ns\n"
                    "1,100,8\n2,140,12\n3,240,-1\n")
    starts = np.array([100, 140, 180, 240])
    assert centre_times(starts, path, 5).tolist() == [106, 148, 188, 248]
    assert starts.tolist() == [100, 140, 180, 240]
    with pytest.raises(ValueError):
        centre_times(starts, path, -1)
