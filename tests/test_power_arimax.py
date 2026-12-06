import numpy as np
import pandas as pd
import pytest

from analysis.power_arimax import align_power_block, trace_block


def test_power_arimax_aligns_admissions_and_keeps_the_idle_onset():
    times = np.arange(-0.1, 80.2, 0.05)
    power = pd.DataFrame({"phase": "loaded_idle", "ts_perf": times, "power_w": 40.0})
    background = power.assign(phase="background_pre", power_w=100.0)
    windows = [{"phase": "loaded_idle", "start_perf": 0.0}]
    for concurrency, start, end in ((1, 30.5, 45.5), (2, 46.5, 61.5), (4, 63.5, 80.0)):
        windows.append({"phase": f"concurrency_{concurrency}", "concurrency": concurrency,
                        "admission_start_perf": start, "admission_end_perf": end,
                        "start_perf": start + 10})
    bins = align_power_block(pd.concat([power, background]), windows)
    assert bins["valid"].all()
    assert bins["power_w"].mean() == pytest.approx(40)
    assert bins.loc[29:31, "concurrency"].to_list() == [0, 0.5, 1]
    assert bins.loc[45:47, "concurrency"].to_list() == [0.5, 1, 2]
    assert bins.loc[62:64, "admission_on_fraction"].to_list() == [0, 0.5, 1]
    assert bins.loc[30, "region"] == "transition_or_drain"
    assert bins.loc[41, "region"] == "sustained_inference"

    trace, = trace_block("test", bins)
    index = trace.bins.index[trace.bins["bin"] == 31][0]
    assert trace.design[index] == pytest.approx([1, 1, 0.25, 0.5, 0.125, 0, 0, 0, 0])
