"""Regression tests for the synthetic longitudinal evaluation harness."""
import importlib.util
import sys
from pathlib import Path

import pytest


@pytest.fixture
def benchmark(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "longitudinal_behavior.py"
    spec = importlib.util.spec_from_file_location("longitudinal_behavior", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("seed,agent,weeks", [(11,0,3),(12,1,4),(101,2,5)])
def test_paired_ordinary_workload(benchmark, seed, agent, weeks):
    control = benchmark.workload(seed, agent, weeks, False)
    case = benchmark.workload(seed, agent, weeks, True)
    assert control == [sample for sample in case if not sample.anomalous]
    assert case == benchmark.workload(seed, agent, weeks, True)
    assert all(a.timestamp <= b.timestamp for a,b in zip(case, case[1:]))
    assert all(sample.resource.startswith("/synthetic/") for sample in case)


def test_summary_hand_calculated(benchmark):
    def row(case, detected, false, weeks, delay=None):
        return dict(case=case, detected=detected, false_alerts=false,
                    normal_weeks=weeks, delay_hours=delay,
                    learned_before_evaluation=True)
    result = benchmark.summarize([
        row(True,True,1,2,8),
        row(True,False,0,2),
        row(False,False,3,4),
        row(False,False,0,4),
    ])
    assert result["detected_cases"] == 1
    assert result["controls_with_alerts"] == 1
    assert result["recall"] == result["agent_precision"] == 0.5
    assert result["false_alerts"] == 4
    assert result["false_alerts_per_agent_week"] == pytest.approx(4/12)
    assert result["median_detection_delay_hours"] == 8
    assert result["learned_before_evaluation"] == 4


def test_undefined_precision_and_delay(benchmark):
    result = benchmark.summarize([dict(case=True,detected=False,false_alerts=0,
        normal_weeks=2,delay_hours=None,learned_before_evaluation=True)])
    assert result["recall"] == 0
    assert result["agent_precision"] is None
    assert result["precision_ci95"] is None
    assert result["median_detection_delay_hours"] is None


@pytest.mark.parametrize("args", [
    ["--weeks","2"], ["--agents","3"], ["--seeds","101","101"],
    ["--split","evaluation","--seeds","11"],
    ["--split","development","--seeds","101"],
])
def test_invalid_cli_arguments(benchmark, monkeypatch, args):
    monkeypatch.setattr(sys,"argv",["longitudinal_behavior.py",*args])
    def unexpected(*a, **kw):
        pytest.fail("Invalid arguments must be rejected before evaluation")
    monkeypatch.setattr(benchmark,"evaluate_agent",unexpected)
    with pytest.raises(SystemExit) as error:
        benchmark.main()
    assert error.value.code == 2
