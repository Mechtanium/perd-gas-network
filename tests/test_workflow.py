"""Tests of the operations in workflow.py."""

import asyncio
import json

import pytest

import gasnet
import workflow


def collect(stream):
    async def run():
        return [item async for item in stream]

    return asyncio.run(run())


def test_the_operations_are_registered():
    assert sorted(workflow.workflow.ops) == ["compare_designs", "example_network", "simulate_network"]


def test_example_network_returns_json_that_parses():
    for name in workflow.EXAMPLE_NAMES:
        text = asyncio.run(workflow.example_network(name))
        assert gasnet.parse(text).level
    with pytest.raises(ValueError, match="name"):
        asyncio.run(workflow.example_network("city"))


def test_simulate_network_streams_typed_rows():
    rows = collect(workflow.simulate_network())
    types = workflow.workflow.ops["simulate_network"].output_item_types
    assert all(tuple(type(v) for v in row) == types for row in rows)
    kinds = [row[0] for row in rows]
    assert kinds.count("bus") == 12 and kinds.count("pipe") == 13 and kinds.count("source") == 2
    summary = next(row for row in rows if row[0] == "summary")
    assert summary[7] == "feasible" and summary[1] == "N9" and 100 < summary[3] < 300
    solver = next(row for row in rows if row[0] == "solver")
    assert solver[7] == "converged" and solver[4] < 1e-6 and solver[1] == "BP"


def test_simulate_network_upstream_protocol_reproduces_pandangas():
    text = json.dumps(gasnet.example("reference"))
    rows = collect(workflow.simulate_network(network=text, upstream_protocol=True))
    pressure = {row[1]: round(row[3], 1) for row in rows if row[0] == "bus"}
    assert pressure["BUS2"] == 1962.7 and pressure["BUS3"] == 1827.8
    summary = next(row for row in rows if row[0] == "summary")
    assert summary[7] == "infeasible" and summary[4] > 9  # gauge density gives 9.8 m/s


def test_compare_designs_streams_one_row_per_diameter():
    rows = collect(workflow.compare_designs(diameters_mm="50, 80,100", max_scaling=3.0))
    types = workflow.workflow.ops["compare_designs"].output_item_types
    assert all(tuple(type(v) for v in row) == types for row in rows)
    assert [row[0] for row in rows] == [1, 2, 3] and [row[1] for row in rows] == [50.0, 80.0, 100.0]
    assert [row[7] for row in rows] == ["infeasible", "feasible", "feasible"]
    assert rows[0][5] < 1 < rows[1][5] < rows[2][5]
    assert rows[0][6] < rows[1][6] < rows[2][6]


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: workflow.simulate_network(ground_temperature_c=99), "ground_temperature_c"),
        (lambda: workflow.simulate_network(starts=0), "starts"),
        (lambda: workflow.simulate_network(network="[1]"), "JSON object"),
        (lambda: workflow.compare_designs(level="LP"), "level"),
        (lambda: workflow.compare_designs(diameters_mm="big"), "diameters_mm"),
        (lambda: workflow.compare_designs(diameters_mm="1"), "diameter"),
        (lambda: workflow.compare_designs(level="HP"), "no pipes"),
        (lambda: workflow.compare_designs(max_scaling=0), "max_scaling"),
    ],
)
def test_bad_arguments_are_refused(call, message):
    with pytest.raises(ValueError, match=message):
        collect(call())


def test_an_error_in_the_thread_reaches_the_caller():
    def failing():
        yield 1
        raise ValueError("broken")

    with pytest.raises(ValueError, match="broken"):
        collect(workflow._from_thread(failing()))


def test_importing_the_workflow_loads_no_heavy_package():
    import subprocess
    import sys
    from pathlib import Path

    code = "import sys, workflow; print(any(m in sys.modules for m in ('thermo', 'scipy', 'pandas', 'gasnet')))"
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
