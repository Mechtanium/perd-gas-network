"""The gas network simulator of PandaNGas as a PERD workflow.

Three operations serve the method in ``gasnet.py``. ``example_network``
returns a bundled synthetic network as JSON text. ``simulate_network`` solves
the pressures and flows of a network and compares them with an explicit
spanning-tree benchmark. ``compare_designs`` repeats the simulation for a
list of pipe diameters and finds the load capacity of each design.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowStreamOutput, workflow

LEVEL_NAMES = ("HP", "MP", "BP+", "BP")
EXAMPLE_NAMES = ("district", "reference")


def _check(name: str, value: float, low: float, high: float) -> None:
    if isinstance(value, bool) or not (math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must lie between {low:g} and {high:g}, not {value}.")


async def _from_thread(items: Iterator[Any]) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive.

    The thread stops at its next item after the caller cancels the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


def _network(network: str):
    import gasnet

    text = network.strip()
    return gasnet.parse(text if text else gasnet.example("district"))


@workflow.unary
async def example_network(name: str = "district") -> str:
    """Return a bundled synthetic network as JSON text.

    ``district`` is a street district with a medium-pressure (MP) feeder, a
    station and ten low-pressure (BP) buses in two loops. ``reference`` is the
    small network of the PandaNGas tests. Pressures are gauge pressures in Pa.
    """
    import gasnet

    if name not in EXAMPLE_NAMES:
        raise ValueError(f"name must be one of {', '.join(EXAMPLE_NAMES)}, not {name!r}.")
    return json.dumps(gasnet.example(name), indent=1)


def _simulation_rows(net, t: float, absolute: bool, starts: int, seed: int, upstream: bool) -> Iterator[tuple]:
    import gasnet

    r = gasnet.simulate(net, t_ground_c=t, absolute=absolute, starts=starts, seed=seed, upstream=upstream)
    sources = set(net.feeders) | {s[2] for s in net.stations}
    for bus, p in r.pressure.items():
        lv = net.level[bus]
        if bus in net.loads:
            low = net.loads[bus][2]
            yield "bus", bus, lv, p, r.tree_pressure[bus], low, p - low, "load"
        else:
            yield "bus", bus, lv, p, r.tree_pressure[bus], 0.0, 0.0, "source" if bus in sources else "node"
    for pipe in net.pipes:
        v = r.velocity[pipe.name]
        yield "pipe", pipe.name, net.level[pipe.start], r.flow[pipe.name], v, 100 * abs(v) / gasnet.V_MAX, r.drop[pipe.name], f"{pipe.start} to {pipe.end}"
    for name, kind, lv, flow, kw, loading in r.sources:
        yield "source", name, lv, flow, kw, loading, 0.0, kind
    worst, margin = r.min_margin(net)
    fastest, speed = r.max_velocity()
    gap = max((abs(r.pressure[b] - r.tree_pressure[b]) for b in r.pressure), default=0.0)
    status = "feasible" if r.feasible(net) else "infeasible"
    yield "summary", worst, fastest, margin if net.loads else 0.0, speed, r.max_loading(), gap, status
    lowest = net.levels()[0]
    yield "solver", lowest, "", r.residual, r.start_spread_pa, r.rho[lowest], float(starts), "converged" if r.converged else "not converged"


@workflow.output_stream
async def simulate_network(
    network: str = "",
    ground_temperature_c: float = 10.0,
    absolute_pressure: bool = True,
    starts: int = 3,
    seed: int = 0,
    upstream_protocol: bool = False,
) -> WorkflowStreamOutput[str, str, str, float, float, float, float, str]:
    """Solve the steady pressures and flows of a gas network.

    ``network`` is JSON text in the format of ``example_network``. Empty, it
    stands for the bundled district. With ``absolute_pressure`` the gas
    density uses the absolute pressure of each level, and without it the gauge
    pressure, as PandaNGas does. ``upstream_protocol`` restores the full
    procedure of PandaNGas, with gauge pressures, its friction factor and its
    starting point, and reproduces the reference values of its tests.
    ``starts`` repeats the solution from random starting flows to check that
    the answer does not depend on them.

    The answers are rows of eight fields, and field 0 names their kind.

    - ``("bus", name, level, pressure Pa, tree benchmark Pa, minimum Pa, margin Pa, role)``
    - ``("pipe", name, level, mass flow kg/s, velocity m/s, velocity loading %, pressure drop Pa, ends)``
    - ``("source", name, level, mass flow kg/s, power kW, loading %, 0, feeder or station)``
    - ``("summary", lowest load bus, fastest pipe, least margin Pa, top velocity m/s, top source loading %, largest gap to the benchmark Pa, feasible or infeasible)``
    - ``("solver", lowest level, "", residual, spread between starts Pa, gas density of the lowest level kg/m³, starts, converged or not converged)``
    """
    _check("ground_temperature_c", ground_temperature_c, -30.0, 50.0)
    _check("starts", starts, 1, 20)
    _check("seed", seed, 0, 2**31 - 1)
    net = await asyncio.to_thread(_network, network)
    absolute = absolute_pressure and not upstream_protocol
    rows = _simulation_rows(net, ground_temperature_c, absolute, int(starts), int(seed), upstream_protocol)
    async for row in _from_thread(rows):
        yield row


def _diameters(text: str) -> list[float]:
    try:
        values = [float(part) for part in text.replace(";", ",").split(",") if part.strip()]
    except ValueError:
        raise ValueError(f"diameters_mm must be numbers separated by commas, such as 50,63,80, not {text!r}.") from None
    if not 1 <= len(values) <= 20:
        raise ValueError("diameters_mm needs between 1 and 20 diameters, separated by commas.")
    for d in values:
        _check("A diameter in diameters_mm", d, 5.0, 2000.0)
    return values


def _design_rows(net, level: str, diameters: list[float], t: float, absolute: bool, high: float) -> Iterator[tuple]:
    import gasnet

    gases = gasnet._gases(net, t, absolute)
    for k, d in enumerate(diameters, 1):
        design = net.with_diameter(level, d / 1000)
        r = gasnet.simulate(design, gases=gases)
        cap = gasnet.capacity(design, high=high, gases=gases)
        status = "feasible" if r.feasible(design) else "infeasible"
        yield k, d, r.min_margin(design)[1] if design.loads else 0.0, r.max_velocity()[1], r.max_loading(), cap, gasnet.pipe_volume_m3(design, level), status


@workflow.output_stream
async def compare_designs(
    network: str = "",
    level: str = "BP",
    diameters_mm: str = "50,63,80,100,125",
    ground_temperature_c: float = 10.0,
    absolute_pressure: bool = True,
    max_scaling: float = 5.0,
) -> WorkflowStreamOutput[int, float, float, float, float, float, float, str]:
    """Compare network designs that differ in the diameter of the pipes of one level.

    Each design gives all in-service pipes of ``level`` one diameter from
    ``diameters_mm``. The capacity is the largest common scaling of the loads,
    up to ``max_scaling``, that keeps the minimum pressures, the velocity limit
    of 2 m/s and the power limits of the sources. The pipe volume is a simple
    proxy of the material of a design.

    The answers are ``(design, diameter mm, least pressure margin Pa, top
    velocity m/s, top source loading %, capacity, pipe volume m³, feasible or
    infeasible)``.
    """
    if level not in LEVEL_NAMES:
        raise ValueError(f"level must be one of {', '.join(LEVEL_NAMES)}, not {level!r}.")
    diameters = _diameters(diameters_mm)
    _check("ground_temperature_c", ground_temperature_c, -30.0, 50.0)
    _check("max_scaling", max_scaling, 0.1, 100.0)
    net = await asyncio.to_thread(_network, network)
    if not any(net.level[p.start] == level for p in net.pipes):
        raise ValueError(f"The network has no pipes on level {level}. Choose a level with pipes.")
    rows = _design_rows(net, level, diameters, ground_temperature_c, absolute_pressure, max_scaling)
    async for row in _from_thread(rows):
        yield row
