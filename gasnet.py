"""Steady-state pressures and flows in a natural gas distribution network.

The method comes from PandaNGas by Pablo Puerto (IntegrCiTy, Apache-2.0). A
network has buses on nominal pressure levels, pipes between buses of one
level, loads, feeders and pressure-reducing stations between levels. The
levels are solved one by one, from the lowest pressure upwards, so the flow
through a station becomes a load on the level above it.

On one level the unknowns are the bus pressures :math:`p` and the pipe mass
flows :math:`\dot m`, with the equations

.. math::

    A \dot m = w, \qquad p_i - p_j = \Delta p(\dot m_{ij}), \qquad p_s = p_{\mathrm{set},s}

where:

- :math:`A` is the oriented incidence matrix of the level, with :math:`+1` at the end and :math:`-1` at the start of a pipe,
- :math:`w` holds the withdrawals of the buses, the load power divided by the lower heating value at load buses and zero at plain buses,
- :math:`\Delta p` is the Darcy-Weisbach pressure drop with the Clamond friction factor,
- :math:`s` runs over the buses fed by a feeder or a station, held at their set pressure.

``scipy.optimize.root`` solves the system. The module runs without PERD.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

P_ATM = 101325.0  # Pa, added to gauge pressures for the gas properties
LEVELS = {"HP": 5.0e5, "MP": 1.0e5, "BP+": 0.1e5, "BP": 0.025e5}  # Pa, gauge
LHV = 38.1e3  # kJ/kg, lower heating value of the gas, as in PandaNGas
V_MAX = 2.0  # m/s, velocity limit of PandaNGas
MIN_P_PA = 0.022e5  # Pa, default minimum pressure of a load
MAX_ITEMS = 2000


# ------------------------------------------------------------------ examples
def _reference() -> dict:
    """The network of the PandaNGas tests, with an MP feeder, a station and a BP loop."""
    return {
        "buses": [
            {"name": "BUSF", "level": "MP"},
            {"name": "BUS0", "level": "MP"},
            {"name": "BUS1", "level": "BP"},
            {"name": "BUS2", "level": "BP"},
            {"name": "BUS3", "level": "BP"},
        ],
        "pipes": [
            {"name": "PIPE0", "from": "BUSF", "to": "BUS0", "length_m": 100, "diameter_m": 0.05},
            {"name": "PIPE1", "from": "BUS1", "to": "BUS2", "length_m": 400, "diameter_m": 0.05},
            {"name": "PIPE2", "from": "BUS1", "to": "BUS3", "length_m": 500, "diameter_m": 0.05},
            {"name": "PIPE3", "from": "BUS2", "to": "BUS3", "length_m": 500, "diameter_m": 0.05},
        ],
        "loads": [
            {"name": "LOAD2", "bus": "BUS2", "p_kW": 10.0},
            {"name": "LOAD3", "bus": "BUS3", "p_kW": 15.0},
        ],
        "feeders": [{"name": "FEEDER", "bus": "BUSF", "p_lim_kW": 50, "p_Pa": 0.9e5}],
        "stations": [{"name": "STATION", "high": "BUS0", "low": "BUS1", "p_lim_kW": 50, "p_Pa": 0.025e5}],
    }


def _district() -> dict:
    """A synthetic street district with two loops and two branches on the BP level."""
    buses = [{"name": "FEED", "level": "MP"}, {"name": "ST_IN", "level": "MP"}]
    buses += [{"name": f"N{i}", "level": "BP"} for i in range(1, 11)]
    d = 0.08
    pipes = [{"name": "MP1", "from": "FEED", "to": "ST_IN", "length_m": 1200, "diameter_m": 0.08}]
    links = [
        ("N1", "N2", 150), ("N2", "N3", 200), ("N3", "N4", 180), ("N1", "N5", 220), ("N2", "N6", 220),
        ("N3", "N7", 220), ("N4", "N8", 220), ("N5", "N6", 150), ("N6", "N7", 200), ("N7", "N8", 180),
        ("N8", "N9", 250), ("N5", "N10", 300),
    ]
    pipes += [{"name": f"P{k}", "from": a, "to": b, "length_m": l, "diameter_m": d} for k, (a, b, l) in enumerate(links, 1)]
    demand = {"N2": 30, "N3": 45, "N4": 40, "N5": 25, "N6": 50, "N7": 35, "N8": 45, "N9": 60, "N10": 40}
    loads = [{"name": f"L_{bus}", "bus": bus, "p_kW": kw} for bus, kw in demand.items()]
    return {
        "buses": buses,
        "pipes": pipes,
        "loads": loads,
        "feeders": [{"name": "FEEDER", "bus": "FEED", "p_lim_kW": 1000, "p_Pa": 0.9e5}],
        "stations": [{"name": "STATION", "high": "ST_IN", "low": "N1", "p_lim_kW": 600, "p_Pa": 0.025e5}],
    }


EXAMPLES = {"district": _district, "reference": _reference}


def example(name: str = "district") -> dict:
    """A bundled synthetic network, as a dictionary in the format of :func:`parse`."""
    if name not in EXAMPLES:
        raise ValueError(f"example must be one of {', '.join(EXAMPLES)}, not {name!r}.")
    return EXAMPLES[name]()


# ------------------------------------------------------------------- network
@dataclass
class Pipe:
    name: str
    start: str
    end: str
    length_m: float
    diameter_m: float
    material: str = "steel"
    roughness_m: float = 0.001


@dataclass
class Network:
    """A checked network. Pressures are gauge pressures in Pa."""

    level: dict[str, str]
    pipes: list[Pipe]
    loads: dict[str, tuple[str, float, float]]  # bus: (name, kW, min Pa)
    feeders: dict[str, tuple[str, float, float]]  # bus: (name, limit kW, set Pa)
    stations: list[tuple[str, str, str, float, float]]  # (name, high, low, limit kW, set Pa)
    zone: dict[str, str | None] = field(default_factory=dict)

    def levels(self) -> list[str]:
        """The levels in use, from the lowest nominal pressure upwards."""
        return sorted({lv for lv in self.level.values()}, key=LEVELS.get)

    def scaled(self, factor: float) -> "Network":
        out = copy.deepcopy(self)
        out.loads = {b: (n, kw * factor, mp) for b, (n, kw, mp) in self.loads.items()}
        return out

    def with_diameter(self, level: str, diameter_m: float) -> "Network":
        out = copy.deepcopy(self)
        for p in out.pipes:
            if self.level[p.start] == level:
                p.diameter_m = diameter_m
        return out


def _number(where: str, key: str, value: object, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: {key} must be a number, not {value!r}.")
    value = float(value)
    if not (math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{where}: {key} must lie between {low:g} and {high:g}, not {value:g}.")
    return value


def _name(where: str, item: dict, key: str = "name") -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} needs a text field {key!r}.")
    return value


def parse(spec: dict | str) -> Network:
    """Check a network given as a dictionary or as JSON text.

    The keys are ``buses`` (name, level, optional zone), ``pipes`` (name, from,
    to, length_m, diameter_m, optional material, roughness_m and in_service), ``loads``
    (name, bus, p_kW, optional min_p_Pa and scaling), ``feeders`` (name, bus,
    p_lim_kW, p_Pa) and ``stations`` (name, high, low, p_lim_kW, p_Pa).
    Pressures are gauge pressures in Pa. Without ``roughness_m`` the roughness
    of a pipe comes from the nearest entry for its material in the tables of
    the fluids package, as in PandaNGas, which gives 1 mm for steel.
    """
    import fluids

    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except json.JSONDecodeError as error:
            raise ValueError(f"The network is not valid JSON ({error}). Start from a bundled example.") from None
    if not isinstance(spec, dict):
        raise ValueError("The network must be a JSON object with the keys buses, pipes, loads, feeders and stations.")
    unknown = set(spec) - {"buses", "pipes", "loads", "feeders", "stations"}
    if unknown:
        raise ValueError(f"The network has unknown keys {sorted(unknown)}. Use buses, pipes, loads, feeders and stations.")
    lists = {}
    for key in ("buses", "pipes", "loads", "feeders", "stations"):
        items = spec.get(key, [])
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            raise ValueError(f"{key} must be a list of objects.")
        if len(items) > MAX_ITEMS:
            raise ValueError(f"{key} has {len(items)} entries, and the limit is {MAX_ITEMS}.")
        lists[key] = items

    level, zone = {}, {}
    for bus in lists["buses"]:
        name = _name("A bus", bus)
        if name in level:
            raise ValueError(f"The bus {name} appears twice. Give the buses distinct names.")
        if bus.get("level") not in LEVELS:
            raise ValueError(f"The bus {name} has the level {bus.get('level')!r}. Use one of {', '.join(LEVELS)}.")
        level[name] = bus["level"]
        zone[name] = bus.get("zone")
    if not level:
        raise ValueError("The network has no buses.")

    def bus_of(where: str, item: dict, key: str) -> str:
        name = _name(where, item, key)
        if name not in level:
            raise ValueError(f"{where} refers to the bus {name}, which does not exist. Add it to buses.")
        return name

    used = set()

    def unique(kind: str, item: dict) -> str:
        name = _name(f"A {kind}", item)
        if (kind, name) in used:
            raise ValueError(f"The {kind} {name} appears twice. Give them distinct names.")
        used.add((kind, name))
        return name

    pipes = []
    for item in lists["pipes"]:
        name = unique("pipe", item)
        where = f"The pipe {name}"
        a, b = bus_of(where, item, "from"), bus_of(where, item, "to")
        if a == b:
            raise ValueError(f"{where} starts and ends at {a}. Connect two different buses.")
        if level[a] != level[b]:
            raise ValueError(f"{where} joins the levels {level[a]} and {level[b]}. Join levels with a station.")
        material = item.get("material", "steel")
        if not isinstance(material, str) or not 0 < len(material) <= 100:
            raise ValueError(f"{where} needs a material as a short text, such as steel.")
        if "roughness_m" in item:
            roughness = _number(where, "roughness_m", item["roughness_m"], 0.0, 0.01)
        else:  # the nearest entry of the roughness tables of fluids, as in PandaNGas
            roughness = float(fluids.material_roughness(material))
        if item.get("in_service", True) is False:
            continue
        pipes.append(
            Pipe(
                name, a, b,
                _number(where, "length_m", item.get("length_m"), 0.1, 1e5),
                _number(where, "diameter_m", item.get("diameter_m"), 0.005, 2.0),
                material,
                roughness,
            )
        )

    special: dict[str, str] = {}

    def claim(bus: str, role: str) -> None:
        if bus in special:
            raise ValueError(f"The bus {bus} is already the {special[bus]} and cannot also be the {role}. Add a bus and a pipe.")
        special[bus] = role

    loads = {}
    for item in lists["loads"]:
        name = unique("load", item)
        where = f"The load {name}"
        bus = bus_of(where, item, "bus")
        claim(bus, f"bus of the load {name}")
        kw = _number(where, "p_kW", item.get("p_kW"), 0.0, 1e6) * _number(where, "scaling", item.get("scaling", 1.0), 0.0, 100.0)
        loads[bus] = (name, kw, _number(where, "min_p_Pa", item.get("min_p_Pa", MIN_P_PA), 0.0, 1e7))
    feeders = {}
    for item in lists["feeders"]:
        name = unique("feeder", item)
        where = f"The feeder {name}"
        bus = bus_of(where, item, "bus")
        claim(bus, f"bus of the feeder {name}")
        feeders[bus] = (name, _number(where, "p_lim_kW", item.get("p_lim_kW"), 1e-6, 1e7), _number(where, "p_Pa", item.get("p_Pa"), 0.0, 1e7))
    stations = []
    for item in lists["stations"]:
        name = unique("station", item)
        where = f"The station {name}"
        high, low = bus_of(where, item, "high"), bus_of(where, item, "low")
        if LEVELS[level[high]] <= LEVELS[level[low]]:
            raise ValueError(f"{where} must lead from a higher level to a lower one, not from {level[high]} to {level[low]}.")
        claim(high, f"inlet of the station {name}")
        claim(low, f"outlet of the station {name}")
        stations.append(
            (name, high, low, _number(where, "p_lim_kW", item.get("p_lim_kW"), 1e-6, 1e7), _number(where, "p_Pa", item.get("p_Pa"), 0.0, 1e7))
        )

    net = Network(level, pipes, loads, feeders, stations, zone)
    sources = set(feeders) | {s[2] for s in stations}
    for lv in net.levels():
        g = _graph(net, lv).to_undirected()
        for part in nx.connected_components(g):
            if not part & sources:
                buses = ", ".join(sorted(part)[:5])
                raise ValueError(f"The buses {buses} on level {lv} have no feeder or station. Connect them with a pipe or add a source.")
    return net


def _graph(net: Network, level: str) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    g.add_nodes_from(b for b, lv in net.level.items() if lv == level)
    for k, p in enumerate(net.pipes):
        if net.level[p.start] == level:
            g.add_edge(p.start, p.end, key=k, pipe=p)
    return g


# ----------------------------------------------------------------- physics
def gas_properties(t_k: float, p_abs_pa: float) -> tuple[float, float]:
    """Density in kg/m³ and viscosity in Pa·s of natural gas, modelled as methane, as in PandaNGas."""
    from pandangas.simulation import _gas

    gas = _gas(t_k, p_abs_pa)
    return float(gas.rho), float(gas.mu)


RE_LAMINAR = 2000.0
RE_TURBULENT = 4000.0


def friction_factor(re: np.ndarray, rel_roughness: np.ndarray) -> np.ndarray:
    """Darcy friction factor, continuous across the transition from laminar to turbulent flow.

    The laminar value :math:`64/Re` holds below a Reynolds number of 2000 and
    the Clamond solution of the Colebrook equation above 4000, with a linear
    blend in between. PandaNGas switches abruptly at 2040, and the jump of
    about 50 % in the friction factor stalls the solver.
    """
    import fluids.vectorized as fvec

    re = np.maximum(np.asarray(re, dtype=float), 1e-9)
    eps = np.broadcast_to(rel_roughness, re.shape).astype(float)
    turbulent = fvec.Clamond(np.maximum(re, RE_TURBULENT), eps)
    weight = np.clip((re - RE_LAMINAR) / (RE_TURBULENT - RE_LAMINAR), 0.0, 1.0)
    laminar = 64.0 / np.minimum(re, RE_LAMINAR)
    return np.where(re <= RE_LAMINAR, 64.0 / re, (1 - weight) * laminar + weight * turbulent)


def pressure_drop(m_dot: np.ndarray, length: np.ndarray, diameter: np.ndarray, roughness: np.ndarray, rho: float, mu: float) -> np.ndarray:
    """Darcy-Weisbach pressure drop in Pa along the flow, odd in the mass flow.

    PandaNGas passes signed flows to the friction factor, which then applies
    the laminar formula to reverse turbulent flows. This function computes the
    drop of the magnitude and restores the sign.
    """
    m_dot = np.asarray(m_dot, dtype=float)
    m = np.maximum(np.abs(m_dot), 1e-15)
    area = math.pi * diameter**2 / 4
    v = m / area / rho
    re = rho * v * diameter / mu
    fd = friction_factor(re, roughness / diameter)
    return np.sign(m_dot) * fd * length / diameter * rho * v**2 / 2


def _upstream_drop(m_dot, length, diameter, roughness, rho, mu):
    """The pressure drop of PandaNGas, kept for the reproduction of its results."""
    import fluids.vectorized as fvec

    v = m_dot / (math.pi * diameter**2 / 4) / rho
    re = fvec.core.Reynolds(v, diameter, rho, mu)
    k = fvec.K_from_f(fd=fvec.friction_factor(re, eD=roughness / diameter), L=length, D=diameter)
    return fvec.dP_from_K(k, rho=rho, V=v)


@dataclass
class LevelResult:
    pressure: dict[str, float]
    flow: dict[str, float]  # pipe: kg/s from start to end
    withdrawal: dict[str, float]  # bus: kg/s, negative at sources
    rho: float
    residual: float
    converged: bool


def _solve_level(net, level, loads, gas, start=None, upstream=False):
    """Solve one level for the free bus pressures and the pipe flows.

    The unknowns are scaled by the total demand and by a typical pressure
    drop, and the explicit tree solution is the default starting point. The
    withdrawals of the sources follow from the mass balance afterwards.
    ``start`` multiplies the starting flows, for checks of uniqueness.
    """
    from scipy.optimize import root

    rho, mu = gas
    g = _graph(net, level)
    nodes = list(g.nodes)
    edges = [d["pipe"] for _, _, d in g.edges(data=True)]
    n, m = len(nodes), len(edges)
    a = np.asarray(nx.incidence_matrix(g, nodelist=nodes, oriented=True).todense()).reshape(n, m)
    length = np.array([p.length_m for p in edges])
    diam = np.array([p.diameter_m for p in edges])
    eps = np.array([p.roughness_m for p in edges])
    set_p = _set_pressures(net, level)
    fixed = np.array([b in set_p for b in nodes])
    free = ~fixed
    demand = np.array([loads.get(b, 0.0) for b in nodes])
    p_fixed = np.array([set_p.get(b, 0.0) for b in nodes])
    drop = _upstream_drop if upstream else pressure_drop

    tree_p, tree_f = _tree(net, level, loads, gas)
    f0 = np.array([tree_f.get(p.name, 0.0) for p in edges])
    p0 = np.array([tree_p[b] for b in nodes])
    q = max(float(demand.sum()), 1e-9)
    dp_scale = max(float(np.max(np.abs(p0 - p0.max()))) if n else 0.0, 1.0)
    if upstream:  # the starting point of PandaNGas
        f0 = np.full(m, 0.002)
        p0 = np.where(fixed, p_fixed, LEVELS[level])
    if start is not None:
        f0 = f0 * start
        p0 = p0.max() - (p0.max() - p0) * np.abs(start).mean()
    ref = p_fixed.max() if fixed.any() else 0.0

    def unpack(x):
        p = p_fixed.copy()
        p[free] = ref + x[: free.sum()] * dp_scale
        f = x[free.sum() :] * q
        return p, f

    def equations(x):
        p, f = unpack(x)
        balance = (a @ f)[free] - demand[free]
        loss = p @ a + drop(f, length, diam, eps, rho, mu)
        return np.concatenate((balance / q, loss / dp_scale))

    x0 = np.concatenate(((p0[free] - ref) / dp_scale, f0 / q))
    best = None
    for method in ("hybr", "lm"):
        sol = root(equations, x0, method=method, options={"xtol": 1e-12} if method == "hybr" else {"xtol": 1e-14, "ftol": 1e-14})
        residual = float(np.max(np.abs(equations(sol.x)))) if sol.x.size else 0.0
        if best is None or residual < best[1]:
            best = (sol.x, residual)
        if residual < 1e-8:
            break
    x, residual = best
    p, f = unpack(x)
    w = a @ f
    return LevelResult(
        {b: float(p[i]) for i, b in enumerate(nodes)},
        {e.name: float(f[j]) for j, e in enumerate(edges)},
        {b: float(w[i]) for i, b in enumerate(nodes)},
        rho,
        residual,
        bool(residual < 1e-6),
    ), x


def _set_pressures(net: Network, level: str) -> dict[str, float]:
    set_p = {b: v[2] for b, v in net.feeders.items() if net.level[b] == level}
    set_p.update({s[2]: s[4] for s in net.stations if net.level[s[2]] == level})
    return set_p


# ------------------------------------------------------------------ results
@dataclass
class Result:
    """Results of one simulation. Pressures are gauge pressures in Pa."""

    pressure: dict[str, float]
    flow: dict[str, float]
    velocity: dict[str, float]
    drop: dict[str, float]
    sources: list[tuple[str, str, str, float, float, float]]  # (name, kind, level, kg/s, kW, loading %)
    tree_pressure: dict[str, float]
    rho: dict[str, float]
    residual: float
    converged: bool
    start_spread_pa: float = 0.0

    def min_margin(self, net: Network) -> tuple[str, float]:
        """The load with the least pressure above its minimum, and that margin in Pa."""
        if not net.loads:
            return "", math.inf
        bus = min(net.loads, key=lambda b: self.pressure[b] - net.loads[b][2])
        return bus, self.pressure[bus] - net.loads[bus][2]

    def max_velocity(self) -> tuple[str, float]:
        if not self.velocity:
            return "", 0.0
        name = max(self.velocity, key=lambda k: abs(self.velocity[k]))
        return name, abs(self.velocity[name])

    def max_loading(self) -> float:
        return max((s[5] for s in self.sources), default=0.0)

    def feasible(self, net: Network) -> bool:
        return self.converged and self.min_margin(net)[1] >= 0 and self.max_velocity()[1] <= V_MAX and self.max_loading() <= 100.0


def _gases(net: Network, t_ground_c: float, absolute: bool) -> dict[str, tuple[float, float]]:
    offset = P_ATM if absolute else 0.0
    return {lv: gas_properties(t_ground_c + 273.15, LEVELS[lv] + offset) for lv in net.levels()}


def simulate(net: Network, t_ground_c: float = 10.0, absolute: bool = True, starts: int = 1, seed: int = 0, gases=None, upstream: bool = False) -> Result:
    """Solve all levels of ``net``.

    With ``absolute`` the gas properties use the absolute pressure, the nominal
    gauge pressure of the level plus one atmosphere. Without it they use the
    gauge pressure as PandaNGas does, which makes the gas about 40 times too
    light on the BP level. ``starts`` above 1 repeats the solution from
    perturbed starting points and records the largest pressure spread.
    ``upstream`` uses the signed friction factor of PandaNGas.
    """
    gases = gases or _gases(net, t_ground_c, absolute)
    rng = np.random.default_rng(seed)
    pressure, flow, velocity, drop, rho = {}, {}, {}, {}, {}
    sources, residual, converged, spread = [], 0.0, True, 0.0
    station_flow: dict[str, float] = {}
    tree = {}
    for lv in net.levels():
        loads = {b: kw / LHV for b, (_, kw, _) in net.loads.items() if net.level[b] == lv}
        if upstream:  # PandaNGas rounds the loads to 1e-6 kg/s
            loads = {b: round(v, 6) for b, v in loads.items()}
        for name, high, low, lim, _ in net.stations:
            if net.level[high] == lv:
                loads[high] = station_flow[name]
        level, _ = _solve_level(net, lv, loads, gases[lv], upstream=upstream)
        for _ in range(starts - 1):
            factor = rng.uniform(-1.0, 2.0, size=len(level.flow))
            other, _ = _solve_level(net, lv, loads, gases[lv], start=factor, upstream=upstream)
            if other.converged:
                spread = max(spread, max(abs(other.pressure[b] - level.pressure[b]) for b in level.pressure))
        residual, converged = max(residual, level.residual), converged and level.converged
        pressure.update(level.pressure)
        rho[lv] = level.rho
        for p in net.pipes:
            if p.name in level.flow:
                f = level.flow[p.name]
                flow[p.name] = f
                velocity[p.name] = f / level.rho / (math.pi * p.diameter_m**2 / 4)
                drop[p.name] = level.pressure[p.start] - level.pressure[p.end]
        for name, high, low, lim, _ in net.stations:
            if net.level[low] == lv:
                station_flow[name] = -level.withdrawal[low]
                sources.append((name, "station", lv, station_flow[name], station_flow[name] * LHV, 100 * abs(station_flow[name]) * LHV / lim))
        for bus, (name, lim, _) in net.feeders.items():
            if net.level[bus] == lv:
                f = -level.withdrawal[bus]
                sources.append((name, "feeder", lv, f, f * LHV, 100 * abs(f) * LHV / lim))
        tree.update(tree_benchmark(net, lv, loads, gases[lv]))
    return Result(pressure, flow, velocity, drop, sources, tree, rho, residual, converged, spread)


def tree_benchmark(net: Network, level: str, loads: dict[str, float], gas: tuple[float, float]) -> dict[str, float]:
    """Bus pressures of the simplest sensible method, an explicit march on a spanning tree.

    The loops of the level are cut by a breadth-first tree from its sources,
    so the mass balance alone fixes the flows, and the pressures follow pipe
    by pipe from the set pressures. On a radial network the result equals the
    full solution, and on a looped one it shows the value of solving the loops.
    """
    return _tree(net, level, loads, gas)[0]


def _tree(net, level, loads, gas):
    """Pressures of the buses and signed flows of the pipes on the spanning tree."""

    rho, mu = gas
    g = _graph(net, level).to_undirected()
    set_p = _set_pressures(net, level)
    root = object()
    g.add_edges_from((root, s) for s in set_p)
    tree = nx.bfs_tree(g, root)
    order = list(nx.topological_sort(tree))
    subtree = {b: loads.get(b, 0.0) for b in order if b is not root}
    for b in reversed(order):
        if b is not root:
            for child in tree.successors(b):
                subtree[b] += subtree[child]
    pressure, flow = {}, {}
    for b in order:
        if b is root:
            continue
        parent = next(tree.predecessors(b))
        if parent is root:
            pressure[b] = set_p[b]
            continue
        pipe = max((d["pipe"] for d in g.get_edge_data(parent, b).values() if "pipe" in d), key=lambda p: p.diameter_m)
        dp = pressure_drop(np.array([subtree[b]]), np.array([pipe.length_m]), np.array([pipe.diameter_m]), np.array([pipe.roughness_m]), rho, mu)[0]
        pressure[b] = float(pressure[parent] - dp)
        flow[pipe.name] = subtree[b] if pipe.start == parent else -subtree[b]
    return pressure, flow


def capacity(net: Network, t_ground_c: float = 10.0, absolute: bool = True, high: float = 20.0, gases=None, tolerance: float = 0.01) -> float:
    """The largest common scaling of the loads that keeps the network feasible, found by bisection up to ``high``.

    A network counts as feasible when the solver converges, the loads keep
    their minimum pressure, the pipe velocities stay at or below 2 m/s and the
    feeders and stations stay within their power limits. The result is 0 when
    even 1 % of the loads is infeasible.
    """
    gases = gases or _gases(net, t_ground_c, absolute)
    if not simulate(net.scaled(tolerance), gases=gases).feasible(net):
        return 0.0
    if simulate(net.scaled(high), gases=gases).feasible(net):
        return high
    lo, hi = 0.0, high
    while hi - lo > tolerance:
        mid = (lo + hi) / 2
        if simulate(net.scaled(mid), gases=gases).feasible(net):
            lo = mid
        else:
            hi = mid
    return lo


def pipe_volume_m3(net: Network, level: str | None = None) -> float:
    """Internal volume of the pipes, a simple proxy of the material and the cost of a design."""
    return sum(p.length_m * math.pi * p.diameter_m**2 / 4 for p in net.pipes if level is None or net.level[p.start] == level)
