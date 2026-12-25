"""Tests of the method in gasnet.py, without PERD."""

import json

import numpy as np
import pytest

import gasnet as g


def radial() -> dict:
    """A radial network, where the spanning tree is the network itself."""
    spec = g.example("district")
    spec["pipes"] = [p for p in spec["pipes"] if p["name"] not in {"P6", "P7", "P8"}]
    return spec


def test_upstream_protocol_reproduces_the_reference_values_of_pandangas():
    r = g.simulate(g.parse(g.example("reference")), absolute=False, upstream=True)
    pressures = {bus: round(p, 1) for bus, p in r.pressure.items()}
    assert {b: pressures[b] for b in ("BUS1", "BUS2", "BUS3")} == {"BUS1": 2500.0, "BUS2": 1962.7, "BUS3": 1827.8}
    assert round(r.rho["BP"], 3) == 0.017
    assert {k: round(v, 6) for k, v in r.flow.items() if k != "PIPE0"} == {"PIPE1": 0.000328, "PIPE2": 0.000328, "PIPE3": 6.6e-05}


def test_upstream_protocol_reproduces_the_mp_reference():
    spec = {
        "buses": [{"name": n, "level": "MP"} for n in ("BUSF", "BUS1", "BUS2", "BUS3")],
        "pipes": [
            {"name": "PIPE0", "from": "BUSF", "to": "BUS1", "length_m": 100, "diameter_m": 0.05},
            {"name": "PIPE1", "from": "BUS1", "to": "BUS2", "length_m": 400, "diameter_m": 0.05},
            {"name": "PIPE2", "from": "BUS1", "to": "BUS3", "length_m": 500, "diameter_m": 0.05},
            {"name": "PIPE3", "from": "BUS2", "to": "BUS3", "length_m": 500, "diameter_m": 0.05},
        ],
        "loads": [{"name": f"LOAD{i}", "bus": f"BUS{i}", "p_kW": kw} for i, kw in ((1, 10.0), (2, 15.0), (3, 20.0))],
        "feeders": [{"name": "FEEDER", "bus": "BUSF", "p_lim_kW": 50, "p_Pa": 0.9e5}],
    }
    r = g.simulate(g.parse(spec), absolute=False, upstream=True)
    assert {b: round(p, 1) for b, p in r.pressure.items()} == {"BUSF": 90000.0, "BUS1": 89968.3, "BUS2": 89949.1, "BUS3": 89945.3}


def test_absolute_pressure_makes_the_low_pressure_gas_about_40_times_denser():
    net = g.parse(g.example("reference"))
    gauge, absolute = g.simulate(net, absolute=False), g.simulate(net)
    assert 40 < absolute.rho["BP"] / gauge.rho["BP"] < 43
    assert absolute.rho["BP"] == pytest.approx(0.709, abs=0.002)
    drop_gauge = 2500 - gauge.pressure["BUS3"]
    drop_absolute = 2500 - absolute.pressure["BUS3"]
    assert drop_gauge / drop_absolute > 30


def test_mass_balance_closes_on_all_levels():
    net = g.parse(g.example("district"))
    r = g.simulate(net)
    assert r.converged and r.residual < 1e-8
    load = sum(kw for _, kw, _ in net.loads.values())
    station = next(s for s in r.sources if s[1] == "station")
    feeder = next(s for s in r.sources if s[1] == "feeder")
    assert station[4] == pytest.approx(load, rel=1e-9)
    assert feeder[4] == pytest.approx(load, rel=1e-9)
    for bus in net.level:
        inflow = sum(f for p, f in r.flow.items() if next(x for x in net.pipes if x.name == p).end == bus)
        outflow = sum(f for p, f in r.flow.items() if next(x for x in net.pipes if x.name == p).start == bus)
        if bus in net.loads:
            assert inflow - outflow == pytest.approx(net.loads[bus][1] / g.LHV, abs=1e-12)


def test_the_tree_benchmark_equals_the_solution_on_a_radial_network():
    r = g.simulate(g.parse(radial()))
    for bus, p in r.pressure.items():
        assert p == pytest.approx(r.tree_pressure[bus], abs=1e-6)


def test_the_loops_lower_the_pressure_drop_compared_with_the_tree():
    net = g.parse(g.example("district"))
    r = g.simulate(net)
    worst_solution = min(r.pressure[b] for b in net.loads)
    worst_tree = min(r.tree_pressure[b] for b in net.loads)
    assert worst_solution > worst_tree + 100


def test_the_solution_does_not_depend_on_the_starting_point():
    r = g.simulate(g.parse(g.example("district")), starts=5, seed=3)
    assert r.start_spread_pa < 1e-6


def test_pressure_drop_is_odd_and_the_friction_factor_continuous():
    args = (np.array([200.0]), np.array([0.05]), np.array([1.5e-6]), 0.71, 1.07e-5)
    for m in (1e-4, 3e-3, 2e-2):
        assert g.pressure_drop(np.array([-m]), *args) == pytest.approx(-g.pressure_drop(np.array([m]), *args))
    re = np.array([1999.999, 2000.001, 3999.999, 4000.001])
    f = g.friction_factor(re, np.full(4, 3e-5))
    assert f[0] == pytest.approx(f[1], rel=1e-5) and f[2] == pytest.approx(f[3], rel=1e-5)


def test_larger_pipes_lower_the_drop_and_raise_the_capacity_until_another_limit_holds():
    net = g.parse(g.example("district"))
    margins, caps = [], []
    for d in (0.05, 0.063, 0.08, 0.1):
        design = net.with_diameter("BP", d)
        margins.append(g.simulate(design).min_margin(design)[1])
        caps.append(g.capacity(design, high=5.0))
    assert margins == sorted(margins) and caps == sorted(caps)
    assert margins[1] < 0 < margins[2]
    # With 100 mm BP pipes the 80 mm MP feeder pipe reaches 2 m/s first.
    assert caps[3] == pytest.approx(2.0 / g.simulate(net.with_diameter("BP", 0.1)).velocity["MP1"], abs=0.02)


def test_capacity_scales_the_loads_to_a_limit():
    net = g.parse(g.example("district"))
    cap = g.capacity(net, high=5.0)
    assert 1.0 < cap < 2.0
    assert g.simulate(net.scaled(cap - 0.02)).feasible(net)
    assert not g.simulate(net.scaled(cap + 0.02)).feasible(net)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda s: s["buses"].append({"name": "X", "level": "LP"}), "level"),
        (lambda s: s["pipes"].append({"name": "Q", "from": "N1", "to": "ZZ", "length_m": 1, "diameter_m": 0.1}), "does not exist"),
        (lambda s: s["pipes"].append({"name": "Q", "from": "N1", "to": "FEED", "length_m": 1, "diameter_m": 0.1}), "station"),
        (lambda s: s["pipes"][1].update(diameter_m=-1), "diameter_m"),
        (lambda s: s["pipes"][1].update(roughness_m=0.5), "roughness_m"),
        (lambda s: s["pipes"][1].update(material=""), "material"),
        (lambda s: s["buses"].append({"name": "ISLAND", "level": "BP"}), "no feeder or station"),
        (lambda s: s["loads"].append({"name": "L2", "bus": "N2", "p_kW": 1}), "already"),
        (lambda s: s.update(valves=[]), "unknown keys"),
    ],
)
def test_bad_networks_are_refused(change, message):
    spec = g.example("district")
    change(spec)
    with pytest.raises(ValueError, match=message):
        g.parse(spec)


def test_bad_json_is_refused():
    with pytest.raises(ValueError, match="not valid JSON"):
        g.parse("{buses")
    assert g.parse(json.dumps(g.example("reference"))).level["BUS1"] == "BP"


def test_out_of_service_pipes_are_left_out():
    spec = g.example("district")
    spec["pipes"][5]["in_service"] = False
    assert len(g.parse(spec).pipes) == len(spec["pipes"]) - 1


def test_the_default_roughness_follows_pandangas_and_can_be_overridden():
    spec = g.example("district")
    assert g.parse(spec).pipes[1].roughness_m == pytest.approx(0.001)
    spec["pipes"][1]["roughness_m"] = 5e-5
    assert g.parse(spec).pipes[1].roughness_m == 5e-5
