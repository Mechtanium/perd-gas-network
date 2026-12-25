"""The page of the gas network simulator, with the network and settings on the left.

The Simulation tab runs ``simulate_network`` and sets its pressures beside an
explicit spanning-tree benchmark. The Designs tab runs ``compare_designs``
over a list of pipe diameters.
"""

import json

import perdlit as pl

import gasnet
from workflow import compare_designs, simulate_network


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The results fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.1f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


# --------------------------------------------------------------------- sidebar
problem, net = None, None
with pl.sidebar:
    pl.header("Network")
    choice = pl.selectbox("Example", list(gasnet.EXAMPLES), key="example", help="Synthetic networks. Edit the JSON below to describe another network.")
    network = pl.text_area(
        "Network (JSON)",
        json.dumps(gasnet.example(choice), indent=1),
        key=f"network_{choice}",
        height=260,
        monospace=True,
        help="Buses with a level of HP, MP, BP+ or BP, pipes, loads in kW, feeders and stations. Pressures are gauge pressures in Pa.",
    )
    try:
        net = gasnet.parse(network)
    except ValueError as error:
        problem = str(error)

    pl.header("Physics")
    temperature = pl.number_input("Ground temperature (°C)", -30.0, 50.0, 10.0, 1.0, key="temperature")
    absolute = pl.checkbox(
        "Gas properties at absolute pressure",
        True,
        key="absolute",
        help="PandaNGas evaluates the gas density at the gauge pressure, which makes low-pressure gas about 40 times too light.",
    )
    upstream = pl.checkbox(
        "Reproduce PandaNGas exactly",
        False,
        key="upstream",
        help="Gauge pressures, the original friction factor and the original starting point. This mode reproduces the reference values of the PandaNGas tests.",
    )
    starts = pl.number_input("Solver starts", 1, 20, 3, 1, key="starts", help="Further starts from random flows check that the solution is unique.")

# ------------------------------------------------------------------------ page
pl.title("Gas network simulator")
pl.markdown(
    "Steady pressures and flows in a natural gas distribution network with feeders, pressure-reducing stations, "
    "pipes and loads, after **PandaNGas** by Pablo Puerto. The levels are solved from the lowest pressure upwards, "
    "with the Darcy-Weisbach pressure drop in all pipes."
)
if problem:
    pl.markdown(f"**The network cannot be used.** {problem}")

simulation_tab, design_tab = pl.tabs(["Simulation", "Designs"], key="tabs")

with simulation_tab:
    run = pl.button(
        "Simulate",
        callable=simulate_network,
        kwargs={
            "network": network,
            "ground_temperature_c": temperature,
            "absolute_pressure": absolute,
            "starts": starts,
            "upstream_protocol": upstream,
        },
        key="simulate",
        disabled=net is None,
    )
    run_line(run, "A simulation of the bundled networks takes less than one second.")

    summary = (0, "summary")
    a, b, c, d = pl.columns(4)
    a.metric("Least pressure margin (Pa)", run, field=3, fmt=".0f", where=summary)
    b.metric("Top velocity (m/s)", run, field=4, fmt=".2f", where=summary)
    c.metric("Top source loading (%)", run, field=5, fmt=".0f", where=summary)
    d.metric("Largest gap to the tree benchmark (Pa)", run, field=6, fmt=".1f", where=summary)
    pl.caption(
        "A design is feasible when the loads keep their minimum pressure, the velocities stay at or below 2 m/s and the "
        "feeders and stations stay within their limits. The tree benchmark cuts the loops and marches pipe by pipe from "
        "the sources, the simplest sensible method. It equals the full solution on a radial network, and its gap shows "
        "the effect of the loops."
    )
    pl.feed(run, fields=[7, 1, 2], labels=["Status", "Lowest load bus", "Fastest pipe"], where=summary, height=80, key="status", empty="The status appears after the run.")

    pl.subheader("Bus pressures")
    pl.feed(
        run,
        fields=[1, 2, 3, 4, 6, 7],
        labels=["Bus", "Level", "Pressure (Pa)", "Tree benchmark (Pa)", "Margin (Pa)", "Role"],
        where=(0, "bus"),
        height=260,
        key="buses",
    )
    pl.subheader("Pipes")
    pl.feed(
        run,
        fields=[1, 7, 3, 4, 5, 6],
        labels=["Pipe", "Ends", "Mass flow (kg/s)", "Velocity (m/s)", "Velocity loading (%)", "Pressure drop (Pa)"],
        where=(0, "pipe"),
        height=260,
        key="pipes",
    )
    pl.subheader("Feeders and stations")
    pl.feed(
        run,
        fields=[1, 7, 2, 3, 4, 5],
        labels=["Source", "Kind", "Level", "Mass flow (kg/s)", "Power (kW)", "Loading (%)"],
        where=(0, "source"),
        height=120,
        key="sources",
    )
    pl.subheader("Solver")
    pl.feed(
        run,
        fields=[7, 3, 4, 1, 5],
        labels=["State", "Largest scaled residual", "Spread between starts (Pa)", "Lowest level", "Gas density there (kg/m³)"],
        where=(0, "solver"),
        height=80,
        key="solver",
    )

with design_tab:
    pl.markdown(
        "Designs differ in the diameter of all pipes on one level. The capacity is the largest common factor on the "
        "loads that keeps the design feasible, and the pipe volume stands in for the material."
    )
    a, b, c = pl.columns(3)
    level = a.selectbox("Level", ["BP", "BP+", "MP", "HP"], key="level")
    diameters = b.text_input("Diameters (mm)", "50,63,80,100,125", key="diameters")
    high = c.number_input("Largest load factor", 0.1, 100.0, 5.0, 0.5, key="max_scaling")
    designs = pl.button(
        "Compare designs",
        callable=compare_designs,
        kwargs={
            "network": network,
            "level": level,
            "diameters_mm": diameters,
            "ground_temperature_c": temperature,
            "absolute_pressure": absolute,
            "max_scaling": high,
        },
        key="compare",
        disabled=net is None,
    )
    run_line(designs, "A comparison of five designs of the district takes about one second.")
    count = len([part for part in diameters.split(",") if part.strip()])
    pl.progress(designs, total=max(count, 1), field=0)
    pl.line_chart(designs, x=1, y=5, labels=["Diameter (mm)", "Capacity (load factor)"], legend=["Capacity"], height=240, key="capacity")
    pl.line_chart(designs, x=1, y=2, labels=["Diameter (mm)", "Least pressure margin (Pa)"], legend=["Margin"], height=240, key="margin")
    pl.feed(
        designs,
        fields=[1, 7, 2, 3, 4, 5, 6],
        labels=["Diameter (mm)", "Status", "Least margin (Pa)", "Top velocity (m/s)", "Top source loading (%)", "Capacity", "Pipe volume (m³)"],
        height=220,
        key="designs",
    )

pl.caption(
    "The networks are synthetic. The district is invented for this workflow and the reference network comes from the "
    "tests of PandaNGas (Apache-2.0). The gas is modelled as methane."
)
