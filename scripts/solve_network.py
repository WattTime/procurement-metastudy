# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Solves optimal operation and capacity for a network with the option to
iteratively optimize while updating line reactances.

This script is used for optimizing the electrical network as well as the
sector coupled network.

Description
-----------

Total annual system costs are minimised with PyPSA. The full formulation of the
linear optimal power flow (plus investment planning
is provided in the
`documentation of PyPSA <https://pypsa.readthedocs.io/en/latest/optimal_power_flow.html#linear-optimal-power-flow>`_.

The optimization is based on the :func:`network.optimize` function.
Additionally, some extra constraints specified in :mod:`solve_network` are added.

.. note::

    The rules ``solve_elec_networks`` and ``solve_sector_networks`` run
    the workflow for all scenarios in the configuration file (``scenario:``)
    based on the rule :mod:`solve_network`.
"""

import importlib
import logging
import os
import re
import sys
from functools import partial
from typing import Any

import country_converter as coco
import linopy
import numpy as np
import pandas as pd
import pypsa
import xarray as xr
import yaml
from pypsa.descriptors import get_activity_mask
from pypsa.descriptors import get_switchable_as_dense as get_as_dense

from scripts._benchmark import memory_logger
from scripts._helpers import (
    PYPSA_V1,
    configure_logging,
    get,
    set_scenario_config,
    update_config_from_wildcards,
)
from scripts.calc_emissions_signals import (
    get_data,
    flow_trace,
    calc_mber,
    calc_moer,
    calc_aer,
)

cc = coco.CountryConverter()

logger = logging.getLogger(__name__)
pypsa.pf.logger.setLevel(logging.WARNING)


class ObjectiveValueError(Exception):
    pass


def add_land_use_constraint_perfect(n: pypsa.Network) -> None:
    """
    Add global constraints for tech capacity limit.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance

    Returns
    -------
    pypsa.Network
        Network with added land use constraints
    """
    logger.info("Add land-use constraint for perfect foresight")

    def compress_series(s):
        def process_group(group):
            if group.nunique() == 1:
                return pd.Series(group.iloc[0], index=[None])
            else:
                return group

        return s.groupby(level=[0, 1]).apply(process_group)

    def new_index_name(t):
        # Convert all elements to string and filter out None values
        parts = [str(x) for x in t if x is not None]
        # Join with space, but use a dash for the last item if not None
        return " ".join(parts[:2]) + (f"-{parts[-1]}" if len(parts) > 2 else "")

    def check_p_min_p_max(p_nom_max):
        p_nom_min = n.generators[ext_i].groupby(grouper).sum().p_nom_min
        p_nom_min = p_nom_min.reindex(p_nom_max.index)
        check = (
            p_nom_min.groupby(level=[0, 1]).sum()
            > p_nom_max.groupby(level=[0, 1]).min()
        )
        if check.sum():
            logger.warning(
                f"summed p_min_pu values at node larger than technical potential {check[check].index}"
            )

    grouper = [n.generators.carrier, n.generators.bus, n.generators.build_year]
    ext_i = n.generators.p_nom_extendable
    # get technical limit per node and investment period
    p_nom_max = n.generators[ext_i].groupby(grouper).min().p_nom_max
    # drop carriers without tech limit
    p_nom_max = p_nom_max[~p_nom_max.isin([np.inf, np.nan])]
    # carrier
    carriers = p_nom_max.index.get_level_values(0).unique()
    gen_i = n.generators[(n.generators.carrier.isin(carriers)) & (ext_i)].index
    n.generators.loc[gen_i, "p_nom_min"] = 0
    # check minimum capacities
    check_p_min_p_max(p_nom_max)
    # drop multi entries in case p_nom_max stays constant in different periods
    # p_nom_max = compress_series(p_nom_max)
    # adjust name to fit syntax of nominal constraint per bus
    df = p_nom_max.reset_index()
    df["name"] = df.apply(
        lambda row: f"nom_max_{row['carrier']}"
        + (f"_{row['build_year']}" if row["build_year"] is not None else ""),
        axis=1,
    )

    for name in df.name.unique():
        df_carrier = df[df.name == name]
        bus = df_carrier.bus
        n.buses.loc[bus, name] = df_carrier.p_nom_max.values


def add_land_use_constraint(n: pypsa.Network, planning_horizons: str) -> None:
    """
    Add land use constraints for renewable energy potential.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance
    planning_horizons : str
        The planning horizon year as string

    Returns
    -------
    pypsa.Network
        Modified PyPSA network with constraints added
    """
    # warning: this will miss existing offwind which is not classed AC-DC and has carrier 'offwind'

    for carrier in [
        "solar",
        "solar rooftop",
        "solar-hsat",
        "onwind",
        "offwind-ac",
        "offwind-dc",
        "offwind-float",
    ]:
        ext_i = (n.generators.carrier == carrier) & ~n.generators.p_nom_extendable
        grouper = n.generators.loc[ext_i].index.str.replace(
            f" {carrier}.*$", "", regex=True
        )
        existing = n.generators.loc[ext_i, "p_nom"].groupby(grouper).sum()
        existing.index += f" {carrier}-{planning_horizons}"
        n.generators.loc[existing.index, "p_nom_max"] -= existing

    # check if existing capacities are larger than technical potential
    existing_large = n.generators[
        n.generators["p_nom_min"] > n.generators["p_nom_max"]
    ].index
    if len(existing_large):
        logger.warning(
            f"Existing capacities larger than technical potential for {existing_large},\
                        adjust technical potential to existing capacities"
        )
        n.generators.loc[existing_large, "p_nom_max"] = n.generators.loc[
            existing_large, "p_nom_min"
        ]

    n.generators["p_nom_max"] = n.generators["p_nom_max"].clip(lower=0)


def add_solar_potential_constraints(n: pypsa.Network, config: dict) -> None:
    """
    Add constraint to make sure the sum capacity of all solar technologies (fixed, tracking, ets. ) is below the region potential.

    Example:
    ES1 0: total solar potential is 10 GW, meaning:
           solar potential : 10 GW
           solar-hsat potential : 8 GW (solar with single axis tracking is assumed to have higher land use)
    The constraint ensures that:
           solar_p_nom + solar_hsat_p_nom * 1.13 <= 10 GW
    """
    land_use_factors = {
        "solar-hsat": config["renewable"]["solar"]["capacity_per_sqkm"]
        / config["renewable"]["solar-hsat"]["capacity_per_sqkm"],
    }
    rename = {} if PYPSA_V1 else {"Generator-ext": "Generator"}

    solar_carriers = ["solar", "solar-hsat"]
    solar = n.generators[
        n.generators.carrier.isin(solar_carriers) & n.generators.p_nom_extendable
    ].index

    solar_today = n.generators[
        (n.generators.carrier == "solar")
        & (n.generators.p_nom_extendable)
        & ~n.generators.p_nom_max.isin([np.inf, np.nan])
    ].index
    solar_hsat = n.generators[(n.generators.carrier == "solar-hsat")].index

    if solar.empty:
        return

    land_use = pd.DataFrame(1, index=solar, columns=["land_use_factor"])
    for carrier, factor in land_use_factors.items():
        land_use = land_use.apply(
            lambda x: (x * factor) if carrier in x.name else x, axis=1
        )

    location = pd.Series(n.buses.index, index=n.buses.index)
    ggrouper = n.generators.loc[solar].bus
    rhs = (
        n.generators.loc[solar_today, "p_nom_max"]
        .groupby(n.generators.loc[solar_today].bus.map(location))
        .sum()
        - n.generators.loc[solar_hsat, "p_nom"]
        .groupby(n.generators.loc[solar_hsat].bus.map(location))
        .sum()
        * land_use_factors["solar-hsat"]
    ).clip(lower=0)

    lhs = (
        (n.model["Generator-p_nom"].rename(rename).loc[solar] * land_use.squeeze())
        .groupby(ggrouper)
        .sum()
    )

    logger.info("Adding solar potential constraint.")
    n.model.add_constraints(lhs <= rhs, name="solar_potential")


def add_co2_sequestration_limit(
    n: pypsa.Network,
    limit_dict: dict[str, float],
    planning_horizons: str | None,
) -> None:
    """
    Add a global constraint on the amount of Mt CO2 that can be sequestered.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance
    limit_dict : dict[str, float]
        CO2 sequestration potential limit constraints by year.
    planning_horizons : str, optional
        The current planning horizon year or None in perfect foresight
    """

    if not n.investment_periods.empty:
        nyears = n.snapshot_weightings.groupby(level="period").generators.sum() / 8760
        periods = n.investment_periods
        limit = pd.Series(
            {period: nyears[period] * get(limit_dict, period) for period in periods}
        )
        limit.index = limit.index.map(lambda s: f"co2_sequestration_limit-{s}")
        names = limit.index
    else:
        nyears = n.snapshot_weightings.generators.sum() / 8760
        limit = get(limit_dict, int(planning_horizons)) * nyears
        periods = np.nan
        names = "co2_sequestration_limit"

    n.add(
        "GlobalConstraint",
        names,
        sense=">=",
        constant=-limit * 1e6,
        type="operational_limit",
        carrier_attribute="co2 sequestered",
        investment_period=periods,
    )


def add_carbon_constraint(n: pypsa.Network, snapshots: pd.DatetimeIndex) -> None:
    glcs = n.global_constraints.query('type == "co2_atmosphere"')
    if glcs.empty:
        return
    for name, glc in glcs.iterrows():
        carattr = glc.carrier_attribute
        emissions = n.carriers.query(f"{carattr} != 0")[carattr]

        if emissions.empty:
            continue

        # stores
        bus_carrier = n.stores.bus.map(n.buses.carrier)
        stores = n.stores[bus_carrier.isin(emissions.index) & ~n.stores.e_cyclic]
        if not stores.empty:
            last = n.snapshot_weightings.reset_index().groupby("period").last()
            last_i = last.set_index([last.index, last.timestep]).index
            final_e = n.model["Store-e"].loc[last_i, stores.index]
            time_valid = int(glc.loc["investment_period"])
            time_i = pd.IndexSlice[time_valid, :]
            lhs = final_e.loc[time_i, :] - final_e.shift(snapshot=1).loc[time_i, :]

            rhs = glc.constant
            n.model.add_constraints(lhs <= rhs, name=f"GlobalConstraint-{name}")


def add_carbon_budget_constraint(n: pypsa.Network, snapshots: pd.DatetimeIndex) -> None:
    glcs = n.global_constraints.query('type == "Co2Budget"')
    if glcs.empty:
        return
    for name, glc in glcs.iterrows():
        carattr = glc.carrier_attribute
        emissions = n.carriers.query(f"{carattr} != 0")[carattr]

        if emissions.empty:
            continue

        # stores
        bus_carrier = n.stores.bus.map(n.buses.carrier)
        stores = n.stores[bus_carrier.isin(emissions.index) & ~n.stores.e_cyclic]
        if not stores.empty:
            last = n.snapshot_weightings.reset_index().groupby("period").last()
            last_i = last.set_index([last.index, last.timestep]).index
            final_e = n.model["Store-e"].loc[last_i, stores.index]
            time_valid = int(glc.loc["investment_period"])
            time_i = pd.IndexSlice[time_valid, :]
            weighting = n.investment_period_weightings.loc[time_valid, "years"]
            lhs = final_e.loc[time_i, :] * weighting

            rhs = glc.constant
            n.model.add_constraints(lhs <= rhs, name=f"GlobalConstraint-{name}")


def add_max_growth(n: pypsa.Network, opts: dict) -> None:
    """
    Add maximum growth rates for different carriers.
    """

    # take maximum yearly difference between investment periods since historic growth is per year
    factor = n.investment_period_weightings.years.max() * opts["factor"]
    for carrier in opts["max_growth"].keys():
        max_per_period = opts["max_growth"][carrier] * factor
        logger.info(
            f"set maximum growth rate per investment period of {carrier} to {max_per_period} GW."
        )
        n.carriers.loc[carrier, "max_growth"] = max_per_period * 1e3

    for carrier in opts["max_relative_growth"].keys():
        max_r_per_period = opts["max_relative_growth"][carrier]
        logger.info(
            f"set maximum relative growth per investment period of {carrier} to {max_r_per_period}."
        )
        n.carriers.loc[carrier, "max_relative_growth"] = max_r_per_period


def add_retrofit_gas_boiler_constraint(
    n: pypsa.Network, snapshots: pd.DatetimeIndex
) -> None:
    """
    Allow retrofitting of existing gas boilers to H2 boilers and impose load-following must-run condition on existing gas boilers.
    Modifies the network in place, no return value.

    n : pypsa.Network
        The PyPSA network to be modified
    snapshots : pd.DatetimeIndex
        The snapshots of the network
    """
    c = "Link"
    logger.info("Add constraint for retrofitting gas boilers to H2 boilers.")
    # existing gas boilers
    mask = n.links.carrier.str.contains("gas boiler") & ~n.links.p_nom_extendable
    gas_i = n.links[mask].index
    mask = n.links.carrier.str.contains("retrofitted H2 boiler")
    h2_i = n.links[mask].index

    n.links.loc[gas_i, "p_nom_extendable"] = True
    p_nom = n.links.loc[gas_i, "p_nom"]
    n.links.loc[gas_i, "p_nom"] = 0

    # heat profile
    cols = n.loads_t.p_set.columns[
        n.loads_t.p_set.columns.str.contains("heat")
        & ~n.loads_t.p_set.columns.str.contains("industry")
        & ~n.loads_t.p_set.columns.str.contains("agriculture")
    ]
    profile = n.loads_t.p_set[cols].div(
        n.loads_t.p_set[cols].groupby(level=0).max(), level=0
    )
    # to deal if max value is zero
    profile.fillna(0, inplace=True)
    profile.rename(columns=n.loads.bus.to_dict(), inplace=True)
    profile = profile.reindex(columns=n.links.loc[gas_i, "bus1"])
    profile.columns = gas_i

    rhs = profile.mul(p_nom)

    dispatch = n.model["Link-p"]
    active = get_activity_mask(n, c, snapshots, gas_i)
    rhs = rhs[active]
    if PYPSA_V1:
        p_gas = dispatch.sel(name=gas_i)
        p_h2 = dispatch.sel(name=h2_i)
    else:
        p_gas = dispatch.sel(Link=gas_i)
        p_h2 = dispatch.sel(Link=h2_i)

    lhs = p_gas + p_h2

    n.model.add_constraints(lhs == rhs, name="gas_retrofit")


def prepare_network(
    n: pypsa.Network,
    solve_opts: dict,
    foresight: str,
    planning_horizons: str | None,
    co2_sequestration_potential: dict[str, float],
    limit_max_growth: dict[str, Any] | None = None,
    load_shift_config: dict = {},
) -> None:
    """
    Prepare network with various constraints and modifications.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance
    solve_opts : Dict
        Dictionary of solving options containing clip_p_max_pu, load_shedding etc.
    foresight : str
        Planning foresight type ('myopic' or 'perfect')
    planning_horizons : str or None
        The current planning horizon year or None for perfect foresight
    co2_sequestration_potential : Dict[str, float]
        CO2 sequestration potential constraints by year

    Returns
    -------
    pypsa.Network
        Modified PyPSA network with added constraints
    """
    if "clip_p_max_pu" in solve_opts:
        for df in (
            n.generators_t.p_max_pu,
            n.generators_t.p_min_pu,
            n.links_t.p_max_pu,
            n.links_t.p_min_pu,
            n.storage_units_t.inflow,
        ):
            df.where(df > solve_opts["clip_p_max_pu"], other=0.0, inplace=True)

    if load_shedding := solve_opts.get("load_shedding"):
        # intersect between macroeconomic and surveybased willingness to pay
        # http://journal.frontiersin.org/article/10.3389/fenrg.2015.00055/full
        # TODO: retrieve color and nice name from config
        n.add("Carrier", "load", color="#dd2e23", nice_name="Load shedding")
        buses_i = n.buses.index
        if not np.isscalar(load_shedding):
            # TODO: do not scale via sign attribute (use Eur/MWh instead of Eur/kWh)
            load_shedding = 1e2  # Eur/kWh

        n.add(
            "Generator",
            buses_i,
            " load",
            bus=buses_i,
            carrier="load",
            sign=1e-3,  # Adjust sign to measure p and p_nom in kW instead of MW
            marginal_cost=load_shedding,  # Eur/kWh
            p_nom=1e9,  # kW
        )

    if solve_opts.get("curtailment_mode"):
        n.add("Carrier", "curtailment", color="#fedfed", nice_name="Curtailment")
        n.generators_t.p_min_pu = n.generators_t.p_max_pu
        buses_i = n.buses.query("carrier == 'AC'").index
        n.add(
            "Generator",
            buses_i,
            suffix=" curtailment",
            bus=buses_i,
            p_min_pu=-1,
            p_max_pu=0,
            marginal_cost=-0.1,
            carrier="curtailment",
            p_nom=1e6,
        )

    if solve_opts.get("noisy_costs"):
        for t in n.iterate_components():
            # if 'capital_cost' in t.df:
            #    t.df['capital_cost'] += 1e1 + 2.*(np.random.random(len(t.df)) - 0.5)
            if "marginal_cost" in t.df:
                t.df["marginal_cost"] += 1e-2 + 2e-3 * (
                    np.random.random(len(t.df)) - 0.5
                )

        for t in n.iterate_components(["Line", "Link"]):
            t.df["capital_cost"] += (
                1e-1 + 2e-2 * (np.random.random(len(t.df)) - 0.5)
            ) * t.df["length"]

    if solve_opts.get("nhours"):
        nhours = solve_opts["nhours"]
        n.set_snapshots(n.snapshots[:nhours])
        n.snapshot_weightings[:] = 8760.0 / nhours

    if load_shift_config:
        add_load_shifting(n, load_shift_config)

    if foresight == "myopic":
        add_land_use_constraint(n, planning_horizons)

    if foresight == "perfect":
        add_land_use_constraint_perfect(n)
        if limit_max_growth is not None and limit_max_growth["enable"]:
            add_max_growth(n, limit_max_growth)

    if n.stores.carrier.eq("co2 sequestered").any():
        limit_dict = co2_sequestration_potential
        add_co2_sequestration_limit(
            n, limit_dict=limit_dict, planning_horizons=planning_horizons
        )


def determine_storage_carrier(n):
    """
    Determine carriers associated with storage by:
    - Finding links connecting storage-only buses to the grid
    - Finding storage units without inflow

    The goal is to identify carriers with a net negative balance for possible exclusion.
    """

    storage_only_buses = n.buses.loc[
        n.buses.index.isin(n.stores.bus.unique()) & ~n.buses.location.isin(["EU", ""])
    ].index

    grid_buses = n.buses[n.buses.carrier.isin(["AC", "low voltage"])].index

    storage_links = n.links.loc[
        (n.links.bus0.isin(storage_only_buses) & n.links.bus1.isin(grid_buses))
        | (n.links.bus1.isin(storage_only_buses) & n.links.bus0.isin(grid_buses))
    ].carrier.unique()

    storage_units_with_inflow = (
        n.storage_units_t.inflow.sum().loc[lambda x: x != 0].index
    )
    storage_units_without_inflow = n.storage_units.loc[
        ~n.storage_units.index.isin(storage_units_with_inflow)
    ]
    storage_units = storage_units_without_inflow.carrier.unique()

    return list(storage_links) + list(storage_units)


def calculate_grid_score(
    n: pypsa.Network, include_techs: list, name: str, include_ci=False
) -> None:
    """
    Calculates the time-series grid supply score for each nodes, based on the share of energy generated by the technologies specified in include_techs.

    NOTE: This calculation reflects the generation-based score, not the consumption-based score.
    If the goal is to assess consumption, the score must be weighted by the score of imported electricity.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance
    include_techs : list
        Configuration dictionary containing solver settings
    name: str
        Name of the score (e.g. cfe, res)
    include_ci: bool
        Set if CI related generators and links are included in the score or not.

    Returns
    -------
    pypsa.Network
        Modified PyPSA network with added attribute of {name}_score in n.buses and n.buses_t
    """

    weights = n.snapshot_weightings["generators"]
    negative_carriers = determine_storage_carrier(n)
    grid_carriers = ["electricity distribution grid", "AC", "DC"]
    exclude_carriers = grid_carriers + negative_carriers

    logger.info(f"Calc grid score for {name}")

    def get_values(n, df, df_t, bus_col, include_techs, include_ci=False):
        # Map low-voltage bus to main grid bus
        grid_buses = n.buses[n.buses.carrier == "AC"].index
        low_voltage_map = (
            n.links[
                (n.links.carrier == "electricity distribution grid")
                & ~n.links.bus0.isin(grid_buses)
            ]
            .set_index("bus0")["bus1"]
            .to_dict()
        )

        # Prepare and annotate the time series data
        df_t = df_t.T.copy()
        df_t = df_t.join(df[[bus_col, "carrier"]])
        df_t["bus"] = df_t[bus_col].map(low_voltage_map).fillna(df_t[bus_col])

        # Filter out grid specific and storage carriers
        df_t = df_t[df_t["bus"].isin(grid_buses) & ~df_t.carrier.isin(exclude_carriers)]

        # Remove CI if include_ci is False
        if not include_ci and "ci" in df.columns:
            remain_index = df[df["ci"].isin([np.NaN, ""])].index
            df_t = df_t[df_t.index.isin(remain_index)]

        # Aggregate values for included technologies and all carriers
        df_t_clean = (
            df_t[df_t.carrier.isin(include_techs)].groupby("bus")[n.snapshots].sum().T
        )
        df_t_all = df_t.groupby("bus")[n.snapshots].sum().T

        return df_t_clean, df_t_all

    df_gen_clean, df_gen_total = get_values(
        n, n.generators, n.generators_t.p, "bus", include_techs, include_ci=include_ci
    )
    df_link_clean, df_link_total = get_values(
        n, n.links, n.links_t.p1, "bus1", include_techs, include_ci=include_ci
    )
    df_sus_clean, df_sus_total = get_values(
        n,
        n.storage_units,
        n.storage_units_t.p_dispatch,
        "bus",
        include_techs,
        include_ci=include_ci,
    )

    n.buses_t[f"{name}_p"] = (
        pd.concat([df_gen_clean, -df_link_clean, df_sus_clean], axis=1)
        .T.groupby(level=0)
        .sum()
        .T
    )
    all_p = (
        pd.concat([df_gen_total, -df_link_total, df_sus_total], axis=1)
        .T.groupby(level=0)
        .sum()
        .T
    )

    n.buses_t[f"{name}_all_p"] = all_p
    n.buses_t[f"{name}_score"] = n.buses_t[f"{name}_p"] / all_p
    n.buses[f"{name}_score"] = (weights @ n.buses_t[f"{name}_p"]) / (weights @ all_p)

    if n.buses_t[f"{name}_score"].empty:
        grid_buses = n.buses[n.buses.carrier == "AC"].index
        n.buses_t[f"{name}_p"] = pd.DataFrame(0, index=n.snapshots, columns=grid_buses)
        n.buses_t[f"{name}_score"] = pd.DataFrame(
            0, index=n.snapshots, columns=grid_buses
        )
        n.buses_t[f"{name}_lvl_score"] = pd.DataFrame(
            0, index=n.snapshots, columns=grid_buses
        )
        logger.info(f"{name}_score currently is empty")
        return
    else:
        global_score = round(
            (weights @ n.buses_t[f"{name}_p"]).sum() / (weights @ all_p).sum() * 100, 2
        )
        global_gen = round((weights @ n.buses_t[f"{name}_p"]).sum() / 1e6, 2)
        logger.info(
            f"The average {name}_score is: {global_score}% and {global_gen} TWh"
        )

    # ===================== Add impact of interconnection =====================
    # =========================================================================

    def process_time_series(df, static_df, carrier=None, source_bus="bus0"):
        if carrier:
            df = df.loc[:, static_df.carrier == carrier]

        clipped_df = df.clip(lower=0).copy()

        dest_bus = "bus0" if source_bus == "bus1" else "bus1"

        clipped_df.columns = pd.MultiIndex.from_tuples(
            [
                (static_df.loc[col, source_bus], static_df.loc[col, dest_bus])
                for col in clipped_df.columns
            ],
            names=["source", "dest"],
        )

        return clipped_df

    # Process lines and links
    line_imp_subsetA = process_time_series(n.lines_t.p1, n.lines)
    line_imp_subsetB = process_time_series(n.lines_t.p0, n.lines, source_bus="bus1")
    links_imp_subsetA = process_time_series(n.links_t.p1, n.links, carrier="DC")
    links_imp_subsetB = process_time_series(
        n.links_t.p0, n.links, carrier="DC", source_bus="bus1"
    )

    df = pd.concat(
        [line_imp_subsetA, line_imp_subsetB, links_imp_subsetA, links_imp_subsetB],
        axis=1,
    )
    df = df.T.groupby(["source", "dest"]).sum().T

    clean_import = (
        df.T.mul(n.buses_t[f"{name}_score"].T, level=0).groupby("dest").sum().T
    )
    all_import = df.T.groupby("dest").sum().T

    n.buses_t[f"{name}_lvl_score"] = (n.buses_t[f"{name}_p"] + clean_import) / (
        n.buses_t[f"{name}_all_p"] + all_import
    )
    n.buses[f"{name}_lvl_score"] = (
        weights @ (n.buses_t[f"{name}_p"] + clean_import)
    ) / (weights @ (n.buses_t[f"{name}_all_p"] + all_import))


def add_CCL_constraints(
    n: pypsa.Network, config: dict, planning_horizons: str | None
) -> None:
    """
    Add CCL (country & carrier limit) constraint to the network.

    Add minimum and maximum levels of generator nominal capacity per carrier
    for individual countries. Opts and path for agg_p_nom_minmax.csv must be defined
    in config.yaml. Default file is available at data/agg_p_nom_minmax.csv.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance
    config : dict
        Configuration dictionary
    planning_horizons : str, optional
        The current planning horizon year or None in perfect foresight

    Example
    -------
    scenario:
        opts: [Co2L-CCL-24h]
    electricity:
        agg_p_nom_limits: data/agg_p_nom_minmax.csv
    """

    assert (
        planning_horizons is not None
    ), "add_CCL_constraints are not implemented for perfect foresight, yet"

    agg_p_nom_minmax = pd.read_csv(
        config["solving"]["agg_p_nom_limits"]["file"], index_col=[0, 1], header=[0, 1]
    )[planning_horizons]
    logger.info("Adding generation capacity constraints per carrier and country")
    p_nom = n.model["Generator-p_nom"]

    gens = n.generators.query("p_nom_extendable")

    if not PYPSA_V1:
        gens = gens.rename_axis(index="Generator-ext")

    if config["solving"]["agg_p_nom_limits"]["agg_offwind"]:
        rename_offwind = {
            "offwind-ac": "offwind-all",
            "offwind-dc": "offwind-all",
            "offwind-float": "offwind-all",
            "offwind": "offwind-all",
        }
        gens = gens.replace(rename_offwind)
    if config["solving"]["agg_p_nom_limits"]["agg_solar"]:
        rename_solar = {
            "solar": "solar-all",
            "solar-hsat": "solar-all",
            "solar rooftop": "solar-all",
        }
        gens = gens.replace(rename_solar)
    grouper = pd.concat([gens.bus.map(n.buses.country), gens.carrier], axis=1)
    lhs = p_nom.groupby(grouper).sum().rename(bus="country")

    if config["solving"]["agg_p_nom_limits"]["include_existing"]:
        gens_cst = n.generators.query("~p_nom_extendable").rename_axis(
            index="Generator-cst"
        )
        gens_cst = gens_cst[
            (gens_cst["build_year"] + gens_cst["lifetime"]) >= int(planning_horizons)
        ]
        if config["solving"]["agg_p_nom_limits"]["agg_offwind"]:
            gens_cst = gens_cst.replace(rename_offwind)
        if config["solving"]["agg_p_nom_limits"]["agg_solar"]:
            gens_cst = gens_cst.replace(rename_solar)
        rhs_cst = (
            pd.concat(
                [gens_cst.bus.map(n.buses.country), gens_cst[["carrier", "p_nom"]]],
                axis=1,
            )
            .groupby(["bus", "carrier"])
            .sum()
        )
        rhs_cst.index = rhs_cst.index.rename({"bus": "country"})
        rhs_min = agg_p_nom_minmax["min"].dropna()
        idx_min = rhs_min.index.join(rhs_cst.index, how="left")
        rhs_min = rhs_min.reindex(idx_min).fillna(0)
        rhs = (rhs_min - rhs_cst.reindex(idx_min).fillna(0).p_nom).dropna()
        rhs[rhs < 0] = 0
        minimum = xr.DataArray(rhs).rename(dim_0="group")
    else:
        minimum = xr.DataArray(agg_p_nom_minmax["min"].dropna()).rename(dim_0="group")

    index = minimum.indexes["group"].intersection(lhs.indexes["group"])
    if not index.empty:
        n.model.add_constraints(
            lhs.sel(group=index) >= minimum.loc[index], name="agg_p_nom_min"
        )

    if config["solving"]["agg_p_nom_limits"]["include_existing"]:
        rhs_max = agg_p_nom_minmax["max"].dropna()
        idx_max = rhs_max.index.join(rhs_cst.index, how="left")
        rhs_max = rhs_max.reindex(idx_max).fillna(0)
        rhs = (rhs_max - rhs_cst.reindex(idx_max).fillna(0).p_nom).dropna()
        rhs[rhs < 0] = 0
        maximum = xr.DataArray(rhs).rename(dim_0="group")
    else:
        maximum = xr.DataArray(agg_p_nom_minmax["max"].dropna()).rename(dim_0="group")

    index = maximum.indexes["group"].intersection(lhs.indexes["group"])
    if not index.empty:
        n.model.add_constraints(
            lhs.sel(group=index) <= maximum.loc[index], name="agg_p_nom_max"
        )


def add_EQ_constraints(n, o, scaling=1e-1):
    """
    Add equity constraints to the network.

    Currently this is only implemented for the electricity sector only.

    Opts must be specified in the config.yaml.

    Parameters
    ----------
    n : pypsa.Network
    o : str

    Example
    -------
    scenario:
        opts: [Co2L-EQ0.7-24h]

    Require each country or node to on average produce a minimal share
    of its total electricity consumption itself. Example: EQ0.7c demands each country
    to produce on average at least 70% of its consumption; EQ0.7 demands
    each node to produce on average at least 70% of its consumption.
    """
    # TODO: Generalize to cover myopic and other sectors?
    float_regex = r"[0-9]*\.?[0-9]+"
    level = float(re.findall(float_regex, o)[0])
    if o[-1] == "c":
        ggrouper = n.generators.bus.map(n.buses.country)
        lgrouper = n.loads.bus.map(n.buses.country)
        sgrouper = n.storage_units.bus.map(n.buses.country)
    else:
        ggrouper = n.generators.bus
        lgrouper = n.loads.bus
        sgrouper = n.storage_units.bus
    load = (
        n.snapshot_weightings.generators
        @ n.loads_t.p_set.groupby(lgrouper, axis=1).sum()
    )
    inflow = (
        n.snapshot_weightings.stores
        @ n.storage_units_t.inflow.groupby(sgrouper, axis=1).sum()
    )
    inflow = inflow.reindex(load.index).fillna(0.0)
    rhs = scaling * (level * load - inflow)
    p = n.model["Generator-p"]
    lhs_gen = (
        (p * (n.snapshot_weightings.generators * scaling))
        .groupby(ggrouper.to_xarray())
        .sum()
        .sum("snapshot")
    )
    # TODO: double check that this is really needed, why do have to subtract the spillage
    if not n.storage_units_t.inflow.empty:
        spillage = n.model["StorageUnit-spill"]
        lhs_spill = (
            (spillage * (-n.snapshot_weightings.stores * scaling))
            .groupby(sgrouper.to_xarray())
            .sum()
            .sum("snapshot")
        )
        lhs = lhs_gen + lhs_spill
    else:
        lhs = lhs_gen
    n.model.add_constraints(lhs >= rhs, name="equity_min")


def add_BAU_constraints(n: pypsa.Network, config: dict) -> None:
    """
    Add business-as-usual (BAU) constraints for minimum capacities.

    Parameters
    ----------
    n : pypsa.Network
        PyPSA network instance
    config : dict
        Configuration dictionary containing BAU minimum capacities
    """
    mincaps = pd.Series(config["electricity"]["BAU_mincapacities"])
    p_nom = n.model["Generator-p_nom"]
    ext_i = n.generators.query("p_nom_extendable")
    ext_carrier_i = xr.DataArray(ext_i.carrier)
    if not PYPSA_V1:
        ext_carrier_i = ext_carrier_i.rename_axis("Generator-ext")
    lhs = p_nom.groupby(ext_carrier_i).sum()
    rhs = mincaps[lhs.indexes["carrier"]].rename_axis("carrier")
    n.model.add_constraints(lhs >= rhs, name="bau_mincaps")


# TODO: think about removing or make per country
def add_SAFE_constraints(n, config):
    """
    Add a capacity reserve margin of a certain fraction above the peak demand.
    Renewable generators and storage do not contribute. Ignores network.

    Parameters
    ----------
        n : pypsa.Network
        config : dict

    Example
    -------
    config.yaml requires to specify opts:

    scenario:
        opts: [Co2L-SAFE-24h]
    electricity:
        SAFE_reservemargin: 0.1
    Which sets a reserve margin of 10% above the peak demand.
    """
    peakdemand = n.loads_t.p_set.sum(axis=1).max()
    margin = 1.0 + config["electricity"]["SAFE_reservemargin"]
    reserve_margin = peakdemand * margin
    conventional_carriers = config["electricity"]["conventional_carriers"]  # noqa: F841
    ext_gens_i = n.generators.query(
        "carrier in @conventional_carriers & p_nom_extendable"
    ).index
    p_nom = n.model["Generator-p_nom"].loc[ext_gens_i]
    lhs = p_nom.sum()
    exist_conv_caps = n.generators.query(
        "~p_nom_extendable & carrier in @conventional_carriers"
    ).p_nom.sum()
    rhs = reserve_margin - exist_conv_caps
    n.model.add_constraints(lhs >= rhs, name="safe_mintotalcap")


def add_operational_reserve_margin(n, sns, config):
    """
    Build reserve margin constraints based on the formulation given in
    https://genxproject.github.io/GenX/dev/core/#Reserves.

    Parameters
    ----------
        n : pypsa.Network
        sns: pd.DatetimeIndex
        config : dict

    Example:
    --------
    config.yaml requires to specify operational_reserve:
    operational_reserve: # like https://genxproject.github.io/GenX/dev/core/#Reserves
        activate: true
        epsilon_load: 0.02 # percentage of load at each snapshot
        epsilon_vres: 0.02 # percentage of VRES at each snapshot
        contingency: 400000 # MW
    """
    reserve_config = config["electricity"]["operational_reserve"]
    EPSILON_LOAD = reserve_config["epsilon_load"]
    EPSILON_VRES = reserve_config["epsilon_vres"]
    CONTINGENCY = reserve_config["contingency"]

    # Reserve Variables
    n.model.add_variables(
        0, np.inf, coords=[sns, n.generators.index], name="Generator-r"
    )
    reserve = n.model["Generator-r"]
    summed_reserve = reserve.sum("Generator")

    # Share of extendable renewable capacities
    ext_i = n.generators.query("p_nom_extendable").index
    vres_i = n.generators_t.p_max_pu.columns
    if not ext_i.empty and not vres_i.empty:
        capacity_factor = n.generators_t.p_max_pu[vres_i.intersection(ext_i)]
        p_nom_vres = n.model["Generator-p_nom"].loc[vres_i.intersection(ext_i)]
        if not PYPSA_V1:
            p_nom_vres = p_nom_vres.rename({"Generator-ext": "Generator"})
        lhs = summed_reserve + (
            p_nom_vres * (-EPSILON_VRES * xr.DataArray(capacity_factor))
        ).sum("Generator")

        # Total demand per t
        demand = get_as_dense(n, "Load", "p_set").sum(axis=1)

        # VRES potential of non extendable generators
        capacity_factor = n.generators_t.p_max_pu[vres_i.difference(ext_i)]
        renewable_capacity = n.generators.p_nom[vres_i.difference(ext_i)]
        potential = (capacity_factor * renewable_capacity).sum(axis=1)

        # Right-hand-side
        rhs = EPSILON_LOAD * demand + EPSILON_VRES * potential + CONTINGENCY

        n.model.add_constraints(lhs >= rhs, name="reserve_margin")

    # additional constraint that capacity is not exceeded
    gen_i = n.generators.index
    ext_i = n.generators.query("p_nom_extendable").index
    fix_i = n.generators.query("not p_nom_extendable").index

    dispatch = n.model["Generator-p"]
    reserve = n.model["Generator-r"]

    capacity_variable = n.model["Generator-p_nom"]
    if not PYPSA_V1:
        capacity_variable = capacity_variable.rename({"Generator-ext": "Generator"})
    capacity_fixed = n.generators.p_nom[fix_i]

    p_max_pu = get_as_dense(n, "Generator", "p_max_pu")

    lhs = dispatch + reserve - capacity_variable * xr.DataArray(p_max_pu[ext_i])

    rhs = (p_max_pu[fix_i] * capacity_fixed).reindex(columns=gen_i, fill_value=0)

    n.model.add_constraints(lhs <= rhs, name="Generator-p-reserve-upper")


def add_TES_energy_to_power_ratio_constraints(n: pypsa.Network) -> None:
    """
    Add TES constraints to the network.

    For each TES storage unit, enforce:
        Store-e_nom - etpr * Link-p_nom == 0

    Parameters
    ----------
    n : pypsa.Network
        A PyPSA network with TES and heating sectors enabled.

    Raises
    ------
    ValueError
        If no valid TES storage or charger links are found.
    RuntimeError
        If the TES storage and charger indices do not align.
    """
    indices_charger_p_nom_extendable = n.links.index[
        n.links.index.str.contains("water tanks charger|water pits charger")
        & n.links.p_nom_extendable
    ]
    indices_stores_e_nom_extendable = n.stores.index[
        n.stores.index.str.contains("water tanks|water pits")
        & n.stores.e_nom_extendable
    ]

    if indices_charger_p_nom_extendable.empty or indices_stores_e_nom_extendable.empty:
        raise ValueError(
            "No valid extendable charger links or stores found for TES energy to power constraints."
        )

    energy_to_power_ratio_values = n.links.loc[
        indices_charger_p_nom_extendable, "energy to power ratio"
    ].values

    linear_expr_list = []
    for charger, tes, energy_to_power_value in zip(
        indices_charger_p_nom_extendable,
        indices_stores_e_nom_extendable,
        energy_to_power_ratio_values,
    ):
        charger_var = n.model["Link-p_nom"].loc[charger]
        if not tes == charger.replace(" charger", ""):
            # e.g. "DE0 0 urban central water tanks charger-2050" -> "DE0 0 urban central water tanks-2050"
            raise RuntimeError(
                f"Charger {charger} and TES {tes} do not match. "
                "Ensure that the charger and TES are in the same location and refer to the same technology."
            )
        store_var = n.model["Store-e_nom"].loc[tes]
        linear_expr = store_var - energy_to_power_value * charger_var
        linear_expr_list.append(linear_expr)

    # Merge the individual expressions
    dim = "Store-ext, Link-ext" if PYPSA_V1 else "name"
    merged_expr = linopy.expressions.merge(
        linear_expr_list, dim=dim, cls=type(linear_expr_list[0])
    )

    n.model.add_constraints(merged_expr == 0, name="TES_energy_to_power_ratio")


def add_TES_charger_ratio_constraints(n: pypsa.Network) -> None:
    """
    Add TES charger ratio constraints.

    For each TES unit, enforce:
        Link-p_nom(charger) - efficiency * Link-p_nom(discharger) == 0

    Parameters
    ----------
    n : pypsa.Network
        A PyPSA network with TES and heating sectors enabled.

    Raises
    ------
    ValueError
        If no valid TES discharger or charger links are found.
    RuntimeError
        If the charger and discharger indices do not align.
    """
    indices_charger_p_nom_extendable = n.links.index[
        n.links.index.str.contains(
            "water tanks charger|water pits charger|aquifer thermal energy storage charger"
        )
        & n.links.p_nom_extendable
    ]
    indices_discharger_p_nom_extendable = n.links.index[
        n.links.index.str.contains(
            "water tanks discharger|water pits discharger|aquifer thermal energy storage discharger"
        )
        & n.links.p_nom_extendable
    ]

    if (
        indices_charger_p_nom_extendable.empty
        or indices_discharger_p_nom_extendable.empty
    ):
        raise ValueError(
            "No valid extendable TES discharger or charger links found for TES charger ratio constraints."
        )

    for charger, discharger in zip(
        indices_charger_p_nom_extendable, indices_discharger_p_nom_extendable
    ):
        if not charger.replace(" charger", " ") == discharger.replace(
            " discharger", " "
        ):
            # e.g. "DE0 0 urban central water tanks charger-2050" -> "DE0 0 urban central water tanks-2050"
            raise RuntimeError(
                f"Charger {charger} and discharger {discharger} do not match. "
                "Ensure that the charger and discharger are in the same location and refer to the same technology."
            )

    eff_discharger = n.links.efficiency[indices_discharger_p_nom_extendable].values
    lhs = (
        n.model["Link-p_nom"].loc[indices_charger_p_nom_extendable]
        - n.model["Link-p_nom"].loc[indices_discharger_p_nom_extendable]
        * eff_discharger
    )

    n.model.add_constraints(lhs == 0, name="TES_charger_ratio")


def add_battery_constraints(n):
    """
    Add constraint ensuring that charger = discharger, i.e.
    1 * charger_size - efficiency * discharger_size = 0
    """
    if not n.links.p_nom_extendable.any():
        return

    discharger_bool = n.links.index.str.contains("battery discharger")
    charger_bool = n.links.index.str.contains("battery charger")

    dischargers_ext = n.links[discharger_bool].query("p_nom_extendable").index
    chargers_ext = n.links[charger_bool].query("p_nom_extendable").index

    eff = n.links.efficiency[dischargers_ext].values
    lhs = (
        n.model["Link-p_nom"].loc[chargers_ext]
        - n.model["Link-p_nom"].loc[dischargers_ext] * eff
    )

    n.model.add_constraints(lhs == 0, name="Link-charger_ratio")


def add_lossy_bidirectional_link_constraints(n):
    if not n.links.p_nom_extendable.any() or not any(n.links.get("reversed", [])):
        return

    carriers = n.links.loc[n.links.reversed, "carrier"].unique()  # noqa: F841
    backwards = n.links.query(
        "carrier in @carriers and p_nom_extendable and reversed"
    ).index
    forwards = backwards.str.replace("-reversed", "")
    lhs = n.model["Link-p_nom"].loc[backwards]
    rhs = n.model["Link-p_nom"].loc[forwards]
    n.model.add_constraints(lhs == rhs, name="Link-bidirectional_sync")


def add_chp_constraints(n):
    electric = (
        n.links.index.str.contains("urban central")
        & n.links.index.str.contains("CHP")
        & n.links.index.str.contains("electric")
    )
    heat = (
        n.links.index.str.contains("urban central")
        & n.links.index.str.contains("CHP")
        & n.links.index.str.contains("heat")
    )

    electric_ext = n.links[electric].query("p_nom_extendable").index
    heat_ext = n.links[heat].query("p_nom_extendable").index

    electric_fix = n.links[electric].query("~p_nom_extendable").index
    heat_fix = n.links[heat].query("~p_nom_extendable").index

    p = n.model["Link-p"]  # dimension: [time, link]

    # output ratio between heat and electricity and top_iso_fuel_line for extendable
    if not electric_ext.empty:
        p_nom = n.model["Link-p_nom"]

        lhs = (
            p_nom.loc[electric_ext]
            * (n.links.p_nom_ratio * n.links.efficiency)[electric_ext].values
            - p_nom.loc[heat_ext] * n.links.efficiency[heat_ext].values
        )
        n.model.add_constraints(lhs == 0, name="chplink-fix_p_nom_ratio")

        rename = {} if PYPSA_V1 else {"Link-ext": "Link"}
        lhs = (
            p.loc[:, electric_ext]
            + p.loc[:, heat_ext]
            - p_nom.rename(rename).loc[electric_ext]
        )
        n.model.add_constraints(lhs <= 0, name="chplink-top_iso_fuel_line_ext")

    # top_iso_fuel_line for fixed
    if not electric_fix.empty:
        lhs = p.loc[:, electric_fix] + p.loc[:, heat_fix]
        rhs = n.links.p_nom[electric_fix]
        n.model.add_constraints(lhs <= rhs, name="chplink-top_iso_fuel_line_fix")

    # back-pressure
    if not electric.empty:
        lhs = (
            p.loc[:, heat] * (n.links.efficiency[heat] * n.links.c_b[electric].values)
            - p.loc[:, electric] * n.links.efficiency[electric]
        )
        n.model.add_constraints(lhs <= rhs, name="chplink-backpressure")


def add_pipe_retrofit_constraint(n):
    """
    Add constraint for retrofitting existing CH4 pipelines to H2 pipelines.
    """
    if "reversed" not in n.links.columns:
        n.links["reversed"] = False
    gas_pipes_i = n.links.query(
        "carrier == 'gas pipeline' and p_nom_extendable and ~reversed"
    ).index
    h2_retrofitted_i = n.links.query(
        "carrier == 'H2 pipeline retrofitted' and p_nom_extendable and ~reversed"
    ).index

    if h2_retrofitted_i.empty or gas_pipes_i.empty:
        return

    p_nom = n.model["Link-p_nom"]

    CH4_per_H2 = 1 / n.config["sector"]["H2_retrofit_capacity_per_CH4"]
    lhs = p_nom.loc[gas_pipes_i] + CH4_per_H2 * p_nom.loc[h2_retrofitted_i]
    rhs = n.links.p_nom[gas_pipes_i]
    if not PYPSA_V1:
        rhs = rhs.rename_axis("Link-ext")

    n.model.add_constraints(lhs == rhs, name="Link-pipe_retrofit")


def add_flexible_egs_constraint(n):
    """
    Upper bounds the charging capacity of the geothermal reservoir according to
    the well capacity.
    """
    well_index = n.links.loc[n.links.carrier == "geothermal heat"].index
    storage_index = n.storage_units.loc[
        n.storage_units.carrier == "geothermal heat"
    ].index

    p_nom_rhs = n.model["Link-p_nom"].loc[well_index]
    p_nom_lhs = n.model["StorageUnit-p_nom"].loc[storage_index]

    n.model.add_constraints(
        p_nom_lhs <= p_nom_rhs,
        name="upper_bound_charging_capacity_of_geothermal_reservoir",
    )


def add_import_limit_constraint(n: pypsa.Network, sns: pd.DatetimeIndex):
    """
    Add constraint for limiting green energy imports (synthetic and biomass).
    Does not include fossil fuel imports.
    """

    nyears = n.snapshot_weightings.generators.sum() / 8760

    import_links = n.links.loc[n.links.carrier.str.contains("import")].index
    import_gens = n.generators.loc[n.generators.carrier.str.contains("import")].index

    limit = n.config["sector"]["imports"]["limit"]
    limit_sense = n.config["sector"]["imports"]["limit_sense"]

    if (import_links.empty and import_gens.empty) or not np.isfinite(limit):
        return

    weightings = n.snapshot_weightings.loc[sns, "generators"]

    # everything needs to be in MWh_fuel
    eff = n.links.loc[import_links, "efficiency"]

    p_gens = n.model["Generator-p"].loc[sns, import_gens]
    p_links = n.model["Link-p"].loc[sns, import_links]

    lhs = (p_gens * weightings).sum() + (p_links * eff * weightings).sum()

    rhs = limit * 1e6 * nyears

    n.model.add_constraints(lhs, limit_sense, rhs, name="import_limit")


def add_co2_atmosphere_constraint(n, snapshots):
    glcs = n.global_constraints[n.global_constraints.type == "co2_atmosphere"]

    if glcs.empty:
        return
    for name, glc in glcs.iterrows():
        carattr = glc.carrier_attribute
        emissions = n.carriers.query(f"{carattr} != 0")[carattr]

        if emissions.empty:
            continue

        # stores
        bus_carrier = n.stores.bus.map(n.buses.carrier)
        stores = n.stores[bus_carrier.isin(emissions.index) & ~n.stores.e_cyclic]
        if not stores.empty:
            last_i = snapshots[-1]
            lhs = n.model["Store-e"].loc[last_i, stores.index]
            rhs = glc.constant

            n.model.add_constraints(lhs <= rhs, name=f"GlobalConstraint-{name}")


def res_capacity_constraints(n):
    """
    Restrict the deployment of renewable capacities for the same carrier within the same buses.
    """
    rename = {"Generator-ext": "Generator"}
    ci = n.config["procurement"]["ci"]
    ci_location = {k: v["location"] for k, v in ci.items()}

    for carrier in [
        "solar rooftop",
        "onwind",
        "offwind-ac",
        "offwind-dc",
        "offwind-float",
    ]:
        ext_carrier = n.generators[
            (n.generators.carrier == carrier) & n.generators.p_nom_extendable
        ].copy()
        ext_carrier.bus = ext_carrier.bus.replace(ci_location)

        p_nom_max = (
            ext_carrier[ext_carrier.p_nom_max != np.inf].groupby("bus").p_nom_max.sum()
        )
        gen = (
            n.model["Generator-p_nom"]
            .rename(rename)
            .loc[ext_carrier.index]
            .groupby(ext_carrier.bus)
            .sum()
        )

        n.model.add_constraints(gen <= p_nom_max, name=f"RES_capacity-{carrier}")


def retrieve_ember_data(config):
    file_path = config["res_target"]["res_path"]

    # 1 EUROSTAT data in GWh
    import os

    import requests

    url = "https://storage.googleapis.com/emb-prod-bkt-publicdata/public-downloads/res_tracker/outputs/targets_download.xlsx"

    if os.path.exists(file_path):
        data = pd.read_excel(file_path, sheet_name="capacity_target_wide")
    else:
        try:
            response = requests.get(url)
            logger.info("Downloading EMBER 2030 global renewable target data")
            with open(file_path, "wb") as file:
                file.write(response.content)
            data = pd.read_excel(file_path, sheet_name="capacity_target_wide")
        except requests.ConnectionError:
            logger.warning("No internet connection and file not found locally.")
            raise FileNotFoundError(
                f"File {file_path} not found and cannot download from the internet."
            )

    return data


def ember_res_target(n):
    """
    Set a system-wide national RES constraints based on NECPs.

    In comparison to Iegor's 247-cfe paper, this RES target is based on energy generated based on EMBER 2030 Global Renewable Target Tracker.
    CI related generators and links are excluded in this constraint to avoid big overshoot of national RES targets due to CI-procured portfolio.
    Note that EU RE directive counts corporate PPA within NECPs.
    """
    # --- Load and prepare RES targets ---
    df_ember = retrieve_ember_data(n.config)

    # Convert ISO3 to ISO2, keeping "EU" unchanged
    df_ember["country"] = df_ember["country_code"].apply(
        lambda code: (
            code if code == "EU" else cc.convert(names=code, src="ISO3", to="ISO2")
        )
    )

    # --- Define technologies and weights ---
    procurement = n.config["procurement"]
    res_techs = n.config["grid_policy"]["renewable_carriers"]
    res_target = n.config["res_target"]
    weights = n.snapshot_weightings["generators"]

    # --- Helper function to filter and assign country ---
    ci = procurement.get("ci", {})
    ci_location = {k: v["location"] for k, v in ci.items()}
    negative_carriers = determine_storage_carrier(n)
    grid_carriers = ["electricity distribution grid", "AC", "DC", "low voltage"]
    exclude_carriers = grid_carriers + negative_carriers

    bus_list = n.buses[n.buses.carrier.isin(grid_carriers)].index

    def get_carriers(dataframe, bus_col):
        df = dataframe.copy()
        df[bus_col] = df[bus_col].replace(ci_location)

        return (
            df[
                df[bus_col].isin(bus_list)
                & ~df["carrier"].isin(exclude_carriers)
                & (
                    df["ci"].isin([np.NaN, ""])
                    if "ci" in df.columns and res_target["res_additionality"]
                    else True
                )
            ]
            .copy()
            .assign(country=lambda d: d[bus_col].map(n.buses["country"]))
        )

    # --- Helper function to factor in powerplant efficiencies ---
    def get_link_model(n, df, weights):
        return (
            n.model["Link-p"].loc[:, df.index]
            * df.loc[df.index, "efficiency"]
            * weights
        )

    # Find EU and national targets
    eu_target = df_ember.loc[df_ember.country == "EU", "res_share_target"].values[0]
    countries = list(filter(None, n.buses.country.unique()))
    df_country = df_ember[
        df_ember.country.isin(countries) & ~df_ember.res_share_target.isin([np.NaN, ""])
    ]
    country_target = df_country.groupby("country").res_share_target.sum()

    if (
        res_target["EU_share_target"]
        and res_target["country_share_target"]
        and len(countries) == len(country_target)
    ):
        logger.info(
            f"All {str(len(countries))} countries have national targets, disable EU-wide RES share target to prevent overconstraints."
        )
        res_target["EU_share_target"] = False

    # --- EU-wide RES target constraint ---
    if res_target["EU_share_target"]:
        logger.info(f"Set EU-wide RES share target to {eu_target}%")

        # --- Apply for generators and links ---
        all_gen_carrier = get_carriers(n.generators, "bus")
        all_link_carrier = get_carriers(n.links, "bus1")
        all_sus_carrier = get_carriers(n.storage_units, "bus")

        # exclude load-shifting from gen
        all_gen_carrier = all_gen_carrier[all_gen_carrier.carrier!='load-shift']

        # Separate RES carriers
        res_gen_carrier = all_gen_carrier[all_gen_carrier.carrier.isin(res_techs)]
        res_link_carrier = all_link_carrier.query("carrier in @res_techs")
        res_sus_carrier = all_sus_carrier.query("carrier in @res_techs")

        all_gen = n.model["Generator-p"].loc[:, all_gen_carrier.index] * weights
        all_link = get_link_model(n, all_link_carrier, weights)
        all_sus = (
            n.model["StorageUnit-p_dispatch"].loc[:, all_sus_carrier.index] * weights
        )

        all_eu = all_gen.sum() + all_link.sum() + all_sus.sum()

        res_gen = n.model["Generator-p"].loc[:, res_gen_carrier.index] * weights
        res_link = get_link_model(n, res_link_carrier, weights)
        res_sus = (
            n.model["StorageUnit-p_dispatch"].loc[:, res_sus_carrier.index] * weights
        )

        res_eu = res_gen.sum() + res_link.sum() + res_sus.sum()

        n.model.add_constraints(
            res_eu >= (eu_target / 100) * all_eu, name="EU_res_constraint"
        )

    # --- Country-level RES target constraint ---
    if res_target["country_share_target"]:
        logger.info(f"Set national RES share targets to {country_target}")

        # Filter carrier dataframes to relevant countries
        all_gen_carrier = get_carriers(n.generators, "bus").query(
            "country in @country_target.index"
        )
        all_link_carrier = get_carriers(n.links, "bus1").query(
            "country in @country_target.index"
        )
        all_sus_carrier = get_carriers(n.storage_units, "bus").query(
            "country in @country_target.index"
        )

        # exclude load-shifting from gen
        all_gen_carrier = all_gen_carrier[all_gen_carrier.carrier!='load-shift']

        res_gen_carrier = all_gen_carrier.query("carrier in @res_techs")
        res_link_carrier = all_link_carrier.query("carrier in @res_techs")
        res_sus_carrier = all_sus_carrier.query("carrier in @res_techs")

        # Compute RES and total by country
        all_gen = n.model["Generator-p"].loc[:, all_gen_carrier.index] * weights
        all_link = get_link_model(n, all_link_carrier, weights)
        all_sus = (
            n.model["StorageUnit-p_dispatch"].loc[:, all_sus_carrier.index] * weights
        )

        all_country = (
            all_gen.sum(dim="snapshot").groupby(all_gen_carrier.country).sum()
            + all_link.sum(dim="snapshot").groupby(all_link_carrier.country).sum()
            + all_sus.sum(dim="snapshot").groupby(all_sus_carrier.country).sum()
        )

        res_gen = n.model["Generator-p"].loc[:, res_gen_carrier.index] * weights
        res_link = get_link_model(n, res_link_carrier, weights)
        res_sus = (
            n.model["StorageUnit-p_dispatch"].loc[:, res_sus_carrier.index] * weights
        )

        res_country = (
            res_gen.sum(dim="snapshot").groupby(res_gen_carrier.country).sum()
            + res_link.sum(dim="snapshot").groupby(res_link_carrier.country).sum()
            + res_sus.sum(dim="snapshot").groupby(res_sus_carrier.country).sum()
        )

        n.model.add_constraints(
            res_country >= (country_target / 100) * all_country,
            name="country_res_constraint",
        )

    if res_target["country_cap_target"]:
        # --- Capacity based RES target constraint ---
        logger.info("Set national RES capacity targets")
        df_country_capacity = df_ember[df_ember.country.isin(countries)]
        country_target_capacity = (
            df_country_capacity.groupby("country").res_capacity_target.sum() * 1e3
        )  # GW → MW

        res_gen_carrier = get_carriers(n.generators, "bus").query(
            "country in @country_target_capacity.index & carrier in @res_techs"
        )
        res_link_carrier = get_carriers(n.links, "bus1").query(
            "country in @country_target_capacity.index & carrier in @res_techs"
        )
        res_sus_carrier = get_carriers(n.storage_units, "bus").query(
            "country in @country_target_capacity.index & carrier in @res_techs"
        )

        # Split into existing and extendable
        res_exist_gen = res_gen_carrier[~res_gen_carrier.p_nom_extendable]
        res_exist_link = res_link_carrier[~res_link_carrier.p_nom_extendable]
        res_exist_sus = res_sus_carrier[~res_sus_carrier.p_nom_extendable]

        res_ext_gen = res_gen_carrier[res_gen_carrier.p_nom_extendable]
        res_ext_link = res_link_carrier[res_link_carrier.p_nom_extendable]
        res_ext_sus = res_sus_carrier[res_sus_carrier.p_nom_extendable]

        res_exist_country = (
            res_exist_gen.groupby("country")
            .p_nom.sum()
            .add(res_exist_link.groupby("country").p_nom.sum(), fill_value=0)
            .add(res_exist_sus.groupby("country").p_nom.sum(), fill_value=0)
            .reindex(country_target_capacity.index, fill_value=0)
        )

        res_gen = (
            n.model["Generator-p_nom"]
            .rename({"Generator-ext": "Generator"})
            .loc[res_ext_gen.index]
        )
        res_country = res_gen.groupby(res_ext_gen.country).sum()

        if not res_ext_link.index.empty:
            res_link = (
                n.model["Link-p_nom"]
                .rename({"Link-ext": "Link"})
                .loc[res_ext_link.index]
            )
            res_country += res_link.groupby(res_ext_link.country).sum()

        if not res_ext_sus.index.empty:
            res_sus = (
                n.model["StorageUnit-p_nom"]
                .rename({"StorageUnit-ext": "StorageUnit"})
                .loc[res_ext_sus.index]
            )
            res_country += res_sus.groupby(res_ext_sus.country).sum()

        # If the existing capacities exceed the target capacities, set the target equal to the existing capacities
        country_target_capacity = country_target_capacity.where(
            res_exist_country <= country_target_capacity, res_exist_country
        )

        n.model.add_constraints(
            res_country + res_exist_country >= country_target_capacity,
            name="country_res_cap_constraint",
        )

        df_display = (
            pd.concat([country_target_capacity, res_exist_country], axis=1) / 1e3
        ).round(2)
        df_display.columns = ["RES Capacity Target [GW]", "Existing RES Capacity [GW]"]
        logger.info(df_display)


def res_annual_matching_constraints(n):
    """
    Implement strategies for annual renewable procurement matching.

    The total generation from all CI-related generators (renewable carriers) and links (conventional/clean carriers) must equal to its own load consumption.
    """
    weights = n.snapshot_weightings["generators"]
    energy_matching = n.config["procurement"]["energy_matching"] / 100

    for name in n.config["procurement"]["ci"]:
        gen_ci = (
            list(n.generators.query("ci == @name").index)
            if "ci" in n.generators.columns
            else []
        )
        links_ci = (
            list(n.links.query("ci == @name").index) if "ci" in n.links.columns else []
        )

        gen_sum = (n.model["Generator-p"].loc[:, gen_ci] * weights).sum()
        link_sum = (
            n.model["Link-p"].loc[:, links_ci]
            * n.links.loc[links_ci].efficiency
            * weights
        ).sum()
        lhs = gen_sum + link_sum

        total_load = (n.loads_t.p_set[name + " load"] * weights).sum()

        n.model.add_constraints(
            lhs == energy_matching * total_load, name=f"RES_annual_matching_{name}"
        )


def res_annual_matching_constraints_continent(n):
    """
    Implement strategies for annual renewable procurement matching.

    The total generation from all CI-related generators (renewable carriers) and links (conventional/clean carriers) must equal to its own load consumption.
    """
    weights = n.snapshot_weightings["generators"]
    energy_matching = n.config["procurement"]["energy_matching"] / 100

    total_load = 0
    for name in n.config["procurement"]["ci"]:
        total_load += (n.loads_t.p_set[name + " load"] * weights).sum()

    gen_ci = (
        list(n.generators[n.generators.ci == "continent"].index)
        if "ci" in n.generators.columns
        else []
    )
    links_ci = (
        list(n.links[n.links.ci == "continent"].index)
        if "ci" in n.links.columns
        else []
    )

    gen_sum = (n.model["Generator-p"].loc[:, gen_ci] * weights).sum()
    link_sum = (
        n.model["Link-p"].loc[:, links_ci] * n.links.loc[links_ci].efficiency * weights
    ).sum()
    lhs = gen_sum + link_sum

    n.model.add_constraints(
        lhs == energy_matching * total_load, name="RES_annual_matching_continent"
    )


def cfe_constraints(n):
    """
    Implement strategies to achieve 24/7 carbon-free energy (CFE).

    The hourly generation from all carbon-free energy (CFE)-related generators (e.g., renewable sources) and links (e.g., conventional or clean carriers) must match the corresponding load consumption.
    These constraints must be solved iteratively, as the CFE score of the grids changes with each run.
    """
    weights = n.snapshot_weightings["generators"]

    procurement = n.config["procurement"]
    clean_techs = n.config["grid_policy"]["clean_carriers"]
    energy_matching = procurement["energy_matching"] / 100
    use_SSS = procurement["use_SSS"]
    use_GO = procurement["use_GO"]

    calculate_grid_score(n, clean_techs, "cfe")

    for name in procurement["ci"]:
        location = procurement["ci"][name]["location"]
        grid_supply_cfe = n.buses_t.cfe_lvl_score[location]
        cfe_mwh = n.buses_t.cfe_p[location]

        gen_ci = (
            list(n.generators.query("ci == @name").index)
            if "ci" in n.generators.columns
            else []
        )
        links_ci = (
            list(n.links.query("ci == @name").index) if "ci" in n.links.columns else []
        )
        store_ci = (
            list(n.storage_units.query("ci == @name").index)
            if "ci" in n.storage_units.columns
            else []
        )

        gen_sum = (n.model["Generator-p"].loc[:, gen_ci] * weights).sum()
        link_sum = (
            n.model["Link-p"].loc[:, links_ci]
            * n.links.loc[links_ci].efficiency
            * weights
        ).sum()
        discharge_sum = (
            n.model["StorageUnit-p_dispatch"].loc[:, store_ci] * weights
        ).sum()
        charge_sum = (
            -1 * (n.model["StorageUnit-p_store"].loc[:, store_ci] * weights).sum()
        )

        ci_export = n.model["Link-p"].loc[:, [name + " export"]]
        ci_import = n.model["Link-p"].loc[:, [name + " import"]]
        ci_SSS_import = n.model["Link-p"].loc[:, [name + " SSS import"]]
        ci_GO_import = n.model["Link-p"].loc[:, [name + " GO import"]]

        if use_SSS:
            # SSS counts all clean RECs claimable
            grid_supply = ci_SSS_import * n.links.at[name + " SSS import", "efficiency"]
            load = n.loads_t.p_set[name + " load"]
            # SSS credit cannot exceed proportional CFE from grid
            n.model.add_constraints(
                ci_SSS_import <= grid_supply_cfe * load,
                name=f"SSS_import_constraint_{name}",
            )
        elif use_GO:
            # SSS counts all clean RECs claimable
            grid_supply = ci_GO_import * n.links.at[name + " GO import", "efficiency"]
            # Allow CI to procure "GOs" up the amount of CFE on the grid
            n.model.add_constraints(
                ci_GO_import <= cfe_mwh,
                name=f"GO_import_constraint_{name}",
            )
        else:
            grid_supply = (
                ci_import * n.links.at[name + " import", "efficiency"] * grid_supply_cfe
            )

        grid_sum = (
            (-1 * ci_export * weights)
            + (grid_supply * weights)  # This is why the iteration is necessary
        ).sum()  # linear expr

        lhs = gen_sum + link_sum + discharge_sum + charge_sum + grid_sum

        total_load = (n.loads_t.p_set[name + " load"] * weights).sum()

        n.model.add_constraints(
            lhs >= energy_matching * (total_load), name=f"CFE_constraint_{name}"
        )


def excess_constraints(n):
    """
    Each CI bus must meet its own load consumption before exporting any energy back to the grid.
    """
    share = n.config["procurement"]["excess_share"]

    if not share:
        return

    for name in n.config["procurement"]["ci"]:
        if name + " export" in n.model["Link-p"].indexes["Link"]:
            ci_export = n.model["Link-p"].loc[:, [name + " export"]]
            load = n.loads_t.p_set[name + " load"]

            n.model.add_constraints(
                ci_export <= share * load, name=f"export_constraint_{name}"
            )

            logger.info(
                f"Limit electricity exports to {name} by a factor of {share} relative to the procuring CI load"
            )


def import_constraints(n):
    """
    If enabled, each CI bus can only import electricity based on the proportion of the procured CI load demand
    """
    share = n.config["procurement"]["import_share"]

    if not share:
        return

    for name in n.config["procurement"]["ci"]:
        if name + " import" in n.model["Link-p"].indexes["Link"]:
            ci_import = n.model["Link-p"].loc[:, [name + " import"]]
            load = n.loads_t.p_set[name + " load"]

            n.model.add_constraints(
                ci_import <= share * load, name=f"import_constraint_{name}"
            )

            logger.info(
                f"Limit electricity imports to {name} by a factor of {share} relative to the procuring CI load"
            )


def determine_signal_per_country(n, comp, techs_ci, df_signal):
    buses = (
        n.generators.loc[techs_ci, "bus"]
        if comp == "gen"
        else n.links.loc[techs_ci, "bus1"]
    )
    countries = n.buses.loc[buses, "country"].values

    country_per_tech = xr.DataArray(
        countries, dims=["Generator"], coords={"Generator": techs_ci}
    )
    signal_per_country = xr.DataArray(
        df_signal.values,
        coords={"snapshot": df_signal.index, "country": df_signal.columns},
        dims=["snapshot", "country"],
    )
    signal_per_gen = signal_per_country.sel(country=country_per_tech)

    return signal_per_gen


def read_signal_data(n, signal_source, emission_signal):
    scaling = n.snapshot_weightings.objective.sum() / len(
        n.snapshot_weightings.objective
    )  # e.g., 3 for 3H time resolution

    if signal_source in ["model", "iterate"]:
        signal_path = n.config["procurement"]["emissionality"]["signal_model"]
        df_signal = []
        for country_signal in n.buses.country.unique():
            if country_signal != "":
                signal = pd.read_csv(
                    f"{signal_path}" + f"/{country_signal}.csv", index_col=0
                )[emission_signal]
                signal.index = pd.to_datetime(signal.index)

                # Resample emission signal
                signal = (
                    signal.resample(f"{scaling}h")
                    .mean()
                    .reindex(n.snapshots, method="nearest")
                )
                signal = signal.rename(country_signal)
                df_signal.append(signal)

        emission_signal_flat = 0
        emission_signal_solar = 0
        emission_signal_wind = 0
        df_signal = pd.concat(df_signal, axis=1)

    else:  # historical
        signal_path = n.config["procurement"]["emissionality"]["signal_historical"]
        emission_signal_flat = "flat_" + emission_signal.upper()
        emission_signal_solar = "solar_" + emission_signal.upper()
        emission_signal_wind = "wind_" + emission_signal.upper()
        df_signal = (
            pd.read_csv(f"{signal_path}", index_col=0) / 1000
        )  # Convert kgCO2/MWh to tCO2/MWh

    return emission_signal_flat, emission_signal_solar, emission_signal_wind, df_signal


def calc_em_signals_from_model(n):
    gens, demand, re, ints, em_by_country, em_by_plant = get_data(n)

    ## if network is empty (no gen), then load csv as starting guess
    if all([g.sum().sum() == 0 for g in gens.values()]):
        logger.info("loading em signals from csv")
        signal_source = n.config["procurement"]["emissionality"]["signal_source"]
        _, _, _, moer = read_signal_data(n, signal_source, "moer")
        _, _, _, mber = read_signal_data(n, signal_source, "mber")
        _, _, _, aer = read_signal_data(n, signal_source, "aer")
    else:
        consumed_em = flow_trace(
            ints, em_by_country, demand, countries=list(ints.keys())
        )

        moer = pd.DataFrame(calc_moer(demand, consumed_em, re))
        aer = pd.DataFrame(calc_aer(demand, consumed_em))
        mber = pd.DataFrame(calc_mber(gens, em_by_plant))

    # filter out negatives:
    moer = moer.where(moer > 0, 0)
    mber = mber.where(mber > 0, 0)
    aer = aer.where(aer > 0, 0)

    def _map_signal_to_bus(signal):
        _df = pd.concat(
            [signal.get(ctry, pd.Series()) for ctry in n.buses["country"].values],
            axis=1,
        )
        _df.columns = n.buses.index
        return _df

    n.buses_t["moer"] = _map_signal_to_bus(moer)
    n.buses_t["mber"] = _map_signal_to_bus(mber)
    n.buses_t["aer"] = _map_signal_to_bus(aer)
    n.buses_t["cmer"] = 0.5 * _map_signal_to_bus(moer) + 0.5 * _map_signal_to_bus(mber)


def get_carbon(network):
    stats = network.statistics()
    if "Store" in stats.index.levels[0]:
        return stats.xs("Store").loc["co2", "Optimal Capacity"]
    else:
        return 0


def emission_matching_constraints(n):
    """
    Implement strategies for emission matching.

    The avoided emissions from all CI-related generators (renewable carriers) and links (conventional/clean carriers) are greater than or equal to some percentage of their annual emissions from load consumption.
    """
    weights = n.snapshot_weightings["generators"]

    emission_matching = (
        n.config["procurement"]["emissionality"]["emission_matching"] / 100
    )
    emission_signal = n.config["procurement"]["emissionality"]["emission_signal"]
    signal_source = n.config["procurement"]["emissionality"]["signal_source"]

    allowed_signals = {
        "aer": "Average Emission Rate (AER)",
        "mber": "Marginal Build Emission Rate (MBER)",
        "moer": "Marginal Operating Emission Rate (MOER)",
        "cmer": "Combined Marginal Emission Rate (CMER)",
        "lrmer": "Long Run Marginal Emissions Rate (LRMER)",
        "lrmer_c": "Long Run Marginal Emissions Rate using Consumed Emissions (LRMER_C)",
    }

    allowed_sources = ["model", "historical", "iterated"]

    if emission_signal not in allowed_signals:
        raise KeyError(
            f"'emission_signal' must be one of {list(allowed_signals.keys())}. Now is '{emission_signal}'."
        )
    logger.info(f"Emission signal chosen: {allowed_signals[emission_signal]}")

    emission_signal_flat, emission_signal_solar, emission_signal_wind, df_signal = (
        read_signal_data(n, signal_source, emission_signal)
    )

    if signal_source not in allowed_sources:
        raise KeyError(
            f"'signal_source' option must be one of 'model' or 'historical'. Now is '{signal_source}'."
        )

    elif signal_source == "model":
        for name in n.config["procurement"]["ci"]:
            location = n.config["procurement"]["ci"][name]["location"]
            country_CI = n.buses[n.buses.index == location].country.values[0]
            signal_load = df_signal.loc[:, country_CI]
            load_emissions = (
                n.loads_t.p_set[name + " load"] * weights * signal_load
            ).sum()

            gen_ci = (
                list(n.generators.query("ci == @name").index)
                if "ci" in n.generators.columns
                else []
            )
            # gen_ci = ["Germany DK0 0 0 offwind-float-2030", "Germany DK0 0 0 solar-2030", "Germany GB3 0 0 solar-2030"] #test
            links_ci = (
                list(n.links.query("ci == @name").index)
                if "ci" in n.links.columns
                else []
            )

            signal_per_gen = determine_signal_per_country(n, "gen", gen_ci, df_signal)
            signal_per_link = determine_signal_per_country(
                n, "link", links_ci, df_signal
            )

            gen_avoided = (
                n.model["Generator-p"].loc[:, gen_ci] * weights * signal_per_gen
            ).sum()

            link_avoided = (
                n.model["Link-p"].loc[:, links_ci]
                * n.links.loc[links_ci].efficiency
                * weights
                * signal_per_link
            ).sum()

            link_emitted = (
                n.model["Link-p"].loc[:, links_ci]
                * n.links.loc[links_ci].efficiency2
                * weights
            ).sum()

            lhs = emission_matching * (gen_avoided + link_avoided - link_emitted)

            n.model.add_constraints(
                lhs >= load_emissions, name=f"emission_matching_{name}"
            )

    else:  # historical
        for name in n.config["procurement"]["ci"]:
            df_signal_solar = []
            df_signal_wind = []
            df_signal_other = []
            location = n.config["procurement"]["ci"][name]["location"]
            country_CI = n.buses[n.buses.index == location].country.values[0]
            if country_CI not in df_signal.index:
                raise KeyError(
                    f"Country {country_CI} does not participate to the emissionality procurement strategy."
                )
            signal_load = df_signal.loc[country_CI, emission_signal_flat]
            if np.isnan(signal_load):
                raise ValueError(
                    f"Flat emission signal {emission_signal_flat} for country {country_CI} is not available."
                )
            else:
                load_emissions = (
                    n.loads_t.p_set[name + " load"] * weights * signal_load
                ).sum()

            for country_signal in n.buses.country.unique():
                if country_signal != "":
                    if country_signal not in df_signal.index:
                        logger.info(
                            f"Country {country_signal} (CI procurement) does not participate to the emissionality procurement strategy."
                        )
                        df_signal_solar.append(
                            pd.Series(0, index=n.snapshots).rename(
                                country_signal, inplace=True
                            )
                        )
                        df_signal_wind.append(
                            pd.Series(0, index=n.snapshots).rename(
                                country_signal, inplace=True
                            )
                        )
                        df_signal_other.append(
                            pd.Series(0, index=n.snapshots).rename(
                                country_signal, inplace=True
                            )
                        )
                    else:
                        df_signal_solar.append(
                            pd.Series(
                                df_signal.loc[country_signal, emission_signal_solar],
                                index=n.snapshots,
                            ).rename(country_signal, inplace=True)
                        )
                        df_signal_wind.append(
                            pd.Series(
                                df_signal.loc[country_signal, emission_signal_wind],
                                index=n.snapshots,
                            ).rename(country_signal, inplace=True)
                        )
                        df_signal_other.append(
                            pd.Series(
                                df_signal.loc[country_signal, emission_signal_flat],
                                index=n.snapshots,
                            ).rename(country_signal, inplace=True)
                        )

            df_signal_solar = pd.concat(df_signal_solar, axis=1)
            df_signal_wind = pd.concat(df_signal_wind, axis=1)
            df_signal_other = pd.concat(df_signal_other, axis=1)

            gen_ci = (
                list(n.generators.query("ci == @name").index)
                if "ci" in n.generators.columns
                else []
            )
            links_ci = (
                list(n.links.query("ci == @name").index)
                if "ci" in n.links.columns
                else []
            )

            gen_ci_solar = [g for g in gen_ci if "solar" in g]
            gen_ci_wind = [g for g in gen_ci if "wind" in g]
            gen_ci_others = [g for g in gen_ci if g not in gen_ci_solar + gen_ci_wind]

            signal_per_gen_solar = determine_signal_per_country(
                n, "gen", gen_ci_solar, df_signal_solar
            )
            signal_per_gen_wind = determine_signal_per_country(
                n, "gen", gen_ci_wind, df_signal_wind
            )
            signal_per_gen_others = determine_signal_per_country(
                n, "gen", gen_ci_others, df_signal_other
            )
            signal_per_link = determine_signal_per_country(
                n, "link", links_ci, df_signal_other
            )

            gen_avoided_solar = (
                n.model["Generator-p"].loc[:, gen_ci_solar]
                * weights
                * signal_per_gen_solar
            ).sum()
            gen_avoided_wind = (
                n.model["Generator-p"].loc[:, gen_ci_wind]
                * weights
                * signal_per_gen_wind
            ).sum()
            gen_avoided_flat = (
                n.model["Generator-p"].loc[:, gen_ci_others]
                * weights
                * signal_per_gen_others
            ).sum()

            gen_avoided = gen_avoided_flat + gen_avoided_solar + gen_avoided_wind

            link_avoided = (
                n.model["Link-p"].loc[:, links_ci]
                * n.links.loc[links_ci].efficiency
                * weights
                * signal_per_link
            ).sum()

            link_emitted = (
                n.model["Link-p"].loc[:, links_ci]
                * n.links.loc[links_ci].efficiency2
                * weights
            ).sum()

            lhs = emission_matching * (gen_avoided + link_avoided - link_emitted)

            n.model.add_constraints(
                lhs >= load_emissions, name=f"emission_matching_{name}"
            )


def emission_matching_constraints_continent(n):  # to update
    """
    Implement strategies for emission matching.

    The avoided emissions from all CI-related generators (renewable carriers) and links (conventional/clean carriers) are greater than or equal to some percentage of their annual emissions from load consumption.
    """
    weights = n.snapshot_weightings["generators"]

    emission_matching = (
        n.config["procurement"]["emissionality"]["emission_matching"] / 100
    )
    emission_signal = n.config["procurement"]["emissionality"]["emission_signal"]
    signal_source = n.config["procurement"]["emissionality"]["signal_source"]

    allowed_signals = {
        "aer": "Average Emission Rate (AER)",
        "mber": "Marginal Build Emission Rate (MBER)",
        "moer": "Marginal Operating Emission Rate (MOER)",
        "cmer": "Combined Marginal Emission Rate (CMER)",
        "lrmer": "Long Run Marginal Emissions Rate (LRMER)",
        "lrmer_c": "Long Run Marginal Emissions Rate using Consumed Emissions (LRMER_C)",
    }

    allowed_sources = ["model", "historical", "iterate"]

    if emission_signal not in allowed_signals:
        raise KeyError(
            f"'emission_signal' must be one of {list(allowed_signals.keys())}. Now is '{emission_signal}'."
        )
    logger.info(f"Emission signal chosen: {allowed_signals[emission_signal]}")
    logger.info(f"Emission source chosen: {signal_source}")

    emission_signal_flat, emission_signal_solar, emission_signal_wind, df_signal = (
        read_signal_data(n, signal_source, emission_signal)
    )

    if signal_source not in allowed_sources:
        raise KeyError(
            f"'signal_source' option must be one of 'model' or 'historical'. Now is '{signal_source}'."
        )

    elif signal_source == "model":
        load_emissions = 0
        for name in n.config["procurement"]["ci"]:
            location = n.config["procurement"]["ci"][name]["location"]
            country_CI = n.buses[n.buses.index == location].country.values[0]
            signal_load = df_signal.loc[:, country_CI]
            load_emissions += (
                n.loads_t.p_set[name + " load"] * weights * signal_load
            ).sum()

        gen_ci = (
            list(n.generators[n.generators.ci == "continent"].index)
            if "ci" in n.generators.columns
            else []
        )
        links_ci = (
            list(n.links[n.links.ci == "continent"].index)
            if "ci" in n.links.columns
            else []
        )
        store_ci = (
            list(n.storage_units[n.storage_units.ci == "continent"].index)
            if "ci" in n.storage_units.columns
            else []
        )

        signal_per_gen = determine_signal_per_country(n, "gen", gen_ci, df_signal)
        signal_per_link = determine_signal_per_country(n, "link", links_ci, df_signal)
        signal_per_storage = determine_signal_per_country(
            n, "storage", links_ci, df_signal
        )

        gen_avoided = (
            n.model["Generator-p"].loc[:, gen_ci] * weights * signal_per_gen
        ).sum()

        link_avoided = (
            n.model["Link-p"].loc[:, links_ci]
            * n.links.loc[links_ci].efficiency
            * weights
            * signal_per_link
        ).sum()

        link_emitted = (
            n.model["Link-p"].loc[:, links_ci]
            * n.links.loc[links_ci].efficiency2
            * weights
        ).sum()

        lhs = gen_avoided + link_avoided - link_emitted

        if n.config["procurement"]["emissionality"]["use_storage"]:
            discharge_sum = (
                n.model["StorageUnit-p_dispatch"].loc[:, store_ci]
                * weights
                * signal_per_storage
            ).sum()
            charge_sum = (
                n.model["StorageUnit-p_store"].loc[:, store_ci]
                * weights
                * signal_per_storage
            ).sum()

            lhs = lhs + discharge_sum - charge_sum

        n.model.add_constraints(
            lhs >= load_emissions, name="emission_matching_continent"
        )

    elif signal_source == "iterate":
        calc_em_signals_from_model(n)
        logger.info(f"Total System Emissions: {get_carbon(n)/1e6:.1f} MT")
        load_emissions = 0
        bus_em_signal = n.buses_t[emission_signal]

        ## TESTING
        # logger.info(bus_em_signal.mean())
        # from datetime import datetime

        # bus_em_signal.mean().to_csv(f"em_signal_{datetime.now()}")

        logger.info(f'Matching {n.config["procurement"]["energy_matching"]}% of load')

        for name in n.config["procurement"]["ci"]:
            location = n.config["procurement"]["ci"][name]["location"]
            country_CI = n.buses[n.buses.index == location].index[0]
            signal_load = bus_em_signal.loc[:, country_CI]
            load_emissions += (
                n.loads_t.p_set[name + " load"] * weights * signal_load
            ).sum()

        gen_ci = (
            list(n.generators[n.generators.ci == "continent"].index)
            if "ci" in n.generators.columns
            else []
        )
        links_ci = (
            list(n.links[n.links.ci == "continent"].index)
            if "ci" in n.links.columns
            else []
        )
        store_ci = (
            list(n.storage_units[n.storage_units.ci != ""].index)
            if "ci" in n.storage_units.columns
            else []
        )

        signal_per_gen = bus_em_signal[n.generators.loc[gen_ci, "bus"]]
        signal_per_gen.columns = n.generators.loc[gen_ci].index

        signal_per_link = bus_em_signal[n.links.loc[links_ci, "bus1"]]
        signal_per_link.columns = n.generators.loc[links_ci].index

        signal_per_storage = bus_em_signal[n.storage_units.loc[store_ci, "bus"]]
        signal_per_storage.columns = n.storage_units.loc[store_ci].index
        logger.info(f"Storage units counted: {store_ci}")

        gen_avoided = (
            n.model["Generator-p"].loc[:, gen_ci] * weights * signal_per_gen
        ).sum()

        link_avoided = (
            n.model["Link-p"].loc[:, links_ci]
            * n.links.loc[links_ci].efficiency
            * weights
            * signal_per_link
        ).sum()

        link_emitted = (
            n.model["Link-p"].loc[:, links_ci]
            * n.links.loc[links_ci].efficiency2
            * weights
        ).sum()

        lhs = gen_avoided + link_avoided - link_emitted

        if n.config["procurement"]["emissionality"]["use_storage"]:
            discharge_sum = (
                n.model["StorageUnit-p_dispatch"].loc[:, store_ci]
                * weights
                * signal_per_storage
            ).sum()
            charge_sum = (
                n.model["StorageUnit-p_store"].loc[:, store_ci]
                * weights
                * signal_per_storage
            ).sum()

            lhs = lhs + discharge_sum - charge_sum

        n.model.add_constraints(
            lhs >= load_emissions * emission_matching,
            name="emission_matching_continent",
        )

    else:  # historical
        load_emissions = 0
        for name in n.config["procurement"]["ci"]:
            location = n.config["procurement"]["ci"][name]["location"]
            country_CI = n.buses[n.buses.index == location].country.values[0]
            if country_CI not in df_signal.index:
                raise KeyError(
                    f"Country {country_CI} does not participate to the emissionality procurement strategy."
                )
            signal_load = df_signal.loc[country_CI, emission_signal_flat]
            if np.isnan(signal_load):
                raise ValueError(
                    f"Flat emission signal {emission_signal_flat} for country {country_CI} is not available."
                )
            else:
                load_emissions += (
                    n.loads_t.p_set[name + " load"] * weights * signal_load
                ).sum()

        df_signal_solar = []
        df_signal_wind = []
        df_signal_other = []
        for country_signal in n.buses.country.unique():
            if country_signal != "":
                if country_signal not in df_signal.index:
                    logger.info(
                        f"Country {country_signal} (CI procurement) does not participate to the emissionality procurement strategy."
                    )
                    df_signal_solar.append(
                        pd.Series(0, index=n.snapshots).rename(
                            country_signal, inplace=True
                        )
                    )
                    df_signal_wind.append(
                        pd.Series(0, index=n.snapshots).rename(
                            country_signal, inplace=True
                        )
                    )
                    df_signal_other.append(
                        pd.Series(0, index=n.snapshots).rename(
                            country_signal, inplace=True
                        )
                    )
                else:
                    df_signal_solar.append(
                        pd.Series(
                            df_signal.loc[country_signal, emission_signal_solar],
                            index=n.snapshots,
                        ).rename(country_signal, inplace=True)
                    )
                    df_signal_wind.append(
                        pd.Series(
                            df_signal.loc[country_signal, emission_signal_wind],
                            index=n.snapshots,
                        ).rename(country_signal, inplace=True)
                    )
                    df_signal_other.append(
                        pd.Series(
                            df_signal.loc[country_signal, emission_signal_flat],
                            index=n.snapshots,
                        ).rename(country_signal, inplace=True)
                    )

        df_signal_solar = pd.concat(df_signal_solar, axis=1)
        df_signal_wind = pd.concat(df_signal_wind, axis=1)
        df_signal_other = pd.concat(df_signal_other, axis=1)

        gen_ci = (
            list(n.generators[n.generators.ci == "continent"].index)
            if "ci" in n.generators.columns
            else []
        )
        links_ci = (
            list(n.links[n.links.ci == "continent"].index)
            if "ci" in n.links.columns
            else []
        )

        gen_ci_solar = [g for g in gen_ci if "solar" in g]
        gen_ci_wind = [g for g in gen_ci if "wind" in g]
        gen_ci_others = [g for g in gen_ci if g not in gen_ci_solar + gen_ci_wind]

        signal_per_gen_solar = determine_signal_per_country(
            n, "gen", gen_ci_solar, df_signal_solar
        )
        signal_per_gen_wind = determine_signal_per_country(
            n, "gen", gen_ci_wind, df_signal_wind
        )
        signal_per_gen_others = determine_signal_per_country(
            n, "gen", gen_ci_others, df_signal_other
        )
        signal_per_link = determine_signal_per_country(
            n, "link", links_ci, df_signal_other
        )

        gen_avoided_solar = (
            n.model["Generator-p"].loc[:, gen_ci_solar] * weights * signal_per_gen_solar
        ).sum()
        gen_avoided_wind = (
            n.model["Generator-p"].loc[:, gen_ci_wind] * weights * signal_per_gen_wind
        ).sum()
        gen_avoided_flat = (
            n.model["Generator-p"].loc[:, gen_ci_others]
            * weights
            * signal_per_gen_others
        ).sum()

        gen_avoided = gen_avoided_flat + gen_avoided_solar + gen_avoided_wind

        link_avoided = (
            n.model["Link-p"].loc[:, links_ci]
            * n.links.loc[links_ci].efficiency
            * weights
            * signal_per_link
        ).sum()

        link_emitted = (
            n.model["Link-p"].loc[:, links_ci]
            * n.links.loc[links_ci].efficiency2
            * weights
        ).sum()

        lhs = emission_matching * (gen_avoided + link_avoided - link_emitted)

        n.model.add_constraints(
            lhs >= load_emissions, name="emission_matching_continent"
        )


def add_load_shifting(n: pypsa.Network, config: dict) -> None:
    logger.info(config)
    flex_load_perc = config["flex_power_percent"] / 100
    consume_hours_per_day = config["consume_hours_per_day"]

    if config["freeze_all_capacity"]:
        # n.optimize.fix_optimal_capacities()
        n.generators["p_nom"] = n.generators["p_nom_opt"]
        n.generators["p_nom_extendable"] = False

    load_bus = n.loads.merge(n.buses, left_on="bus", right_index=True)

    for location in [loc for loc in load_bus.location.unique() if loc != "EU"]:
        load_busses = load_bus[load_bus["location"] == location].index
        load = n.loads_t.p_set[load_busses].sum(axis=1)

        flex_load_p = load.mean() * flex_load_perc
        avg_p = flex_load_p * consume_hours_per_day / 24

        # remove the load that is now flexible
        n.loads_t["p_set"][location] -= avg_p * np.ones_like(load)
        # add in a higher amount of load, that can now be shaped by load shedding
        n.loads_t["p_set"][location] += flex_load_p * np.ones_like(load)

        #: TODO: decide if load shift should come out of low or high voltage load
        n.add(
            "Generator",
            f"{location} load shift",
            bus=f"{location} low voltage",
            carrier="load-shift",
            capital_cost=0,
            marginal_cost=None,
            p_nom_extendable=False,
            p_nom=flex_load_p,
        )


def update_load_shifting_marginal_costs(n: pypsa.Network, config: dict) -> None:
    signal_opt = config["signal_opt"]
    if signal_opt in ["moer", "mber", "cmer", "aer"]:
        calc_em_signals_from_model(n)

    for location in [loc for loc in n.buses.location.unique() if loc != "EU"]:

        if signal_opt == "price":
            marginal_cost = 0
        elif signal_opt == "marginal_price":
            lmps = n.buses_t[signal_opt]
            marginal_cost = -1 * lmps.get(location, 100)
        elif signal_opt in ["mber", "moer", "cmer", "aer"]:
            carbon_cost = config["carbon_cost"]
            marginal_cost = -carbon_cost * n.buses_t[signal_opt][location]
        else:
            raise Exception(
                f"Signal opt must be one of: price, marginal_price, mber, moer, cmer, aer. Not {signal_opt}"
            )

        logger.info(f"Updating load shift costs for {location}")
        n.generators_t["marginal_cost"][f"{location} load shift"] = marginal_cost

    pypsa.optimization.optimize.define_objective(n, n.snapshots)


def add_load_shifting_constraints(n: pypsa.Network, config: dict) -> None:
    flex_load_perc = config["load_shift"]["flex_power_percent"] / 100
    consume_hours_per_day = config["load_shift"]["consume_hours_per_day"]

    weightings = n.snapshot_weightings["generators"]

    load_bus = n.loads.merge(n.buses, left_on="bus", right_index=True)

    for location in [loc for loc in load_bus.location.unique() if loc != "EU"]:
        load_busses = load_bus[load_bus["location"] == location].index
        load = n.loads_t.p_set[load_busses].sum(axis=1)

        # og load has already been changed, re-construct original
        og_load_mean = load.mean() / (
            1 + (1 - consume_hours_per_day / 24) * flex_load_perc
        )
        flex_load_p = og_load_mean * flex_load_perc

        ls_e = (
            n.model.variables["Generator-p"].loc[:, f"{location} load shift"]
            * weightings
        )
        daily_loadshed = ls_e.groupby(
            xr.DataArray(n.generators_t["p"].index.date, dims="snapshot")
        ).sum()
        # make sure we use consume_hours of electricity each day, aka, reduce (24-consume)
        daily_shift_constraint = daily_loadshed == flex_load_p * (
            24 - consume_hours_per_day
        )
        n.model.add_constraints(
            daily_shift_constraint, name=f"{location}_daily_load_shift_constraint"
        )


def extra_functionality(
    n: pypsa.Network, snapshots: pd.DatetimeIndex, planning_horizons: str | None = None
) -> None:
    """
    Add custom constraints and functionality.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance with config and params attributes
    snapshots : pd.DatetimeIndex
        Simulation timesteps
    planning_horizons : str, optional
        The current planning horizon year or None in perfect foresight

    Collects supplementary constraints which will be passed to
    ``pypsa.optimization.optimize``.

    If you want to enforce additional custom constraints, this is a good
    location to add them. The arguments ``opts`` and
    ``snakemake.config`` are expected to be attached to the network.
    """
    config = n.config
    constraints = config["solving"].get("constraints", {})
    if constraints["BAU"] and n.generators.p_nom_extendable.any():
        add_BAU_constraints(n, config)
    if constraints["SAFE"] and n.generators.p_nom_extendable.any():
        add_SAFE_constraints(n, config)
    if constraints["CCL"] and n.generators.p_nom_extendable.any():
        add_CCL_constraints(n, config, planning_horizons)

    reserve = config["electricity"].get("operational_reserve", {})
    if reserve.get("activate"):
        add_operational_reserve_margin(n, snapshots, config)

    if EQ_o := constraints["EQ"]:
        add_EQ_constraints(n, EQ_o.replace("EQ", ""))

    if {"solar-hsat", "solar"}.issubset(
        config["electricity"]["renewable_carriers"]
    ) and {"solar-hsat", "solar"}.issubset(
        config["electricity"]["extendable_carriers"]["Generator"]
    ):
        add_solar_potential_constraints(n, config)

    if n.config.get("sector", {}).get("tes", False):
        if n.buses.index.str.contains(
            r"urban central heat|urban decentral heat|rural heat",
            case=False,
            na=False,
        ).any():
            add_TES_energy_to_power_ratio_constraints(n)
            add_TES_charger_ratio_constraints(n)

    add_battery_constraints(n)
    add_lossy_bidirectional_link_constraints(n)
    add_pipe_retrofit_constraint(n)
    if n._multi_invest:
        add_carbon_constraint(n, snapshots)
        add_carbon_budget_constraint(n, snapshots)
        add_retrofit_gas_boiler_constraint(n, snapshots)
    else:
        add_co2_atmosphere_constraint(n, snapshots)

    if config["sector"]["enhanced_geothermal"]["enable"]:
        add_flexible_egs_constraint(n)

    if config["sector"]["imports"]["enable"]:
        add_import_limit_constraint(n, snapshots)

    if n.params.custom_extra_functionality:
        source_path = n.params.custom_extra_functionality
        assert os.path.exists(source_path), f"{source_path} does not exist"
        sys.path.append(os.path.dirname(source_path))
        module_name = os.path.splitext(os.path.basename(source_path))[0]
        module = importlib.import_module(module_name)
        custom_extra_functionality = getattr(module, module_name)
        custom_extra_functionality(n, snapshots, snakemake)  # pylint: disable=E0601

    if config.get("res_target", False) and planning_horizons == "2030":
        ember_res_target(n)

    if config["enable"].get("procurement", False):
        procurement = config["procurement"]
        strategy = procurement["strategy"]
        scope = procurement["scope"]
        energy_matching = procurement["energy_matching"]
        emission_matching = procurement["emissionality"]["emission_matching"]
        res_capacity_constraints(n)
        excess_constraints(n)
        import_constraints(n)

        logger.info(f"Procurement Strategy: {strategy}")
        if strategy == "vol-match":
            logger.info(f"Setting annual volume matching of {energy_matching}%")
            if scope != "continent":
                res_annual_matching_constraints(n)
            else:
                res_annual_matching_constraints_continent(n)
        elif strategy == "247-cfe":
            logger.info(f"Setting 247 CFE target of {energy_matching}")
            cfe_constraints(n)
        elif strategy == "emi-match":
            logger.info(
                f"Setting annual avoided emission target of {emission_matching}%"
            )
            logger.info(f"Setting annual volume matching of {energy_matching}%")
            if scope != "continent":
                emission_matching_constraints(n)
                res_annual_matching_constraints(n)
            else:
                emission_matching_constraints_continent(n)
                res_annual_matching_constraints_continent(n)
        else:
            logger.info("no target set")

    if config["enable"].get("load_shift", False):
        signal = config["load_shift"]["signal_opt"]

        logger.info(f"Doing Load shifting according to signal : {signal}")

        update_load_shifting_marginal_costs(n, config["load_shift"])
        add_load_shifting_constraints(n, config)


def optimize_model_iteratively(n: pypsa.Network, config: dict, **kwargs):
    """
    Calculates the time-series of grid supply score for each C&I consumer.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance
    config : Dict
        Configuration dictionary containing solver settings
    **kwargs
        Additional keyword arguments passed to the solver

    Returns
    -------
    n : pypsa.Network
        Solved network instance
    status : str
        Solution status
    condition : str
        Termination condition
    """

    if config.get("enable", {}).get("procurement"):
        n_iterations = config["procurement"]["min_iterations"]
    elif config.get("enable", {}).get("load_shift"):
        n_iterations = config["load_shift"]["min_iterations"]
    else:
        raise Exception("min_iterations not defined!")

    output_folder = n.params["network_output_folder"]

    for i in range(n_iterations):
        logger.info(f"Iteration: {i + 1}")
        status, condition = n.optimize(**kwargs)
        n.export_to_netcdf(f"{output_folder}/iterate_model_{i}.nc")

    return status, condition


def freeze_ci(n: pypsa.Network):
    # Freeze existing capacities for variable renewables
    gen_ci = (
        list(n.generators[n.generators.ci == "continent"].index)
        if "ci" in n.generators.columns
        else []
    )
    logger.info("Freezing CI capacity at current opt")
    n.generators.loc[gen_ci, "p_nom_min"] = n.generators.loc[gen_ci, "p_nom_opt"]


def optimize_model_ramp_ci(n: pypsa.Network, config: dict, **kwargs):
    """
    Calculates the time-series of grid supply score for each C&I consumer.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance
    config : Dict
        Configuration dictionary containing solver settings
    **kwargs
        Additional keyword arguments passed to the solver

    Returns
    -------
    n : pypsa.Network
        Solved network instance
    status : str
        Solution status
    condition : str
        Termination condition
    """
    output_folder = n.params["network_output_folder"]
    procurement = config["procurement"]
    n_iterations = procurement["min_iterations"]

    frac = 100 / n_iterations
    n.config["procurement"]["energy_matching"] = frac
    n.config["procurement"]["emissionality"]["emission_matching"] = frac

    for i in range(n_iterations):
        logger.info(f"Iteration: {i + 1}")
        status, condition = n.optimize(**kwargs)
        n.config["procurement"]["energy_matching"] = min(
            n.config["procurement"]["energy_matching"] + frac, 100
        )
        n.config["procurement"]["emissionality"]["emission_matching"] = min(
            n.config["procurement"]["emissionality"]["emission_matching"] + frac, 100
        )
        freeze_ci(n)
        n.export_to_netcdf(f"{output_folder}/iterate_model_{i}.nc")

    return status, condition


def check_objective_value(n: pypsa.Network, solving: dict) -> None:
    """
    Check if objective value matches expected value within tolerance.

    Parameters
    ----------
    n : pypsa.Network
        Network with solved objective
    solving : Dict
        Dictionary containing objective checking parameters

    Raises
    ------
    ObjectiveValueError
        If objective value differs from expected value beyond tolerance
    """
    check_objective = solving["check_objective"]
    if check_objective["enable"]:
        atol = check_objective["atol"]
        rtol = check_objective["rtol"]
        expected_value = check_objective["expected_value"]
        if not np.isclose(n.objective, expected_value, atol=atol, rtol=rtol):
            raise ObjectiveValueError(
                f"Objective value {n.objective} differs from expected value "
                f"{expected_value} by more than {atol}."
            )


def solve_network(
    n: pypsa.Network,
    config: dict,
    params: dict,
    solving: dict,
    rule_name: str | None = None,
    planning_horizons: str | None = None,
    **kwargs,
) -> None:
    """
    Solve network optimization problem.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance
    config : Dict
        Configuration dictionary containing solver settings
    params : Dict
        Dictionary of solving parameters
    solving : Dict
        Dictionary of solving options and configuration
    rule_name : str, optional
        Name of the snakemake rule being executed
    planning_horizons : str, optional
            The current planning horizon year or None in perfect foresight
    **kwargs
        Additional keyword arguments passed to the solver

    Returns
    -------
    n : pypsa.Network
        Solved network instance
    status : str
        Solution status
    condition : str
        Termination condition

    Raises
    ------
    RuntimeError
        If solving status is infeasible or warning
    ObjectiveValueError
        If objective value differs from expected value
    """
    set_of_options = solving["solver"]["options"]
    cf_solving = solving["options"]

    kwargs["multi_investment_periods"] = config["foresight"] == "perfect"
    kwargs["solver_options"] = (
        solving["solver_options"][set_of_options] if set_of_options else {}
    )
    kwargs["solver_name"] = solving["solver"]["name"]
    kwargs["extra_functionality"] = partial(
        extra_functionality, planning_horizons=planning_horizons
    )
    kwargs["transmission_losses"] = cf_solving.get("transmission_losses", False)
    kwargs["linearized_unit_commitment"] = cf_solving.get(
        "linearized_unit_commitment", False
    )
    kwargs["assign_all_duals"] = cf_solving.get("assign_all_duals", False)
    kwargs["io_api"] = cf_solving.get("io_api", None)

    kwargs["model_kwargs"] = cf_solving.get("model_kwargs", {})
    kwargs["keep_files"] = cf_solving.get("keep_files", False)

    if kwargs["solver_name"] == "gurobi":
        logging.getLogger("gurobipy").setLevel(logging.CRITICAL)

    rolling_horizon = cf_solving.pop("rolling_horizon", False)
    skip_iterations = cf_solving.pop("skip_iterations", False)
    if not n.lines.s_nom_extendable.any():
        skip_iterations = True
        logger.info("No expandable lines found. Skipping iterative solving.")

    # add to network for extra_functionality
    n.config = config
    n.params = params

    if rolling_horizon and rule_name == "solve_operations_network":
        kwargs["horizon"] = cf_solving.get("horizon", 365)
        kwargs["overlap"] = cf_solving.get("overlap", 0)
        n.optimize.optimize_with_rolling_horizon(**kwargs)
        status, condition = "", ""
    elif config["enable"].get("procurement", False):
        logger.info(
            f'Solving network for strategy: {config["procurement"]["strategy"]}'
        )

        if ("emissionality" in config["procurement"]) and config["procurement"][
            "emissionality"
        ]["signal_source"] == "iterate":
            logger.info("Optimizing iteratively w/ ramp CI!")
            status, condition = optimize_model_ramp_ci(n, config, **kwargs)
        else:
            logger.info("Optimizing iteratively!")
            status, condition = optimize_model_iteratively(n, config, **kwargs)
    elif config["enable"].get("load_shift", False):
        logger.info(
            f'Solving network for loadshifting with signal: {config["load_shift"]["signal_opt"]}'
        )
        logger.info("Optimizing iteratively!")
        status, condition = optimize_model_iteratively(n, config, **kwargs)
    elif skip_iterations:
        logger.info("Optimizing with out iterations")
        status, condition = n.optimize(**kwargs)
    else:
        kwargs["track_iterations"] = cf_solving["track_iterations"]
        kwargs["min_iterations"] = cf_solving["min_iterations"]
        kwargs["max_iterations"] = cf_solving["max_iterations"]
        if cf_solving["post_discretization"].pop("enable"):
            logger.info("Add post-discretization parameters.")
            kwargs.update(cf_solving["post_discretization"])
        status, condition = n.optimize.optimize_transmission_expansion_iteratively(
            **kwargs
        )

    if not rolling_horizon:
        if status != "ok":
            logger.warning(
                f"Solving status '{status}' with termination condition '{condition}'"
            )
        check_objective_value(n, solving)

    if "warning" in condition:
        raise RuntimeError("Solving status 'warning'. Discarding solution.")

    if "infeasible" in condition:
        labels = n.model.compute_infeasibilities()
        logger.info(f"Labels:\n{labels}")
        n.model.print_infeasibilities()
        raise RuntimeError("Solving status 'infeasible'. Infeasibilities computed.")


def freeze_capacity(n, config):
    """
    Freeze capacities of expandable variable renewable generators
    """
    # Define variable renewable carriers
    res_carriers = [
        "solar",
        "solar-hsat",
        "solar rooftop",
        "onwind",
        "offwind-ac",
        "offwind-dc",
        "offwind-float",
    ]

    # Freeze existing capacities for variable renewables
    mask_res = n.generators.carrier.isin(res_carriers) & (
        n.generators.p_nom_max != np.inf
    )
    n.generators.loc[mask_res, "p_nom_extendable"] = False

    # Reallocate unused capacity to CI generators (if exist)
    if "ci" in n.generators.columns:
        logger.info(
            "Freeze capacity activated — reallocating potential capacity to CI components"
        )

        # Calculate remaining extendable capacity
        remaining_cap = (
            n.generators.loc[mask_res, "p_nom_max"]
            - n.generators.loc[mask_res, "p_nom"]
        )
        # Remove p_nom_max of existing capacities
        n.generators.loc[mask_res, "p_nom_max"] = 0

        # Candidate gen_ci: must be extendable and in res_carriers
        gen_ci = n.generators.loc[
            n.generators.carrier.isin(res_carriers)
            & (n.generators.p_nom_extendable == True)
        ]

        # Extract (bus, carrier) pairs present in gen_ci
        gen_ci_keys = set(zip(gen_ci.bus, gen_ci.carrier))

        # Keep only (bus, carrier) pairs that exist in gen_ci
        df_remaining = n.generators.loc[mask_res, ["bus", "carrier"]]

        # Check if procurement scope is set to "node"
        if (
            config.get("enable", {}).get("procurement")
            and config.get("procurement", {}).get("scope") == "node"
        ):
            # Build a mapping from location codes to country names
            ci = config["procurement"]["ci"]
            ci_locations = {info.get("location"): name for name, info in ci.items()}
            df_remaining["bus"] = df_remaining["bus"].map(ci_locations)
            df_remaining = df_remaining.dropna(subset=["bus"])

        df_remaining["key"] = list(zip(df_remaining.bus, df_remaining.carrier))
        df_remaining = df_remaining[df_remaining["key"].isin(gen_ci_keys)]

        for idx, row in df_remaining.iterrows():
            bus = row["bus"]
            carrier = row["carrier"]
            rem_cap = remaining_cap.loc[idx]

            # Find matching gen_ci for that (bus, carrier)
            match = gen_ci.loc[(gen_ci.bus == bus) & (gen_ci.carrier == carrier)]

            if not match.empty:
                best_idx = match.sort_values("ci").index[0]
                n.generators.at[best_idx, "p_nom_max"] = rem_cap
                logger.info(f"Reassigned {rem_cap:.2f} MW from {idx} → {best_idx}")
    else:
        logger.info("Freeze capacity activated")


def filter_TYNDP_build_year(n, year):
    """
    Remove transmission with build year later than the planning horizon
    """
    links = n.links[(n.links.project_status != "") & (n.links.build_year > int(year))][
        ["bus0", "bus1", "build_year", "p_nom"]
    ]
    lines = n.lines[(n.lines.build_year > int(year))][
        ["bus0", "bus1", "build_year", "s_nom"]
    ]

    logger.info(
        f"Remove transmission with build year later than {year}: \n{links}\n{lines}"
    )

    n.remove("Link", links.index)
    n.remove("Line", lines.index)


# %%
if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "solve_sector_network_myopic",
            run="emi-match-2030-ci25-model-moer-continent-6-3H",  # emi-match-2030-ci25-model-moer-continent-6-3H #emi-match-2030-ci25-model-moer-3H
            opts="",
            clusters="39",
            configfiles="config/config.meta.yaml",
            ll="v1.0",
            sector_opts="",
            planning_horizons="2030",
        )
    configure_logging(snakemake)
    set_scenario_config(snakemake)
    update_config_from_wildcards(snakemake.config, snakemake.wildcards)

    solve_opts = snakemake.params.solving["options"]

    np.random.seed(solve_opts.get("seed", 123))

    n = pypsa.Network(snakemake.input.network)
    planning_horizons = snakemake.wildcards.get("planning_horizons", None)

    prepare_network(
        n,
        solve_opts=snakemake.params.solving["options"],
        foresight=snakemake.params.foresight,
        planning_horizons=planning_horizons,
        co2_sequestration_potential=snakemake.params["co2_sequestration_potential"],
        limit_max_growth=snakemake.params.get("sector", {}).get("limit_max_growth"),
        load_shift_config=(
            snakemake.config["load_shift"]
            if snakemake.config["enable"].get("load_shift", False)
            else {}
        ),
    )

    if snakemake.config.get("electricity", {}).get("freeze_capacity", False):
        freeze_capacity(n, snakemake.config)

    if snakemake.config.get("electricity", {}).get("filter_TYNDP_build_year", False):
        filter_TYNDP_build_year(n, planning_horizons)

    logging_frequency = snakemake.config.get("solving", {}).get(
        "mem_logging_frequency", 30
    )
    # with memory_logger(
    #     filename=getattr(snakemake.log, "memory", None), interval=logging_frequency
    # ) as mem:
    solve_network(
        n,
        config=snakemake.config,
        params=snakemake.params,
        solving=snakemake.params.solving,
        planning_horizons=planning_horizons,
        rule_name=snakemake.rule,
        log_fn=snakemake.log.solver,
    )

    # logger.info(f"Maximum memory usage: {mem.mem_usage}")

    grid_policy = snakemake.config.get("grid_policy", False)
    if grid_policy:
        res_techs = grid_policy["renewable_carriers"]
        clean_techs = grid_policy["clean_carriers"]
        calculate_grid_score(n, res_techs, "res")
        calculate_grid_score(n, clean_techs, "cfe")
        calculate_grid_score(n, res_techs, "res_w_ci", include_ci=True)
        calculate_grid_score(n, clean_techs, "cfe_w_ci", include_ci=True)

    n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)))
    n.export_to_netcdf(snakemake.output.network)

    with open(snakemake.output.config, "w") as file:
        yaml.dump(
            n.meta,
            file,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
        )
