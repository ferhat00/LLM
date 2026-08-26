#!/usr/bin/env python3
"""
generate_dashboard.py
=====================

Builds ``ai_compute_bottlenecks.html`` -- a single, self-contained, interactive
dashboard modelling the AI-compute scaling assumptions discussed by Dylan Patel
(SemiAnalysis) on the Dwarkesh Patel podcast: the three hard bottlenecks
(logic, memory, power), hyperscaler/neocloud economics, and the geopolitical
and orbital edge cases.

Design notes
------------
*   The whole model lives in ``MODEL_CONSTANTS`` (a plain dict). Python reads it
    directly; the browser gets the *same dict* serialised to JSON. Constants can
    therefore never drift between the two implementations -- only the formulas
    are written twice (once in Python for the initial server-side render, once
    in JavaScript for live slider recomputation).
*   ``--self-test`` runs the embedded JavaScript model under ``node`` and
    asserts it agrees with the Python model to 1e-9 on every series. That turns
    the hand-mirrored formulas into a checked invariant instead of a hope.
*   Output is one HTML file with no build step and no server: Plotly.js comes
    from the CDN, everything else is inlined.

Usage
-----
    python generate_dashboard.py                 # writes ai_compute_bottlenecks.html
    python generate_dashboard.py -o out.html     # custom output path
    python generate_dashboard.py --self-test     # verify Python/JS model parity
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Sequence

# --------------------------------------------------------------------------
# Dependencies
# --------------------------------------------------------------------------

_MISSING: List[str] = []
try:
    import numpy as np
except ImportError:  # pragma: no cover - environment guard
    _MISSING.append("numpy")
try:
    import pandas as pd  # noqa: F401  (re-exported for downstream notebook use)
except ImportError:  # pragma: no cover
    _MISSING.append("pandas")
try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover
    _MISSING.append("plotly")

if _MISSING:  # pragma: no cover
    sys.stderr.write(
        "Missing required package(s): {}\n\nInstall with:\n    pip install {}\n".format(
            ", ".join(_MISSING), " ".join(_MISSING)
        )
    )
    raise SystemExit(1)


# ==========================================================================
# 1. THEME
# ==========================================================================
#
# Chart *marks* and UI *chrome* use different steps of the same three hues.
#
# Marks sit in the dark-mode lightness band (OKLCH L 0.48-0.67) so they read as
# solid ink on the deep-slate surface rather than glowing. Validated as a
# categorical set against surface #0d1117: lightness band PASS, chroma floor
# PASS, worst adjacent CVD dE 9.1 (deutan) / 13.4 (tritan) PASS, normal-vision
# dE 22.5 PASS, contrast >= 3:1 PASS.
#
# Chrome (headings, KPI values, slider thumbs, focus rings) is text and UI, not
# a categorical mark, so it uses the brighter steps -- which is where the
# Bloomberg/Vercel cyan-on-slate character actually lives.

THEME: Dict[str, str] = {
    # surfaces
    "page":         "#0d1117",   # page plane
    "surface":      "#131a23",   # chart / card surface
    "surface_2":    "#182029",   # raised surface (sidebar, active tab)
    "border":       "rgba(255,255,255,0.09)",
    "border_solid": "#232c38",
    # ink
    "text":         "#e8edf4",
    "text_2":       "#9aa7b8",
    "text_muted":   "#6b7889",
    "grid":         "#1e2732",
    "axis":         "#2b3644",
    # series marks (validated, dark band)
    "series_1":     "#1b96c9",   # cyan   - supply / installed / "what exists"
    "series_2":     "#a855f7",   # violet - demand / required / "what is needed"
    "series_3":     "#c9790a",   # amber  - the third curve, where one is needed
    # chrome accents (bright steps of the same hues)
    "accent_cyan":   "#38bdf8",
    "accent_violet": "#c084fc",
    "accent_amber":  "#f59e0b",
    # status (reserved; never used for a series)
    "critical":     "#d03b3b",
    "good":         "#0ca30c",
}

# Translucent fills derived from the mark hues.
FILL_1 = "rgba(27,150,201,0.13)"
FILL_2 = "rgba(168,85,247,0.13)"
FILL_DEFICIT = "rgba(208,59,59,0.16)"

FONT_STACK = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'


# ==========================================================================
# 2. MODEL CONSTANTS  (single source of truth -- shared with the browser)
# ==========================================================================

YEARS: List[int] = [2024, 2025, 2026, 2027, 2028, 2029, 2030]

MODEL_CONSTANTS: Dict[str, Any] = {
    "years": YEARS,
    "baseYear": 2024,
    "focusYear": 2028,          # the year the KPI cards report on

    # ---- defaults for the five sliders -------------------------------
    "defaults": {
        "capex": 600.0,         # $B/yr hyperscaler capex, 2026 basis
        "rate": 1.80,           # $/hr blended H100-equivalent rental
        "highNaTools": 20.0,    # ASML High-NA EUV units shipped per year
        "leadTime": 3.5,        # years, grid interconnect -> energised
        "hbmScaling": 25.0,     # % YoY HBM bandwidth-per-accelerator growth
    },

    # ---- LOGIC -------------------------------------------------------
    # Low-NA EUV (NXE:3600/3800) installed at leading-edge AI-capable fabs
    # (TSMC + Samsung + Intel), and ASML's roughly flat ~40-55 units/yr output.
    "euvBase2024": 118.0,
    "euvAddsPerYear": 28.0,
    # Leading-edge wafer starts per month supported per scanner. A Low-NA tool
    # covers ~1.55 kWPM once you account for 12-18 EUV layers per wafer; a
    # High-NA tool replaces SAQP multi-patterning with single exposure, so it
    # clears ~1.7x the wafers per tool.
    "kwpmPerLowNa": 1.55,
    "kwpmPerHighNa": 2.60,
    "highNaFirstProductionYear": 2027,
    # Share of leading-edge capacity actually allocated to AI accelerators
    # (the rest is mobile, HPC, automotive).
    "aiShareStart": 0.10,
    "aiShareEnd": 0.15,

    # ---- DEMAND (capex -> accelerators -> wafers) ---------------------
    "capexGrowth": 0.17,          # YoY growth of the capex pipeline
    "capexAnchorYear": 2026,      # the slider value describes this year
    "acceleratorShareOfCapex": 0.55,
    # Blended $ per H100-equivalent of delivered compute. Falls fast because
    # each generation buys far more FLOPs per dollar.
    "dollarsPerH100e2024": 45000.0,
    "dollarsPerH100eDecay": 0.15,  # -15%/yr at the system level
    # H100-equivalents of compute yielded per leading-edge wafer.
    "h100ePerWafer2024": 30.0,
    "h100ePerWaferGrowth": 0.12,

    # ---- MEMORY ------------------------------------------------------
    # H100 SXM: ~0.99 PFLOP/s dense FP16, 3.35 TB/s HBM3.
    "flopsPerAccel2024": 1.0,      # PFLOP/s, dense FP16-equivalent
    "flopsGrowth": 0.65,           # +65%/yr -- compute outruns memory
    "bwPerAccel2024": 3.35,        # TB/s
    # Below this bytes-per-KFLOP ratio, long-context attention inference is
    # bandwidth-starved rather than compute-starved: the memory wall.
    "memoryWallThreshold": 1.50,

    # ---- POWER -------------------------------------------------------
    # All-in draw per H100-equivalent of compute, incl. PUE ~1.25 and
    # networking. This *falls* every year: a 2030 accelerator worth 20 H100e
    # does not draw 20x an H100. Ignoring that is what makes naive models
    # forecast physically impossible gigawatt numbers, so the fleet is
    # accumulated by vintage.
    "kwPerH100e2024": 1.20,
    "kwPerH100eDecay": 0.22,       # -22%/yr perf-per-watt improvement
    "installedGw2024": 5.2,        # AI-dedicated datacenter power, US+allies
    # Physical build ceiling: turbines, transformers, switchgear and
    # interconnect queues cap how fast new gigawatts can actually land.
    # It grows as the supply chain tools up, and a longer lead time means a
    # thinner pipeline in flight at any moment.
    "maxGwAddPerYear": 3.0,
    "gwCeilingGrowth": 0.25,
    "leadTimeRefYears": 3.5,       # lead time at which the ceiling above holds
    # What the industry was committing annually before the AI buildout -- this
    # is what energises in the years whose commitments predate the window.
    "preAiCommitmentGw": 1.5,

    # ---- CAPEX SPLIT -------------------------------------------------
    "capexSplit": [
        ["Data Center Shells",        0.20],
        ["Turbine Deposits / PPAs",   0.10],
        ["Logic Silicon",             0.27],
        ["HBM Memory",                0.18],
        ["Packaging / CoWoS",         0.08],
        ["Network / Optical",         0.12],
        ["Cooling & Power Distr.",    0.05],
    ],

    # ---- NEOCLOUD VS HYPERSCALER ECONOMICS ---------------------------
    "gpuLifetimeMonths": 60,
    "neocloudCapexPerGpu": 32000.0,   # server + share of network, colo fit-out
    "hyperscalerCapexPerGpu": 26500.0,
    "neocloudContractRate": 1.40,     # $/hr, long-term locked contract
    "neocloudSurgeRate": 2.40,        # $/hr, spot / surge pricing
    "neocloudUtilContract": 0.95,
    "neocloudUtilSurge": 0.72,        # spot demand is lumpy
    "hyperscalerUtil": 0.85,
    "neocloudOpexPerGpuMonth": 210.0, # power, colo, bandwidth, staff
    "hyperscalerOpexPerGpuMonth": 155.0,
    "neocloudCostOfCapital": 0.135,   # annual, on debt-financed fleets
    "hyperscalerCostOfCapital": 0.05,

    # ---- GEOPOLITICS -------------------------------------------------
    # DUV multi-patterning cost/yield penalty vs EUV single exposure.
    "nodes": ["N7", "N5", "N3", "N2"],
    "duvCostMultiplier": [1.40, 2.20, 3.60, 5.80],
    "usThroughputIndex": [100.0, 100.0, 100.0, 100.0],

    # ---- SPACE VS TERRESTRIAL ----------------------------------------
    "spaceYears": [2026, 2027, 2028, 2029, 2030, 2031, 2032, 2033, 2034, 2035],
    "launchCost2026": 1500.0,      # $/kg to LEO
    "launchCostDecay": 0.22,       # -22%/yr on a Starship-class ramp
    "launchCostFloor": 180.0,      # $/kg asymptote
    "kgPerKwOrbital": 16.0,        # panels + radiators + compute + structure
    "orbitalLifeYears": 5.0,
    "orbitalHardwareCostPerKw": 5200.0,
    "terrestrialHardwareCostPerKw": 4100.0,
    "terrestrialShellCostPerKw": 9500.0,   # shell + power plant + cooling
    "terrestrialLifeYears": 6.0,
    "powerPrice2026": 62.0,        # $/MWh
    "powerPriceGrowth": 0.09,      # scarcity-driven escalation
    "orbitalPue": 1.02,            # no chillers; radiators only
    "terrestrialPue": 1.25,
    # PFLOP/s delivered per kW of IT load, and how fast that improves.
    "pflopsPerKw2026": 1.55,
    "pflopsPerKwGrowth": 0.34,
}


# ==========================================================================
# 3. MODEL  (Python side -- mirrored in JavaScript, verified by --self-test)
# ==========================================================================

C = MODEL_CONSTANTS


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _ai_share(year: int) -> float:
    """Fraction of leading-edge wafer capacity allocated to AI accelerators."""
    span = C["years"][-1] - C["baseYear"]
    t = (year - C["baseYear"]) / span
    return _lerp(C["aiShareStart"], C["aiShareEnd"], t)


def calc_logic_capacity(asml_tools: float, years: Sequence[int]) -> Dict[str, List[float]]:
    """Leading-edge wafer supply gated by EUV scanner availability.

    ``asml_tools`` is ASML's *annual* High-NA EUV output. Low-NA output is
    treated as exogenous (ASML has been shipping ~40-55 units/yr for years and
    is not the swing factor); High-NA is the lever, because single-exposure
    patterning is what makes N2/A14 economics work at volume.

    Returns per-year lists: installed Low-NA tools, installed High-NA tools,
    total leading-edge capacity (kWPM) and the AI-allocated slice of it.
    """
    low_na, high_na, total, ai_alloc = [], [], [], []
    for year in years:
        elapsed = year - C["baseYear"]
        tools_low = C["euvBase2024"] + C["euvAddsPerYear"] * elapsed
        high_years = max(0, year - C["highNaFirstProductionYear"] + 1)
        tools_high = asml_tools * high_years

        capacity = tools_low * C["kwpmPerLowNa"] + tools_high * C["kwpmPerHighNa"]

        low_na.append(tools_low)
        high_na.append(tools_high)
        total.append(capacity)
        ai_alloc.append(capacity * _ai_share(year))

    return {
        "lowNaTools": low_na,
        "highNaTools": high_na,
        "leadingEdgeKwpm": total,
        "aiAllocatedKwpm": ai_alloc,
    }


def calc_capex_by_year(capex_anchor: float, years: Sequence[int]) -> List[float]:
    """Grow (or shrink) the capex pipeline away from its anchor year."""
    return [
        capex_anchor * ((1.0 + C["capexGrowth"]) ** (year - C["capexAnchorYear"]))
        for year in years
    ]


def calc_fleet(capex_anchor: float, years: Sequence[int]) -> Dict[str, List[float]]:
    """Capex -> accelerator units -> wafer demand -> installed fleet.

    ``unitsPerYear`` is H100-equivalents *bought* in that year;
    ``cumulativeFleet`` is what is actually racked and drawing power, i.e. the
    running sum (nothing is retired inside the 2024-2030 window).
    """
    capex = calc_capex_by_year(capex_anchor, years)
    units, wafers, cumulative, power_gw = [], [], [], []
    running_units = 0.0
    running_gw = 0.0                         # accumulated per vintage below

    for i, year in enumerate(years):
        elapsed = year - C["baseYear"]
        price = C["dollarsPerH100e2024"] * ((1.0 - C["dollarsPerH100eDecay"]) ** elapsed)
        per_wafer = C["h100ePerWafer2024"] * ((1.0 + C["h100ePerWaferGrowth"]) ** elapsed)
        kw_each = C["kwPerH100e2024"] * ((1.0 - C["kwPerH100eDecay"]) ** elapsed)

        n_units = capex[i] * 1e9 * C["acceleratorShareOfCapex"] / price
        # wafers/yr -> kWPM (thousands of wafer starts per month)
        kwpm = n_units / per_wafer / 12.0 / 1000.0

        running_units += n_units
        running_gw += n_units * kw_each / 1e6   # this vintage's own draw

        units.append(n_units)
        wafers.append(kwpm)
        cumulative.append(running_units)
        power_gw.append(running_gw)

    return {
        "capexByYear": capex,
        "unitsPerYear": units,
        "waferDemandKwpm": wafers,
        "cumulativeFleet": cumulative,
        "fleetPowerGw": power_gw,
    }


def calc_memory(hbm_scaling_pct: float, years: Sequence[int]) -> Dict[str, List[float]]:
    """Per-accelerator bandwidth vs per-accelerator FLOPs.

    The ratio is expressed in **bytes per KFLOP**, which is just
    ``(TB/s) / (PFLOP/s)`` -- convenient because an H100 lands at ~3.4 and the
    numbers stay legible as the ratio collapses.
    """
    growth = hbm_scaling_pct / 100.0
    flops, bw, ratio = [], [], []

    for year in years:
        elapsed = year - C["baseYear"]
        f = C["flopsPerAccel2024"] * ((1.0 + C["flopsGrowth"]) ** elapsed)
        b = C["bwPerAccel2024"] * ((1.0 + growth) ** elapsed)
        flops.append(f)
        bw.append(b)
        ratio.append(b / f)

    return {
        "flopsPerAccel": flops,
        "bandwidthPerAccel": bw,
        "bytesPerKflop": ratio,
        "threshold": [C["memoryWallThreshold"]] * len(years),
    }


def calc_required_gw(capex_anchor: float, years: Sequence[int]) -> List[float]:
    """Gigawatts the accelerator fleet would draw if every unit bought is racked.

    Summed per vintage, so a 2030 accelerator is charged its own (much lower)
    watts-per-H100e rather than a 2024 one's.
    """
    return list(calc_fleet(capex_anchor, years)["fleetPowerGw"])


def calc_power_gap(target_gw: Sequence[float], lead_time: float) -> Dict[str, List[float]]:
    """Deliverable gigawatts vs what the fleet demands, via a commitment pipeline.

    Power is not bought, it is *commissioned*. The model runs two stages:

    1. **Commitment.** In year Y the industry commits to close the gap it can
       currently see (``required(Y) - installed(Y)``), capped by a physical
       ceiling: turbines, transformers, switchgear and interconnect queues. The
       ceiling grows ~25%/yr as the supply chain tools up, and shrinks with
       lead time -- a longer queue means less in flight at any moment.
    2. **Energisation.** That commitment lands ``lead_time`` years later.
       Fractional lead times interpolate between adjacent commitment years;
       commitments dated before the window energise at the pre-AI run rate,
       which is exactly why the early years look flat. Capacity built in 2025
       was committed when nobody was planning for this.

    ``target_gw`` is the required-GW series from :func:`calc_required_gw`.
    """
    n = len(target_gw)
    lead = max(lead_time, 0.25)
    lag_scale = C["leadTimeRefYears"] / lead

    installed: List[float] = []
    commitments: List[float] = []

    def commitment_at(idx: float) -> float:
        """Commitment made ``idx`` years after the base year (may be negative)."""
        if idx < 0.0:
            return C["preAiCommitmentGw"]
        lo = int(math.floor(idx))
        if lo >= len(commitments):
            lo = len(commitments) - 1
        hi = min(lo + 1, len(commitments) - 1)
        frac = idx - lo
        a = commitments[lo] if lo >= 0 else C["preAiCommitmentGw"]
        b = commitments[hi] if hi >= 0 else C["preAiCommitmentGw"]
        return a + (b - a) * frac

    for i in range(n):
        if i == 0:
            current = C["installedGw2024"]
        else:
            # What was committed lead_time years ago now energises. Every
            # commitment index we need here is < i, so it already exists.
            current = installed[i - 1] + commitment_at((i - 1) - lead + 1.0)
        installed.append(current)

        # This year's commitment, sized against the gap it can see now.
        ceiling = C["maxGwAddPerYear"] * lag_scale * ((1.0 + C["gwCeilingGrowth"]) ** i)
        gap = max(0.0, target_gw[i] - current)
        commitments.append(min(gap, ceiling))

    deficit = [max(0.0, target_gw[i] - installed[i]) for i in range(n)]
    return {
        "installedGw": installed,
        "requiredGw": list(target_gw),
        "deficitGw": deficit,
        "commitmentsGw": commitments,
    }


def calc_capex_split(total_capex: float) -> Dict[str, List[Any]]:
    """Break the headline capex number into where the money physically goes."""
    labels = [row[0] for row in C["capexSplit"]]
    shares = [row[1] for row in C["capexSplit"]]
    values = [total_capex * s for s in shares]
    return {"labels": labels, "shares": shares, "values": values}


def calc_gpu_economics(blended_rate: float) -> Dict[str, List[float]]:
    """Cumulative cash profit per GPU across a 60-month life.

    Three curves: the two rates the podcast anchors on (a $1.40/hr long-term
    contract and $2.40/hr surge pricing, both neocloud) plus a hyperscaler
    running at whatever blended rate the slider says. Capital is charged
    up-front and financing accrues monthly on the declining balance, which is
    the part that separates a 13.5%-cost-of-capital neocloud from a
    5%-cost-of-capital hyperscaler.
    """
    months = list(range(0, C["gpuLifetimeMonths"] + 1))
    hours_per_month = 8760.0 / 12.0

    def curve(rate: float, util: float, capex: float, opex: float, wacc: float) -> List[float]:
        out = [-capex]
        cash = -capex
        for m in range(1, len(months)):
            revenue = rate * util * hours_per_month
            # financing on the un-recovered capital balance
            outstanding = max(0.0, capex * (1.0 - (m - 1) / C["gpuLifetimeMonths"]))
            finance = outstanding * wacc / 12.0
            cash += revenue - opex - finance
            out.append(cash)
        return out

    return {
        "months": [float(m) for m in months],
        "neocloudContract": curve(
            C["neocloudContractRate"], C["neocloudUtilContract"],
            C["neocloudCapexPerGpu"], C["neocloudOpexPerGpuMonth"],
            C["neocloudCostOfCapital"],
        ),
        "neocloudSurge": curve(
            C["neocloudSurgeRate"], C["neocloudUtilSurge"],
            C["neocloudCapexPerGpu"], C["neocloudOpexPerGpuMonth"],
            C["neocloudCostOfCapital"],
        ),
        "hyperscalerBlended": curve(
            blended_rate, C["hyperscalerUtil"],
            C["hyperscalerCapexPerGpu"], C["hyperscalerOpexPerGpuMonth"],
            C["hyperscalerCostOfCapital"],
        ),
    }


def calc_geopolitics(asml_tools: float) -> Dict[str, List[float]]:
    """US (EUV single-exposure) vs China (DUV multi-patterning) throughput.

    China's index is the reciprocal of the multi-patterning cost/yield penalty:
    every extra litho-etch cycle burns tool-hours and adds defect opportunities,
    so good die per tool-year falls roughly as 1/multiplier. The US index gets a
    modest lift at N2/A14 from High-NA, which is exactly the divergence the
    export controls are designed to create.
    """
    us, cn = [], []
    for i, _node in enumerate(C["nodes"]):
        base = C["usThroughputIndex"][i]
        # High-NA only bites at the two most advanced nodes.
        if i >= 2:
            lift = 1.0 + 0.30 * min(1.0, asml_tools / C["defaults"]["highNaTools"])
        else:
            lift = 1.0
        us.append(base * lift)
        cn.append(base / C["duvCostMultiplier"][i])
    return {"nodes": list(C["nodes"]), "usIndex": us, "chinaIndex": cn,
            "costMultiplier": list(C["duvCostMultiplier"])}


def calc_space_vs_terrestrial(power_price_growth_scale: float = 1.0) -> Dict[str, List[float]]:
    """$ per PFLOP-hour delivered, in orbit vs on Earth.

    Orbit trades a brutal up-front mass cost (launch, panels and especially
    radiators) for effectively free power and no cooling plant. Earth trades
    cheap hardware for an electricity bill that escalates as the grid tightens.
    Both are amortised over their service life and expressed per PFLOP-hour.
    """
    years = C["spaceYears"]
    space, terra, launch = [], [], []

    for year in years:
        elapsed = year - years[0]

        # ---- orbital ----------------------------------------------------
        lc = C["launchCost2026"] * ((1.0 - C["launchCostDecay"]) ** elapsed)
        lc = max(lc, C["launchCostFloor"])
        launch.append(lc)

        launch_per_kw = lc * C["kgPerKwOrbital"]
        capital_per_kw = launch_per_kw + C["orbitalHardwareCostPerKw"]
        hours = C["orbitalLifeYears"] * 8760.0
        orbital_cost_per_kwh = capital_per_kw / hours   # power itself is free

        # ---- terrestrial -------------------------------------------------
        t_capital = C["terrestrialHardwareCostPerKw"] + C["terrestrialShellCostPerKw"]
        t_hours = C["terrestrialLifeYears"] * 8760.0
        growth = C["powerPriceGrowth"] * power_price_growth_scale
        price_mwh = C["powerPrice2026"] * ((1.0 + growth) ** elapsed)
        energy_per_kwh = price_mwh / 1000.0 * C["terrestrialPue"]
        terra_cost_per_kwh = t_capital / t_hours + energy_per_kwh

        # ---- convert $/kWh of IT load -> $/PFLOP-hour ---------------------
        pflops_per_kw = C["pflopsPerKw2026"] * ((1.0 + C["pflopsPerKwGrowth"]) ** elapsed)
        space.append(orbital_cost_per_kwh * C["orbitalPue"] / pflops_per_kw)
        terra.append(terra_cost_per_kwh / pflops_per_kw)

    return {"years": list(years), "spaceCost": space,
            "terrestrialCost": terra, "launchCost": launch}


# --------------------------------------------------------------------------
# Derived state: everything the KPI cards and charts need, in one call.
# --------------------------------------------------------------------------

def compute_state(capex: float, rate: float, high_na: float,
                  lead_time: float, hbm_scaling: float) -> Dict[str, Any]:
    """Run the whole model for one slider configuration."""
    years = C["years"]
    logic = calc_logic_capacity(high_na, years)
    fleet = calc_fleet(capex, years)
    memory = calc_memory(hbm_scaling, years)
    required = calc_required_gw(capex, years)
    power = calc_power_gap(required, lead_time)
    econ = calc_gpu_economics(rate)
    geo = calc_geopolitics(high_na)
    split = calc_capex_split(capex)

    fi = years.index(C["focusYear"])

    # --- bottleneck pressure: three ratios on one comparable scale --------
    # Each is "demand over what can be supplied"; >1 means that resource is
    # actively binding. The largest wins.
    logic_pressure = fleet["waferDemandKwpm"][fi] / max(logic["aiAllocatedKwpm"][fi], 1e-9)
    memory_pressure = C["memoryWallThreshold"] / max(memory["bytesPerKflop"][fi], 1e-9)
    power_pressure = required[fi] / max(power["installedGw"][fi], 1e-9)

    pressures = [("Logic", logic_pressure), ("Memory", memory_pressure), ("Power", power_pressure)]
    pressures.sort(key=lambda kv: kv[1], reverse=True)

    # A power-starved grid bids up electricity, which is what actually moves the
    # terrestrial side of the orbital comparison -- so the space chart responds
    # to the capex and lead-time sliders rather than sitting inert.
    price_scale = 1.0 + 0.45 * min(max(power_pressure - 1.0, 0.0), 2.5)
    space = calc_space_vs_terrestrial(price_scale)

    # --- blended compute cost at the focus year ---------------------------
    si = space["years"].index(C["focusYear"]) if C["focusYear"] in space["years"] else 0
    blended_cost = space["terrestrialCost"][si]

    return {
        "logic": logic, "fleet": fleet, "memory": memory, "power": power,
        "econ": econ, "geo": geo, "space": space, "capexSplit": split,
        "powerPriceScale": price_scale,
        "kpi": {
            "bottleneck": pressures[0][0],
            "bottleneckPressure": pressures[0][1],
            "runnerUp": pressures[1][0],
            "runnerUpPressure": pressures[1][1],
            "pressures": dict(pressures),
            "fleetSize": fleet["cumulativeFleet"][fi],
            "powerDeficit": power["deficitGw"][fi],
            "requiredGw": required[fi],
            "installedGw": power["installedGw"][fi],
            "blendedCost": blended_cost,
            "bytesPerKflop": memory["bytesPerKflop"][fi],
        },
    }


# ==========================================================================
# 4. FIGURES
# ==========================================================================

HOVER_LABEL = dict(
    bgcolor=THEME["surface_2"],
    bordercolor=THEME["border_solid"],
    font=dict(color=THEME["text"], family=FONT_STACK, size=12),
)


def _base_layout(y_title: str, x_title: str = "", **kwargs: Any) -> Dict[str, Any]:
    """Shared chart chrome: hairline grid, recessive axes, legend up top."""
    layout: Dict[str, Any] = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_STACK, size=12, color=THEME["text_2"]),
        margin=dict(l=64, r=104, t=54, b=52),
        height=380,
        hoverlabel=HOVER_LABEL,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            font=dict(size=11.5, color=THEME["text_2"]),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            title=dict(text=x_title, font=dict(size=11, color=THEME["text_muted"])),
            showgrid=False,
            zeroline=False,
            linecolor=THEME["axis"],
            linewidth=1,
            ticks="outside",
            ticklen=4,
            tickcolor=THEME["axis"],
            tickfont=dict(size=11, color=THEME["text_muted"]),
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(size=11, color=THEME["text_muted"])),
            showgrid=True,
            gridcolor=THEME["grid"],
            gridwidth=1,
            zeroline=False,
            linecolor="rgba(0,0,0,0)",
            ticks="",
            tickfont=dict(size=11, color=THEME["text_muted"]),
        ),
    )
    layout.update(kwargs)
    return layout


def _endpoint_text(labels_len: int, label: str) -> List[str]:
    """Direct-label the final point only -- never a number on every point."""
    return [""] * (labels_len - 1) + [label]


def _line(x: Sequence[Any], y: Sequence[float], name: str, color: str,
          label: str | None = None, fill: str | None = None,
          dash: str | None = None, hovertemplate: str = "%{y:.1f}") -> go.Scatter:
    mode = "lines+text" if label else "lines"
    return go.Scatter(
        x=list(x), y=list(y), name=name, mode=mode,
        line=dict(color=color, width=2, dash=dash or "solid", shape="spline", smoothing=0.5),
        fill="tozeroy" if fill else None,
        fillcolor=fill,
        text=_endpoint_text(len(x), label) if label else None,
        textposition="middle right",
        textfont=dict(size=11, color=THEME["text_2"], family=FONT_STACK),
        cliponaxis=False,
        hovertemplate=hovertemplate + "<extra></extra>",
    )


def _crossing_index(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Fractional index where series ``a`` crosses below ``b``, else None.

    Mirrors ``crossingIndex`` in the UI script so the initial server-side
    annotation lands in the same place the first client-side update will put it.
    """
    for i in range(1, len(a)):
        prev, cur = a[i - 1] - b[i - 1], a[i] - b[i]
        if prev >= 0 > cur:
            span = prev - cur
            return float(i) if span == 0 else (i - 1) + prev / span
    return None


def _at(series: Sequence[float], idx: float) -> float:
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(series) - 1)
    return series[lo] + (series[hi] - series[lo]) * (idx - lo)


def _annotation(x: Any, y: float, text: str, ax: int = 0, ay: int = -34,
                color: str | None = None) -> Dict[str, Any]:
    return dict(
        x=x, y=y, text=text, showarrow=True, arrowhead=0, arrowsize=1,
        arrowwidth=1, arrowcolor=color or THEME["accent_amber"],
        ax=ax, ay=ay, xref="x", yref="y", align="left",
        font=dict(size=11, color=color or THEME["accent_amber"], family=FONT_STACK),
        bgcolor="rgba(19,26,35,0.86)", borderpad=4,
    )


# ---- Tab 1 ---------------------------------------------------------------

def fig_logic(state: Dict[str, Any]) -> go.Figure:
    """Chart A -- EUV-gated wafer supply vs GPU wafer demand."""
    years = C["years"]
    supply = state["logic"]["aiAllocatedKwpm"]
    demand = state["fleet"]["waferDemandKwpm"]

    fig = go.Figure([
        _line(years, supply, "AI-allocated leading-edge supply", THEME["series_1"],
              label="Supply", fill=FILL_1,
              hovertemplate="<b>%{x}</b><br>Supply %{y:.1f} kWPM"),
        _line(years, demand, "GPU wafer demand", THEME["series_2"],
              label="Demand",
              hovertemplate="<b>%{x}</b><br>Demand %{y:.1f} kWPM"),
    ])
    fig.update_layout(**_base_layout("Wafer starts per month (thousands)"))
    fig.update_layout(
        hovermode="x unified",
        xaxis=dict(range=[years[0] - 0.12, years[-1] + 0.12], dtick=1),
        annotations=[_annotation(
            2027, supply[years.index(2027)],
            "High-NA enters production", ax=-6, ay=-42,
        )],
    )
    return fig


def fig_memory(state: Dict[str, Any]) -> go.Figure:
    """Chart B -- bytes per KFLOP collapsing toward the memory wall."""
    years = C["years"]
    ratio = state["memory"]["bytesPerKflop"]
    wall = C["memoryWallThreshold"]

    fig = go.Figure([
        _line(years, ratio, "HBM bytes per KFLOP", THEME["series_2"],
              label="Ratio", fill=FILL_2,
              hovertemplate="<b>%{x}</b><br>%{y:.2f} B/KFLOP"),
        _line(years, [wall] * len(years), f"Memory wall ({wall:.2f} B/KFLOP)",
              THEME["series_3"], dash="dash",
              hovertemplate="Memory wall %{y:.2f} B/KFLOP"),
    ])
    fig.update_layout(**_base_layout("Bytes per KFLOP  (TB/s per PFLOP/s)"))
    fig.update_layout(
        hovermode="x unified",
        xaxis=dict(range=[years[0] - 0.12, years[-1] + 0.12], dtick=1),
        yaxis=dict(rangemode="tozero"),
        annotations=[_annotation(2027, wall, "crossing", ax=0, ay=-40)],
    )
    return fig


def fig_power(state: Dict[str, Any]) -> go.Figure:
    """Chart C -- required vs installed gigawatts, and the lag between them."""
    years = C["years"]
    required = state["power"]["requiredGw"]
    installed = state["power"]["installedGw"]

    fig = go.Figure([
        _line(years, required, "Required by fleet", THEME["series_2"],
              label="Required",
              hovertemplate="<b>%{x}</b><br>Required %{y:.1f} GW"),
        _line(years, installed, "Installed & energised", THEME["series_1"],
              label="Installed", fill=FILL_1,
              hovertemplate="<b>%{x}</b><br>Installed %{y:.1f} GW"),
    ])
    fig.update_layout(**_base_layout("Gigawatts"))
    fig.update_layout(
        hovermode="x unified",
        xaxis=dict(range=[years[0] - 0.12, years[-1] + 0.12], dtick=1),
        annotations=[_annotation(
            C["focusYear"], required[years.index(C["focusYear"])],
            "deficit", ax=-4, ay=-38, color=THEME["critical"],
        )],
    )
    return fig


# ---- Tab 2 ---------------------------------------------------------------

def fig_capex_waterfall(state: Dict[str, Any]) -> go.Figure:
    """Where a year of hyperscaler capex physically goes."""
    split = state["capexSplit"]
    labels = split["labels"] + ["Total"]
    values = split["values"] + [0.0]
    measures = ["relative"] * len(split["labels"]) + ["total"]
    text = [f"${v:,.0f}B" for v in split["values"]] + [f"${sum(split['values']):,.0f}B"]

    fig = go.Figure(go.Waterfall(
        orientation="v",
        measure=measures,
        x=labels,
        y=values,
        text=text,
        textposition="outside",
        textfont=dict(size=11, color=THEME["text_2"], family=FONT_STACK),
        cliponaxis=False,
        connector=dict(line=dict(color=THEME["axis"], width=1)),
        increasing=dict(marker=dict(color=THEME["series_1"])),
        decreasing=dict(marker=dict(color=THEME["series_3"])),
        totals=dict(marker=dict(color=THEME["series_2"])),
        hovertemplate="<b>%{x}</b><br>$%{y:,.0f}B<extra></extra>",
    ))
    fig.update_layout(**_base_layout("$ Billions per year"))
    fig.update_layout(
        # Waterfall traces read waterfallgap, not bargap -- thin marks, per the
        # house style; saturated fills are for small marks, never large blocks.
        height=420, showlegend=False, hovermode="closest", waterfallgap=0.52,
        margin=dict(l=64, r=32, t=44, b=96),
        xaxis=dict(tickangle=-32, tickfont=dict(size=10.5, color=THEME["text_muted"])),
    )
    return fig


def fig_economics(state: Dict[str, Any]) -> go.Figure:
    """Cumulative cash profit per GPU across a 60-month life."""
    econ = state["econ"]
    months = econ["months"]

    fig = go.Figure([
        _line(months, [v / 1000 for v in econ["neocloudSurge"]],
              f"Neocloud @ ${C['neocloudSurgeRate']:.2f}/hr surge", THEME["series_3"],
              label="Surge",
              hovertemplate="Month %{x:.0f}<br>$%{y:,.1f}k"),
        _line(months, [v / 1000 for v in econ["hyperscalerBlended"]],
              "Hyperscaler @ blended rate", THEME["series_1"],
              label="Hyperscaler",
              hovertemplate="Month %{x:.0f}<br>$%{y:,.1f}k"),
        _line(months, [v / 1000 for v in econ["neocloudContract"]],
              f"Neocloud @ ${C['neocloudContractRate']:.2f}/hr contract", THEME["series_2"],
              label="Contract",
              hovertemplate="Month %{x:.0f}<br>$%{y:,.1f}k"),
    ])
    fig.update_layout(**_base_layout("Cumulative cash per GPU ($ thousands)", "Months in service"))
    fig.update_layout(
        height=420, hovermode="x unified",
        xaxis=dict(range=[0, C["gpuLifetimeMonths"] + 1], dtick=12),
        shapes=[dict(
            type="line", xref="x", yref="y",
            x0=0, x1=C["gpuLifetimeMonths"], y0=0, y1=0,
            line=dict(color=THEME["axis"], width=1),
        )],
        annotations=[_annotation(31, 0, "breakeven", ax=0, ay=-36)],
    )
    return fig


# ---- Tab 3 ---------------------------------------------------------------

def fig_geopolitics(state: Dict[str, Any]) -> go.Figure:
    """US EUV single-exposure vs China DUV multi-patterning throughput."""
    geo = state["geo"]
    mult = geo["costMultiplier"]

    fig = go.Figure([
        go.Bar(
            x=geo["nodes"], y=geo["usIndex"], name="US / allied  (EUV single-exposure)",
            marker=dict(color=THEME["series_1"], line=dict(color=THEME["surface"], width=2)),
            text=[f"{v:.0f}" for v in geo["usIndex"]],
            textposition="outside", cliponaxis=False,
            textfont=dict(size=11, color=THEME["text_2"], family=FONT_STACK),
            hovertemplate="<b>%{x}</b><br>US index %{y:.0f}<extra></extra>",
            insidetextanchor="end",
        ),
        go.Bar(
            x=geo["nodes"], y=geo["chinaIndex"], name="China  (DUV multi-patterning)",
            marker=dict(color=THEME["series_2"], line=dict(color=THEME["surface"], width=2)),
            text=[f"{v:.0f}" for v in geo["chinaIndex"]],
            textposition="outside", cliponaxis=False,
            textfont=dict(size=11, color=THEME["text_2"], family=FONT_STACK),
            hovertemplate="<b>%{x}</b><br>China index %{y:.0f}<br>"
                          "Multi-patterning penalty %{customdata:.1f}×<extra></extra>",
            customdata=mult,
        ),
    ])
    fig.update_layout(**_base_layout("Good die per tool-year  (EUV baseline = 100)"))
    fig.update_layout(
        barmode="group", bargap=0.42, bargroupgap=0.08,
        hovermode="closest", height=400,
        margin=dict(l=64, r=32, t=54, b=64),
        yaxis=dict(rangemode="tozero"),
        # The penalty is a property of the node, so it rides on the tick label
        # rather than crowding the bars.
        xaxis=dict(
            tickmode="array",
            tickvals=geo["nodes"],
            ticktext=[f"{n}<br><span style='color:{THEME['accent_amber']}'>"
                      f"{m:.1f}× DUV penalty</span>" for n, m in zip(geo["nodes"], mult)],
        ),
        uniformtext=dict(minsize=10, mode="show"),
    )
    return fig


def fig_space(state: Dict[str, Any]) -> go.Figure:
    """Orbital vs terrestrial cost per PFLOP-hour delivered."""
    sp = state["space"]
    years = sp["years"]

    fig = go.Figure([
        _line(years, sp["terrestrialCost"], "Terrestrial  (grid power + shell)",
              THEME["series_1"], label="Earth",
              hovertemplate="<b>%{x}</b><br>$%{y:.4f} / PFLOP-hr"),
        _line(years, sp["spaceCost"], "Orbital  (launch mass + radiators)",
              THEME["series_2"], label="Orbit",
              hovertemplate="<b>%{x}</b><br>$%{y:.4f} / PFLOP-hr"),
    ])
    fig.update_layout(**_base_layout("$ per PFLOP-hour delivered  (log scale)"))

    # On a log axis Plotly reads annotation y in log10 units, not data units.
    idx = _crossing_index(sp["spaceCost"], sp["terrestrialCost"])
    if idx is None:
        cross = dict(x=years[len(years) // 2], y=math.log10(sp["terrestrialCost"][len(years) // 2]),
                     text="no crossover", visible=False)
    else:
        cross = dict(x=years[0] + idx, y=math.log10(_at(sp["terrestrialCost"], idx)),
                     text=f"orbital undercuts Earth · {years[0] + idx:.1f}", visible=True)

    fig.update_layout(
        height=400, hovermode="x unified",
        xaxis=dict(range=[years[0] - 0.15, years[-1] + 0.15], dtick=1),
        # Plotly's automatic log ticks crowd into an unreadable block at this
        # range, so the decade-and-a-half steps are named explicitly.
        yaxis=dict(
            type="log", tickmode="array",
            tickvals=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0],
            ticktext=["$0.005", "$0.01", "$0.02", "$0.05", "$0.10",
                      "$0.20", "$0.50", "$1.00", "$2.00"],
        ),
        annotations=[dict(_annotation(cross["x"], cross["y"], cross["text"], ax=0, ay=-44),
                          visible=cross["visible"])],
    )
    return fig


# ==========================================================================
# 5. THE MODEL, MIRRORED IN JAVASCRIPT
# ==========================================================================
#
# Constants are injected from MODEL_CONSTANTS rather than retyped, so only the
# *formulas* below are written twice. `--self-test` runs this exact source under
# node and diffs every series against the Python model, which turns "I mirrored
# it carefully" into something the build actually checks.

MODEL_JS = r"""
const C = __CONSTANTS__;

const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

function aiShare(year) {
  const span = C.years[C.years.length - 1] - C.baseYear;
  return lerp(C.aiShareStart, C.aiShareEnd, (year - C.baseYear) / span);
}

function calcLogicCapacity(asmlTools, years) {
  const lowNaTools = [], highNaTools = [], leadingEdgeKwpm = [], aiAllocatedKwpm = [];
  for (const year of years) {
    const elapsed = year - C.baseYear;
    const toolsLow = C.euvBase2024 + C.euvAddsPerYear * elapsed;
    const highYears = Math.max(0, year - C.highNaFirstProductionYear + 1);
    const toolsHigh = asmlTools * highYears;
    const capacity = toolsLow * C.kwpmPerLowNa + toolsHigh * C.kwpmPerHighNa;
    lowNaTools.push(toolsLow);
    highNaTools.push(toolsHigh);
    leadingEdgeKwpm.push(capacity);
    aiAllocatedKwpm.push(capacity * aiShare(year));
  }
  return { lowNaTools, highNaTools, leadingEdgeKwpm, aiAllocatedKwpm };
}

function calcCapexByYear(capexAnchor, years) {
  return years.map(y => capexAnchor * Math.pow(1 + C.capexGrowth, y - C.capexAnchorYear));
}

function calcFleet(capexAnchor, years) {
  const capexByYear = calcCapexByYear(capexAnchor, years);
  const unitsPerYear = [], waferDemandKwpm = [], cumulativeFleet = [], fleetPowerGw = [];
  let runningUnits = 0, runningGw = 0;
  years.forEach((year, i) => {
    const elapsed = year - C.baseYear;
    const price = C.dollarsPerH100e2024 * Math.pow(1 - C.dollarsPerH100eDecay, elapsed);
    const perWafer = C.h100ePerWafer2024 * Math.pow(1 + C.h100ePerWaferGrowth, elapsed);
    const kwEach = C.kwPerH100e2024 * Math.pow(1 - C.kwPerH100eDecay, elapsed);
    const nUnits = capexByYear[i] * 1e9 * C.acceleratorShareOfCapex / price;
    const kwpm = nUnits / perWafer / 12 / 1000;
    runningUnits += nUnits;
    runningGw += nUnits * kwEach / 1e6;
    unitsPerYear.push(nUnits);
    waferDemandKwpm.push(kwpm);
    cumulativeFleet.push(runningUnits);
    fleetPowerGw.push(runningGw);
  });
  return { capexByYear, unitsPerYear, waferDemandKwpm, cumulativeFleet, fleetPowerGw };
}

function calcMemory(hbmScalingPct, years) {
  const growth = hbmScalingPct / 100;
  const flopsPerAccel = [], bandwidthPerAccel = [], bytesPerKflop = [];
  for (const year of years) {
    const elapsed = year - C.baseYear;
    const f = C.flopsPerAccel2024 * Math.pow(1 + C.flopsGrowth, elapsed);
    const b = C.bwPerAccel2024 * Math.pow(1 + growth, elapsed);
    flopsPerAccel.push(f);
    bandwidthPerAccel.push(b);
    bytesPerKflop.push(b / f);
  }
  return {
    flopsPerAccel, bandwidthPerAccel, bytesPerKflop,
    threshold: years.map(() => C.memoryWallThreshold),
  };
}

function calcRequiredGw(capexAnchor, years) {
  return calcFleet(capexAnchor, years).fleetPowerGw.slice();
}

function calcPowerGap(targetGw, leadTime) {
  const n = targetGw.length;
  const lead = Math.max(leadTime, 0.25);
  const lagScale = C.leadTimeRefYears / lead;
  const installed = [], commitments = [];

  function commitmentAt(idx) {
    if (idx < 0) return C.preAiCommitmentGw;
    let lo = Math.floor(idx);
    if (lo >= commitments.length) lo = commitments.length - 1;
    const hi = Math.min(lo + 1, commitments.length - 1);
    const frac = idx - lo;
    const a = lo >= 0 ? commitments[lo] : C.preAiCommitmentGw;
    const b = hi >= 0 ? commitments[hi] : C.preAiCommitmentGw;
    return a + (b - a) * frac;
  }

  for (let i = 0; i < n; i++) {
    let current;
    if (i === 0) current = C.installedGw2024;
    else current = installed[i - 1] + commitmentAt((i - 1) - lead + 1);
    installed.push(current);
    const ceiling = C.maxGwAddPerYear * lagScale * Math.pow(1 + C.gwCeilingGrowth, i);
    const gap = Math.max(0, targetGw[i] - current);
    commitments.push(Math.min(gap, ceiling));
  }

  const deficitGw = targetGw.map((t, i) => Math.max(0, t - installed[i]));
  return { installedGw: installed, requiredGw: targetGw.slice(), deficitGw, commitmentsGw: commitments };
}

function calcCapexSplit(totalCapex) {
  return {
    labels: C.capexSplit.map(r => r[0]),
    shares: C.capexSplit.map(r => r[1]),
    values: C.capexSplit.map(r => totalCapex * r[1]),
  };
}

function calcGpuEconomics(blendedRate) {
  const months = [];
  for (let m = 0; m <= C.gpuLifetimeMonths; m++) months.push(m);
  const hoursPerMonth = 8760 / 12;

  function curve(rate, util, capex, opex, wacc) {
    const out = [-capex];
    let cash = -capex;
    for (let m = 1; m < months.length; m++) {
      const revenue = rate * util * hoursPerMonth;
      const outstanding = Math.max(0, capex * (1 - (m - 1) / C.gpuLifetimeMonths));
      const finance = outstanding * wacc / 12;
      cash += revenue - opex - finance;
      out.push(cash);
    }
    return out;
  }

  return {
    months: months.map(Number),
    neocloudContract: curve(C.neocloudContractRate, C.neocloudUtilContract,
      C.neocloudCapexPerGpu, C.neocloudOpexPerGpuMonth, C.neocloudCostOfCapital),
    neocloudSurge: curve(C.neocloudSurgeRate, C.neocloudUtilSurge,
      C.neocloudCapexPerGpu, C.neocloudOpexPerGpuMonth, C.neocloudCostOfCapital),
    hyperscalerBlended: curve(blendedRate, C.hyperscalerUtil,
      C.hyperscalerCapexPerGpu, C.hyperscalerOpexPerGpuMonth, C.hyperscalerCostOfCapital),
  };
}

function calcGeopolitics(asmlTools) {
  const usIndex = [], chinaIndex = [];
  C.nodes.forEach((_node, i) => {
    const base = C.usThroughputIndex[i];
    const lift = i >= 2 ? 1 + 0.30 * Math.min(1, asmlTools / C.defaults.highNaTools) : 1;
    usIndex.push(base * lift);
    chinaIndex.push(base / C.duvCostMultiplier[i]);
  });
  return { nodes: C.nodes.slice(), usIndex, chinaIndex, costMultiplier: C.duvCostMultiplier.slice() };
}

function calcSpaceVsTerrestrial(powerPriceGrowthScale) {
  const scale = powerPriceGrowthScale === undefined ? 1 : powerPriceGrowthScale;
  const years = C.spaceYears;
  const spaceCost = [], terrestrialCost = [], launchCost = [];

  for (const year of years) {
    const elapsed = year - years[0];

    let lc = C.launchCost2026 * Math.pow(1 - C.launchCostDecay, elapsed);
    lc = Math.max(lc, C.launchCostFloor);
    launchCost.push(lc);

    const launchPerKw = lc * C.kgPerKwOrbital;
    const capitalPerKw = launchPerKw + C.orbitalHardwareCostPerKw;
    const hours = C.orbitalLifeYears * 8760;
    const orbitalCostPerKwh = capitalPerKw / hours;

    const tCapital = C.terrestrialHardwareCostPerKw + C.terrestrialShellCostPerKw;
    const tHours = C.terrestrialLifeYears * 8760;
    const growth = C.powerPriceGrowth * scale;
    const priceMwh = C.powerPrice2026 * Math.pow(1 + growth, elapsed);
    const energyPerKwh = priceMwh / 1000 * C.terrestrialPue;
    const terraCostPerKwh = tCapital / tHours + energyPerKwh;

    const pflopsPerKw = C.pflopsPerKw2026 * Math.pow(1 + C.pflopsPerKwGrowth, elapsed);
    spaceCost.push(orbitalCostPerKwh * C.orbitalPue / pflopsPerKw);
    terrestrialCost.push(terraCostPerKwh / pflopsPerKw);
  }
  return { years: years.slice(), spaceCost, terrestrialCost, launchCost };
}

function computeState(capex, rate, highNa, leadTime, hbmScaling) {
  const years = C.years;
  const logic = calcLogicCapacity(highNa, years);
  const fleet = calcFleet(capex, years);
  const memory = calcMemory(hbmScaling, years);
  const required = calcRequiredGw(capex, years);
  const power = calcPowerGap(required, leadTime);
  const econ = calcGpuEconomics(rate);
  const geo = calcGeopolitics(highNa);
  const capexSplit = calcCapexSplit(capex);

  const fi = years.indexOf(C.focusYear);

  const logicPressure = fleet.waferDemandKwpm[fi] / Math.max(logic.aiAllocatedKwpm[fi], 1e-9);
  const memoryPressure = C.memoryWallThreshold / Math.max(memory.bytesPerKflop[fi], 1e-9);
  const powerPressure = required[fi] / Math.max(power.installedGw[fi], 1e-9);

  const ranked = [["Logic", logicPressure], ["Memory", memoryPressure], ["Power", powerPressure]];
  ranked.sort((a, b) => b[1] - a[1]);

  const powerPriceScale = 1 + 0.45 * clamp(powerPressure - 1, 0, 2.5);
  const space = calcSpaceVsTerrestrial(powerPriceScale);

  const si = space.years.indexOf(C.focusYear) >= 0 ? space.years.indexOf(C.focusYear) : 0;

  const pressures = {};
  ranked.forEach(([k, v]) => { pressures[k] = v; });

  return {
    logic, fleet, memory, power, econ, geo, space, capexSplit, powerPriceScale,
    kpi: {
      bottleneck: ranked[0][0],
      bottleneckPressure: ranked[0][1],
      runnerUp: ranked[1][0],
      runnerUpPressure: ranked[1][1],
      pressures,
      fleetSize: fleet.cumulativeFleet[fi],
      powerDeficit: power.deficitGw[fi],
      requiredGw: required[fi],
      installedGw: power.installedGw[fi],
      blendedCost: space.terrestrialCost[si],
      bytesPerKflop: memory.bytesPerKflop[fi],
    },
  };
}
"""


def _model_js() -> str:
    """The JS model with constants injected from the Python source of truth."""
    return MODEL_JS.replace("__CONSTANTS__", json.dumps(MODEL_CONSTANTS, indent=2))


# ==========================================================================
# 6. SELF-TEST -- Python/JavaScript model parity
# ==========================================================================

# Deliberately includes the corners: a starved High-NA pipeline, an instant
# grid, a seven-year interconnect queue, and an HBM roadmap that outruns
# compute. Each flips which resource binds first, so the comparison exercises
# every branch rather than the happy path.
_SELF_TEST_CASES: List[Dict[str, float]] = [
    {"capex": 600.0, "rate": 1.80, "highNa": 20.0, "leadTime": 3.5, "hbmScaling": 25.0},
    {"capex": 350.0, "rate": 1.00, "highNa": 0.0,  "leadTime": 1.0, "hbmScaling": 10.0},
    {"capex": 1000.0, "rate": 3.50, "highNa": 60.0, "leadTime": 7.0, "hbmScaling": 60.0},
    {"capex": 1200.0, "rate": 2.40, "highNa": 4.0,  "leadTime": 2.0, "hbmScaling": 45.0},
    {"capex": 425.0, "rate": 1.40, "highNa": 33.0, "leadTime": 5.25, "hbmScaling": 33.0},
]

_SELF_TEST_HARNESS = """
const cases = __CASES__;
const out = cases.map(c => computeState(c.capex, c.rate, c.highNa, c.leadTime, c.hbmScaling));
process.stdout.write(JSON.stringify(out));
"""


def _flatten(obj: Any, prefix: str = "") -> Dict[str, Any]:
    """Flatten nested dicts/lists to dotted paths so mismatches name themselves."""
    flat: Dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flat.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            flat.update(_flatten(v, f"{prefix}[{i}]"))
    else:
        flat[prefix] = obj
    return flat


def run_self_test(tolerance: float = 1e-9) -> bool:
    """Run the embedded JS model under node and diff it against Python."""
    node = shutil.which("node") or shutil.which("nodejs")
    if node is None:
        print("SKIP: node not found on PATH -- cannot verify Python/JS model parity.")
        print("      Install Node.js to run this check. The dashboard itself is unaffected.")
        return True

    script = _model_js() + _SELF_TEST_HARNESS.replace("__CASES__", json.dumps(_SELF_TEST_CASES))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model_parity.js")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(script)
        proc = subprocess.run([node, path], capture_output=True, text=True)

    if proc.returncode != 0:
        print("FAIL: the JavaScript model threw.\n" + proc.stderr.strip())
        return False

    js_states = json.loads(proc.stdout)
    failures: List[str] = []
    compared = 0

    for case, js_state in zip(_SELF_TEST_CASES, js_states):
        py_state = compute_state(
            case["capex"], case["rate"], case["highNa"],
            case["leadTime"], case["hbmScaling"],
        )
        py_flat = _flatten(py_state)
        js_flat = _flatten(js_state)

        only_py = sorted(set(py_flat) - set(js_flat))
        only_js = sorted(set(js_flat) - set(py_flat))
        for key in only_py:
            failures.append(f"{case} :: missing in JS: {key}")
        for key in only_js:
            failures.append(f"{case} :: missing in Python: {key}")

        for key in sorted(set(py_flat) & set(js_flat)):
            a, b = py_flat[key], js_flat[key]
            compared += 1
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
                    and not isinstance(a, bool) and not isinstance(b, bool):
                if not np.isclose(a, b, rtol=tolerance, atol=tolerance):
                    failures.append(f"{case} :: {key}: python={a!r} js={b!r}")
            elif a != b:
                failures.append(f"{case} :: {key}: python={a!r} js={b!r}")

    if failures:
        print(f"FAIL: {len(failures)} mismatch(es) between the Python and JS models:")
        for line in failures[:25]:
            print("   " + line)
        if len(failures) > 25:
            print(f"   ... and {len(failures) - 25} more")
        return False

    print(f"PASS: Python and JS models agree on {compared:,} values "
          f"across {len(_SELF_TEST_CASES)} slider configurations "
          f"(relative tolerance {tolerance:g}).")
    return True


# ==========================================================================
# 7. TABULAR EXPORT
# ==========================================================================

def model_frames(state: Dict[str, Any]) -> Dict[str, "pd.DataFrame"]:
    """Every modelled series as DataFrames, one per chart block.

    Useful on its own -- import this module in a notebook and you get the same
    numbers the dashboard draws, without going through the HTML.
    """
    years = C["years"]
    logic, fleet, memory = state["logic"], state["fleet"], state["memory"]
    power, econ, geo, space = state["power"], state["econ"], state["geo"], state["space"]
    split = state["capexSplit"]

    return {
        "logic": pd.DataFrame({
            "year": years,
            "low_na_tools": logic["lowNaTools"],
            "high_na_tools": logic["highNaTools"],
            "leading_edge_kwpm": logic["leadingEdgeKwpm"],
            "ai_allocated_supply_kwpm": logic["aiAllocatedKwpm"],
            "gpu_wafer_demand_kwpm": fleet["waferDemandKwpm"],
        }),
        "memory": pd.DataFrame({
            "year": years,
            "flops_per_accel_pflops": memory["flopsPerAccel"],
            "bandwidth_per_accel_tbs": memory["bandwidthPerAccel"],
            "bytes_per_kflop": memory["bytesPerKflop"],
            "memory_wall_threshold": memory["threshold"],
        }),
        "power": pd.DataFrame({
            "year": years,
            "required_gw": power["requiredGw"],
            "installed_gw": power["installedGw"],
            "deficit_gw": power["deficitGw"],
            "commitments_gw": power["commitmentsGw"],
            "capex_usd_bn": fleet["capexByYear"],
            "units_bought_h100e": fleet["unitsPerYear"],
            "cumulative_fleet_h100e": fleet["cumulativeFleet"],
        }),
        "capex_split": pd.DataFrame({
            "line_item": split["labels"],
            "share_of_capex": split["shares"],
            "usd_bn": split["values"],
        }),
        "economics": pd.DataFrame({
            "month": econ["months"],
            "neocloud_contract_usd": econ["neocloudContract"],
            "neocloud_surge_usd": econ["neocloudSurge"],
            "hyperscaler_blended_usd": econ["hyperscalerBlended"],
        }),
        "geopolitics": pd.DataFrame({
            "node": geo["nodes"],
            "us_throughput_index": geo["usIndex"],
            "china_throughput_index": geo["chinaIndex"],
            "duv_cost_multiplier": geo["costMultiplier"],
        }),
        "space": pd.DataFrame({
            "year": space["years"],
            "launch_cost_usd_per_kg": space["launchCost"],
            "orbital_usd_per_pflop_hour": space["spaceCost"],
            "terrestrial_usd_per_pflop_hour": space["terrestrialCost"],
        }),
    }


def frames_to_tidy(frames: Dict[str, "pd.DataFrame"]) -> "pd.DataFrame":
    """Melt the per-block frames into one long table: block, x, series, value."""
    parts = []
    for block, df in frames.items():
        index_col = df.columns[0]
        melted = df.melt(id_vars=[index_col], var_name="series", value_name="value")
        melted = melted.rename(columns={index_col: "x"})
        melted.insert(0, "block", block)
        melted.insert(2, "x_label", index_col)
        parts.append(melted)
    return pd.concat(parts, ignore_index=True)


# ==========================================================================
# 8. HTML / CSS
# ==========================================================================

CSS = """
*, *::before, *::after { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0;
  background: __PAGE__;
  color: __TEXT__;
  font-family: __FONT__;
  font-size: 14px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
a { color: __ACCENT_CYAN__; }

.app { display: flex; align-items: stretch; min-height: 100vh; }

/* ---------------- sidebar ---------------- */
/* The column stretches so its background runs the full page height; the panel
   inside it is what actually sticks. */
.sidebar-col {
  flex: 0 0 302px; width: 302px;
  background: __SURFACE2__;
  border-right: 1px solid __BORDER__;
}
.sidebar {
  position: sticky; top: 0;
  max-height: 100vh; overflow-y: auto;
  padding: 26px 22px 34px;
}
.sidebar h2 {
  margin: 0 0 4px; font-size: 11px; font-weight: 600;
  letter-spacing: .11em; text-transform: uppercase; color: __ACCENT_CYAN__;
}
.sidebar .hint { margin: 0 0 24px; font-size: 12px; color: __TEXTMUTED__; }

.control { margin-bottom: 22px; }
.control-head { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; }
.control-label { font-size: 12.5px; color: __TEXT2__; }
.control-value {
  font-size: 13px; font-weight: 600; color: __ACCENT_CYAN__;
  font-variant-numeric: tabular-nums;
}
.control-note { margin-top: 5px; font-size: 11px; color: __TEXTMUTED__; line-height: 1.45; }

input[type=range] {
  -webkit-appearance: none; appearance: none;
  width: 100%; height: 22px; margin: 7px 0 0; background: transparent; cursor: pointer;
}
input[type=range]::-webkit-slider-runnable-track {
  height: 4px; border-radius: 2px; background: __TRACK__;
}
input[type=range]::-moz-range-track {
  height: 4px; border-radius: 2px; background: __TRACK__;
}
input[type=range]::-webkit-slider-thumb {
  -webkit-appearance: none; appearance: none;
  width: 15px; height: 15px; margin-top: -5.5px; border-radius: 50%;
  background: __ACCENT_CYAN__; border: 2px solid __SURFACE2__;
  box-shadow: 0 0 0 1px __ACCENT_CYAN__;
}
input[type=range]::-moz-range-thumb {
  width: 15px; height: 15px; border-radius: 50%;
  background: __ACCENT_CYAN__; border: 2px solid __SURFACE2__;
  box-shadow: 0 0 0 1px __ACCENT_CYAN__;
}
input[type=range]:focus-visible { outline: none; }
input[type=range]:focus-visible::-webkit-slider-thumb { box-shadow: 0 0 0 3px rgba(56,189,248,.42); }
input[type=range]:focus-visible::-moz-range-thumb { box-shadow: 0 0 0 3px rgba(56,189,248,.42); }

.btn {
  width: 100%; margin-top: 6px; padding: 9px 12px;
  background: transparent; color: __TEXT2__;
  border: 1px solid __BORDERSOLID__; border-radius: 7px;
  font-family: inherit; font-size: 12.5px; cursor: pointer;
  transition: border-color .15s, color .15s;
}
.btn:hover { border-color: __ACCENT_CYAN__; color: __ACCENT_CYAN__; }
.btn:focus-visible { outline: 2px solid __ACCENT_CYAN__; outline-offset: 2px; }

.sidebar-foot {
  margin-top: 26px; padding-top: 18px; border-top: 1px solid __BORDER__;
  font-size: 11px; line-height: 1.6; color: __TEXTMUTED__;
}

/* ---------------- main ---------------- */
.main { flex: 1 1 auto; min-width: 0; padding: 26px 30px 56px; }
.page-head { margin-bottom: 22px; }
.page-head h1 { margin: 0 0 6px; font-size: 22px; font-weight: 600; letter-spacing: -.01em; }
.page-head p { margin: 0; font-size: 13px; color: __TEXT2__; max-width: 78ch; }
.page-head .src { margin-top: 7px; font-size: 12px; color: __TEXTMUTED__; }

/* ---------------- KPI cards ---------------- */
.kpis {
  display: grid; gap: 12px; margin-bottom: 22px;
  grid-template-columns: repeat(auto-fit, minmax(216px, 1fr));
}
.kpi {
  padding: 15px 16px 14px; background: __SURFACE__;
  border: 1px solid __BORDER__; border-radius: 10px;
}
.kpi-label {
  font-size: 10.5px; font-weight: 600; letter-spacing: .09em;
  text-transform: uppercase; color: __TEXTMUTED__;
}
.kpi-value { margin-top: 7px; font-size: 27px; font-weight: 600; letter-spacing: -.02em; line-height: 1.1; }
.kpi-value .unit { font-size: 15px; font-weight: 500; color: __TEXT2__; margin-left: 3px; }
.kpi-sub { margin-top: 6px; font-size: 11.5px; color: __TEXT2__; }
.kpi-flag { display: inline-flex; align-items: center; gap: 7px; }
.dot { width: 9px; height: 9px; border-radius: 50%; flex: 0 0 auto; }

/* ---------------- tabs ---------------- */
.tabs { display: flex; gap: 4px; border-bottom: 1px solid __BORDER__; margin-bottom: 20px; }
.tab {
  padding: 10px 15px; background: transparent; border: 0;
  border-bottom: 2px solid transparent; margin-bottom: -1px;
  color: __TEXTMUTED__; font-family: inherit; font-size: 13px; cursor: pointer;
  transition: color .15s, border-color .15s;
}
.tab:hover { color: __TEXT2__; }
.tab[aria-selected="true"] { color: __ACCENT_CYAN__; border-bottom-color: __ACCENT_CYAN__; }
.tab:focus-visible { outline: 2px solid __ACCENT_CYAN__; outline-offset: -2px; border-radius: 4px; }
.panel[hidden] { display: none; }

/* ---------------- chart cards ---------------- */
.grid { display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); }
.grid.single { grid-template-columns: 1fr; }
.card {
  background: __SURFACE__; border: 1px solid __BORDER__;
  border-radius: 10px; padding: 16px 16px 10px; min-width: 0;
}
.card-head { display: flex; align-items: flex-start; gap: 12px; margin-bottom: 4px; }
.card-head h3 { margin: 0; font-size: 14px; font-weight: 600; }
.card-head .grow { flex: 1 1 auto; min-width: 0; }
.card-sub { margin: 4px 0 0; font-size: 12px; color: __TEXT2__; line-height: 1.45; }
.toggle {
  flex: 0 0 auto; padding: 5px 10px; background: transparent;
  color: __TEXTMUTED__; border: 1px solid __BORDERSOLID__; border-radius: 6px;
  font-family: inherit; font-size: 11px; cursor: pointer;
}
.toggle:hover { color: __ACCENT_CYAN__; border-color: __ACCENT_CYAN__; }
.toggle[aria-pressed="true"] { color: __ACCENT_CYAN__; border-color: __ACCENT_CYAN__; }
.toggle:focus-visible { outline: 2px solid __ACCENT_CYAN__; outline-offset: 2px; }
.chart { width: 100%; }
.card-note {
  margin: 2px 0 8px; padding-top: 10px; border-top: 1px solid __BORDER__;
  font-size: 11.5px; color: __TEXTMUTED__; line-height: 1.5;
}

/* ---------------- table view ---------------- */
.tablewrap { overflow-x: auto; margin: 4px 0 10px; }
.tablewrap[hidden] { display: none; }
table { border-collapse: collapse; width: 100%; font-size: 12px; }
th, td {
  padding: 6px 11px; text-align: right; white-space: nowrap;
  border-bottom: 1px solid __BORDER__; font-variant-numeric: tabular-nums;
}
th:first-child, td:first-child { text-align: left; font-variant-numeric: normal; }
thead th { color: __TEXTMUTED__; font-weight: 600; border-bottom-color: __BORDERSOLID__; }
tbody td { color: __TEXT2__; }
tbody tr:last-child td { border-bottom: 0; }

/* ---------------- offline banner ---------------- */
.banner {
  margin-bottom: 18px; padding: 12px 15px;
  background: rgba(208,59,59,.10); border: 1px solid rgba(208,59,59,.42);
  border-radius: 9px; font-size: 12.5px; color: __TEXT__; line-height: 1.55;
}
.banner[hidden] { display: none; }
.banner strong { color: __CRITICAL__; }

/* ---------------- footer ---------------- */
.notes {
  margin-top: 26px; padding: 16px 18px; background: __SURFACE__;
  border: 1px solid __BORDER__; border-radius: 10px;
  font-size: 12px; color: __TEXT2__; line-height: 1.65;
}
.notes h4 { margin: 0 0 8px; font-size: 12px; color: __TEXT__; }
.notes ul { margin: 0; padding-left: 18px; }
.notes li { margin-bottom: 5px; }
.notes strong { color: __TEXT__; font-weight: 600; }

@media (max-width: 940px) {
  .app { flex-direction: column; }
  .sidebar-col {
    width: 100%; flex-basis: auto;
    border-right: 0; border-bottom: 1px solid __BORDER__;
  }
  .sidebar { position: static; max-height: none; }
  .main { padding: 20px 16px 40px; width: 100%; }
  .grid { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}
"""


def _css() -> str:
    return (CSS
            .replace("__PAGE__", THEME["page"])
            .replace("__SURFACE2__", THEME["surface_2"])
            .replace("__SURFACE__", THEME["surface"])
            .replace("__BORDERSOLID__", THEME["border_solid"])
            .replace("__BORDER__", THEME["border"])
            .replace("__TEXTMUTED__", THEME["text_muted"])
            .replace("__TEXT2__", THEME["text_2"])
            .replace("__TEXT__", THEME["text"])
            .replace("__ACCENT_CYAN__", THEME["accent_cyan"])
            .replace("__CRITICAL__", THEME["critical"])
            .replace("__TRACK__", THEME["axis"])
            .replace("__FONT__", FONT_STACK))


# ---- slider definitions --------------------------------------------------
# (id, label, min, max, step, default, unit-suffix, explanatory note)
SLIDERS = [
    ("capex", "Hyperscaler CapEx", 200, 1200, 25, C["defaults"]["capex"], "$%dB/yr",
     "Combined 2026 pipeline. Drives accelerator units, wafer demand and fleet power."),
    ("rate", "H100-equiv. rental rate", 1.00, 3.50, 0.05, C["defaults"]["rate"], "$%.2f/hr",
     "Blended realised rate. Sets the hyperscaler curve against the $1.40 and $2.40 anchors."),
    ("highNa", "ASML High-NA output", 0, 60, 1, C["defaults"]["highNaTools"], "%d tools/yr",
     "Units shipped annually from 2027. Single-exposure patterning at N2 and below."),
    ("leadTime", "Grid deployment lead time", 1.0, 7.0, 0.25, C["defaults"]["leadTime"], "%.2f yrs",
     "Interconnect queue to energised. The single biggest lever on the power deficit."),
    ("hbmScaling", "HBM bandwidth scaling", 5, 60, 1, C["defaults"]["hbmScaling"], "%d%% YoY",
     "Per-accelerator bandwidth growth against ~65%/yr FLOPs growth."),
]


# ==========================================================================
# 9. UI JAVASCRIPT
# ==========================================================================

UI_JS = r"""
// ---------------------------------------------------------------- helpers
const THEME = __THEME__;
const SLIDER_FORMATS = __SLIDER_FORMATS__;

function sprintfLite(pattern, value) {
  return pattern.replace(/%\.(\d)f/, (_m, d) => value.toFixed(Number(d)))
                .replace(/%d/, () => Math.round(value).toLocaleString('en-US'))
                .replace(/%%/, '%');
}

function fmtCompact(n) {
  const a = Math.abs(n);
  if (a >= 1e9) return (n / 1e9).toFixed(1) + 'B';
  if (a >= 1e6) return (n / 1e6).toFixed(1) + 'M';
  if (a >= 1e3) return (n / 1e3).toFixed(1) + 'k';
  return n.toFixed(a >= 10 ? 0 : 1);
}

function fmtCell(n) {
  if (typeof n !== 'number' || !isFinite(n)) return String(n ?? '');
  const a = Math.abs(n);
  if (a >= 1e6) return fmtCompact(n);
  if (a >= 100) return n.toFixed(0);
  if (a >= 1) return n.toFixed(2);
  return n.toFixed(3);
}

/** Fractional index where series `a` crosses below series `b`, else null. */
function crossingIndex(a, b) {
  for (let i = 1; i < a.length; i++) {
    const prev = a[i - 1] - b[i - 1];
    const cur = a[i] - b[i];
    if (prev >= 0 && cur < 0) {
      const span = prev - cur;
      return span === 0 ? i : (i - 1) + prev / span;
    }
  }
  return null;
}

/** Interpolate a series at a fractional index. */
function at(series, idx) {
  const lo = Math.floor(idx);
  const hi = Math.min(lo + 1, series.length - 1);
  return series[lo] + (series[hi] - series[lo]) * (idx - lo);
}

// ---------------------------------------------------------------- controls
const CONTROL_IDS = ['capex', 'rate', 'highNa', 'leadTime', 'hbmScaling'];

function readControls() {
  const v = {};
  for (const id of CONTROL_IDS) v[id] = parseFloat(document.getElementById('sl-' + id).value);
  return v;
}

function paintControlValues(v) {
  for (const id of CONTROL_IDS) {
    document.getElementById('val-' + id).textContent = sprintfLite(SLIDER_FORMATS[id], v[id]);
  }
}

// ---------------------------------------------------------------- KPI cards
const BOTTLENECK_COLOR = {
  Logic: THEME.series_1,
  Memory: THEME.series_2,
  Power: THEME.series_3,
};

function updateKpis(s) {
  const k = s.kpi;

  document.getElementById('kpi-bottleneck').textContent = k.bottleneck;
  document.getElementById('kpi-bottleneck-dot').style.background = BOTTLENECK_COLOR[k.bottleneck];
  document.getElementById('kpi-bottleneck-sub').textContent =
    `${k.bottleneckPressure.toFixed(2)}x demand vs deliverable supply · ` +
    `next: ${k.runnerUp} at ${k.runnerUpPressure.toFixed(2)}x`;

  document.getElementById('kpi-fleet').textContent = fmtCompact(k.fleetSize);
  document.getElementById('kpi-fleet-sub').textContent =
    `cumulative H100-equivalents bought through ${C.focusYear}`;

  document.getElementById('kpi-deficit').textContent = k.powerDeficit.toFixed(1);
  document.getElementById('kpi-deficit-sub').textContent =
    `${k.requiredGw.toFixed(1)} GW required vs ${k.installedGw.toFixed(1)} GW energised`;

  document.getElementById('kpi-cost').textContent = '$' + k.blendedCost.toFixed(3);
  document.getElementById('kpi-cost-sub').textContent =
    `terrestrial, incl. power at ${(C.powerPriceGrowth * s.powerPriceScale * 100).toFixed(1)}%/yr escalation`;
}

// ---------------------------------------------------------------- charts
// One spec per chart, and it is the only place a series is defined: the plot
// and its table twin both read from here, so they cannot drift apart, and the
// table keeps working even if Plotly never loads.
const CHART_SPECS = {
  'chart-logic': {
    axis: 'Year', step: 1,
    x: () => C.years,
    series: s => [
      { name: 'AI-allocated supply (kWPM)', y: s.logic.aiAllocatedKwpm },
      { name: 'GPU wafer demand (kWPM)', y: s.fleet.waferDemandKwpm },
    ],
    relayout: s => {
      const hna = readControls().highNa;
      return {
        'annotations[0].y': s.logic.aiAllocatedKwpm[C.years.indexOf(C.highNaFirstProductionYear)],
        'annotations[0].text': hna > 0
          ? `High-NA enters production (${Math.round(hna)}/yr)`
          : 'No High-NA capacity',
      };
    },
  },

  'chart-memory': {
    axis: 'Year', step: 1,
    x: () => C.years,
    series: s => [
      { name: 'HBM bytes per KFLOP', y: s.memory.bytesPerKflop },
      { name: 'Memory wall', y: s.memory.threshold },
    ],
    relayout: s => {
      const idx = crossingIndex(s.memory.bytesPerKflop, s.memory.threshold);
      if (idx === null) return { 'annotations[0].visible': false };
      return {
        'annotations[0].visible': true,
        'annotations[0].x': C.years[0] + idx,
        'annotations[0].y': C.memoryWallThreshold,
        'annotations[0].text': `wall crossed ${(C.years[0] + idx).toFixed(1)}`,
      };
    },
  },

  'chart-power': {
    axis: 'Year', step: 1,
    x: () => C.years,
    series: s => [
      { name: 'Required by fleet (GW)', y: s.power.requiredGw },
      { name: 'Installed & energised (GW)', y: s.power.installedGw },
    ],
    relayout: s => {
      const fi = C.years.indexOf(C.focusYear);
      return {
        'annotations[0].y': s.power.requiredGw[fi],
        'annotations[0].text': `${s.power.deficitGw[fi].toFixed(1)} GW short in ${C.focusYear}`,
      };
    },
  },

  'chart-capex': {
    axis: 'Line item', step: 1,
    // The waterfall's final bar is a computed total, so it is fed a 0 while the
    // table shows the sum it actually represents.
    x: s => s.capexSplit.labels.concat(['Total']),
    series: s => {
      const vals = s.capexSplit.values;
      const total = vals.reduce((a, b) => a + b, 0);
      return [{
        name: '$B / year',
        y: vals.concat([0]),
        text: vals.map(v => '$' + Math.round(v).toLocaleString('en-US') + 'B')
                  .concat(['$' + Math.round(total).toLocaleString('en-US') + 'B']),
        tableY: vals.concat([total]),
      }];
    },
  },

  'chart-econ': {
    axis: 'Month', step: 6,
    x: s => s.econ.months,
    series: s => {
      const toK = arr => arr.map(v => v / 1000);
      return [
        { name: `Neocloud @ $${C.neocloudSurgeRate.toFixed(2)}/hr surge ($k)`,
          y: toK(s.econ.neocloudSurge) },
        { name: 'Hyperscaler @ blended rate ($k)', y: toK(s.econ.hyperscalerBlended) },
        { name: `Neocloud @ $${C.neocloudContractRate.toFixed(2)}/hr contract ($k)`,
          y: toK(s.econ.neocloudContract) },
      ];
    },
    relayout: s => {
      const zeros = s.econ.hyperscalerBlended.map(() => 0);
      const idx = crossingIndex(zeros, s.econ.hyperscalerBlended);
      if (idx === null) return { 'annotations[0].visible': false };
      return {
        'annotations[0].visible': true,
        'annotations[0].x': idx,
        'annotations[0].y': 0,
        'annotations[0].text': `hyperscaler breakeven · month ${Math.round(idx)}`,
      };
    },
  },

  'chart-geo': {
    axis: 'Node', step: 1,
    x: s => s.geo.nodes,
    series: s => [
      { name: 'US / allied (EUV)', y: s.geo.usIndex,
        text: s.geo.usIndex.map(v => v.toFixed(0)) },
      { name: 'China (DUV multi-patterning)', y: s.geo.chinaIndex,
        text: s.geo.chinaIndex.map(v => v.toFixed(0)) },
    ],
  },

  'chart-space': {
    axis: 'Year', step: 1,
    x: s => s.space.years,
    series: s => [
      { name: 'Terrestrial ($/PFLOP-hr)', y: s.space.terrestrialCost },
      { name: 'Orbital ($/PFLOP-hr)', y: s.space.spaceCost },
    ],
    relayout: s => {
      const idx = crossingIndex(s.space.spaceCost, s.space.terrestrialCost);
      if (idx === null) return { 'annotations[0].visible': false };
      return {
        'annotations[0].visible': true,
        'annotations[0].x': s.space.years[0] + idx,
        // log axis: Plotly reads annotation y in log10 units
        'annotations[0].y': Math.log10(at(s.space.terrestrialCost, idx)),
        'annotations[0].text': `orbital undercuts Earth · ${(s.space.years[0] + idx).toFixed(1)}`,
      };
    },
  },
};

function updateCharts(s) {
  if (!window.Plotly) return;   // tables and metrics carry on without it
  for (const id of Object.keys(CHART_SPECS)) {
    const spec = CHART_SPECS[id];
    const series = spec.series(s);
    const update = { y: series.map(d => d.y) };
    if (series.some(d => d.text)) update.text = series.map(d => d.text || null);
    Plotly.restyle(id, update, series.map((_d, i) => i));
    if (spec.relayout) Plotly.relayout(id, spec.relayout(s));
  }
}

// ---------------------------------------------------------------- tables
function buildTable(chartId, s) {
  const wrap = document.getElementById('table-' + chartId.replace('chart-', ''));
  const spec = CHART_SPECS[chartId];
  if (!wrap || !spec) return;

  const xs = typeof spec.x === 'function' ? spec.x(s) : spec.x;
  const series = spec.series(s);
  const headers = [spec.axis].concat(series.map(d => d.name));

  const rowAt = i => [String(xs[i])].concat(
    series.map(d => fmtCell((d.tableY || d.y)[i])));

  const rows = [];
  for (let i = 0; i < xs.length; i += spec.step) rows.push(rowAt(i));
  // The final point matters most on a projection -- never let the step drop it.
  if ((xs.length - 1) % spec.step !== 0) rows.push(rowAt(xs.length - 1));

  wrap.innerHTML = '<table><thead><tr>' +
    headers.map(h => `<th scope="col">${h}</th>`).join('') +
    '</tr></thead><tbody>' +
    rows.map(r => '<tr>' + r.map((c, i) =>
      i === 0 ? `<th scope="row">${c}</th>` : `<td>${c}</td>`).join('') + '</tr>').join('') +
    '</tbody></table>';
}

function refreshVisibleTables(s) {
  document.querySelectorAll('.tablewrap:not([hidden])').forEach(w => {
    buildTable('chart-' + w.id.replace('table-', ''), s);
  });
}

/** If the Plotly CDN is unreachable, say so and fall back to the tables. */
function handleMissingPlotly() {
  if (window.Plotly) return;
  const banner = document.getElementById('plotly-warning');
  if (banner) banner.hidden = false;
  document.querySelectorAll('.chart').forEach(c => { c.hidden = true; });
  document.querySelectorAll('.toggle').forEach(btn => {
    const wrap = document.getElementById(btn.getAttribute('aria-controls'));
    wrap.hidden = false;
    btn.setAttribute('aria-pressed', 'true');
    btn.textContent = 'Hide table';
  });
}

// ---------------------------------------------------------------- wiring
let frame = null;

function render() {
  const v = readControls();
  paintControlValues(v);
  const s = computeState(v.capex, v.rate, v.highNa, v.leadTime, v.hbmScaling);
  updateKpis(s);
  updateCharts(s);
  refreshVisibleTables(s);
}

function scheduleRender() {
  if (frame !== null) cancelAnimationFrame(frame);
  frame = requestAnimationFrame(() => { frame = null; render(); });
}

function initControls() {
  for (const id of CONTROL_IDS) {
    document.getElementById('sl-' + id).addEventListener('input', scheduleRender);
  }
  document.getElementById('reset').addEventListener('click', () => {
    const d = C.defaults;
    const map = { capex: d.capex, rate: d.rate, highNa: d.highNaTools,
                  leadTime: d.leadTime, hbmScaling: d.hbmScaling };
    for (const id of CONTROL_IDS) document.getElementById('sl-' + id).value = map[id];
    render();
  });
}

function initTabs() {
  const tabs = Array.from(document.querySelectorAll('.tab'));
  tabs.forEach(tab => {
    tab.addEventListener('click', () => {
      tabs.forEach(t => {
        const on = t === tab;
        t.setAttribute('aria-selected', String(on));
        t.tabIndex = on ? 0 : -1;
        document.getElementById(t.getAttribute('aria-controls')).hidden = !on;
      });
      // Plotly cannot measure a hidden div, so size the revealed charts now.
      if (window.Plotly) {
        document.getElementById(tab.getAttribute('aria-controls'))
          .querySelectorAll('.chart').forEach(c => Plotly.Plots.resize(c));
      }
      render();
    });
    tab.addEventListener('keydown', ev => {
      const i = tabs.indexOf(tab);
      let next = null;
      if (ev.key === 'ArrowRight') next = tabs[(i + 1) % tabs.length];
      if (ev.key === 'ArrowLeft') next = tabs[(i - 1 + tabs.length) % tabs.length];
      if (next) { ev.preventDefault(); next.focus(); next.click(); }
    });
  });
}

function initToggles() {
  document.querySelectorAll('.toggle').forEach(btn => {
    btn.addEventListener('click', () => {
      const wrap = document.getElementById(btn.getAttribute('aria-controls'));
      const show = wrap.hidden;
      wrap.hidden = !show;
      btn.setAttribute('aria-pressed', String(show));
      btn.textContent = show ? 'Hide table' : 'Table';
      if (show) render();
    });
  });
}

window.addEventListener('resize', () => {
  if (!window.Plotly) return;
  document.querySelectorAll('.panel:not([hidden]) .chart')
    .forEach(c => Plotly.Plots.resize(c));
});

document.addEventListener('DOMContentLoaded', () => {
  // The initial plots are server-rendered by the block below this script;
  // wait for them so the first restyle cannot race a half-built figure.
  Promise.all(window.__PLOTS__ || []).then(() => {
    handleMissingPlotly();
    initControls();
    initTabs();
    initToggles();
    render();
  });
});
"""


# ==========================================================================
# 10. HTML ASSEMBLY
# ==========================================================================

def _slider_html() -> str:
    out = []
    for key, label, lo, hi, step, default, fmt, note in SLIDERS:
        shown = fmt % default
        out.append(f"""
      <div class="control">
        <div class="control-head">
          <label class="control-label" for="sl-{key}">{label}</label>
          <span class="control-value" id="val-{key}">{shown}</span>
        </div>
        <input type="range" id="sl-{key}" min="{lo}" max="{hi}" step="{step}"
               value="{default}" aria-describedby="note-{key}">
        <p class="control-note" id="note-{key}">{note}</p>
      </div>""")
    return "".join(out)


def _kpi_html(state: Dict[str, Any]) -> str:
    k = state["kpi"]
    colour = {"Logic": THEME["series_1"], "Memory": THEME["series_2"],
              "Power": THEME["series_3"]}[k["bottleneck"]]
    escalation = C["powerPriceGrowth"] * state["powerPriceScale"] * 100
    return f"""
      <div class="kpi">
        <div class="kpi-label">Primary bottleneck in {C['focusYear']}</div>
        <div class="kpi-value kpi-flag">
          <span class="dot" id="kpi-bottleneck-dot" style="background:{colour}"></span>
          <span id="kpi-bottleneck">{k['bottleneck']}</span>
        </div>
        <div class="kpi-sub" id="kpi-bottleneck-sub">
          {k['bottleneckPressure']:.2f}x demand vs deliverable supply ·
          next: {k['runnerUp']} at {k['runnerUpPressure']:.2f}x
        </div>
      </div>
      <div class="kpi">
        <div class="kpi-label">H100-equivalent fleet ({C['focusYear']})</div>
        <div class="kpi-value"><span id="kpi-fleet">{k['fleetSize'] / 1e6:.1f}M</span></div>
        <div class="kpi-sub" id="kpi-fleet-sub">
          cumulative H100-equivalents bought through {C['focusYear']}
        </div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Datacenter power deficit</div>
        <div class="kpi-value">
          <span id="kpi-deficit">{k['powerDeficit']:.1f}</span><span class="unit">GW</span>
        </div>
        <div class="kpi-sub" id="kpi-deficit-sub">
          {k['requiredGw']:.1f} GW required vs {k['installedGw']:.1f} GW energised
        </div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Blended compute cost</div>
        <div class="kpi-value">
          <span id="kpi-cost">${k['blendedCost']:.3f}</span><span class="unit">/ PFLOP-hr</span>
        </div>
        <div class="kpi-sub" id="kpi-cost-sub">
          terrestrial, incl. power at {escalation:.1f}%/yr escalation
        </div>
      </div>"""


def _card(chart_id: str, title: str, subtitle: str, note: str) -> str:
    key = chart_id.replace("chart-", "")
    return f"""
        <div class="card">
          <div class="card-head">
            <div class="grow">
              <h3>{title}</h3>
              <p class="card-sub">{subtitle}</p>
            </div>
            <button class="toggle" type="button" aria-pressed="false"
                    aria-controls="table-{key}">Table</button>
          </div>
          <div class="chart" id="{chart_id}"></div>
          <div class="tablewrap" id="table-{key}" hidden></div>
          <p class="card-note">{note}</p>
        </div>"""


TABS = [
    ("tab-bottlenecks", "The 3 Big Bottlenecks"),
    ("tab-economics", "Hyperscaler &amp; Lab Economics"),
    ("tab-geo", "Geopolitical &amp; Edge Scenarios"),
]


PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"


def _plotly_script(offline: bool) -> str:
    """A CDN script tag, or the whole library inlined for air-gapped use."""
    if not offline:
        return f'<script src="{PLOTLY_CDN}" charset="utf-8"></script>'

    import urllib.request
    print(f"Fetching {PLOTLY_CDN} for inlining ...")
    with urllib.request.urlopen(PLOTLY_CDN, timeout=120) as resp:
        source = resp.read().decode("utf-8")
    # A stray </script> inside the payload would close the tag early.
    source = source.replace("</script>", "<\\/script>")
    return "<script>" + source + "</script>"


def build_html(state: Dict[str, Any], offline: bool = False) -> str:
    """Assemble the whole self-contained page."""
    import plotly.utils

    figures = {
        "chart-logic": fig_logic(state),
        "chart-memory": fig_memory(state),
        "chart-power": fig_power(state),
        "chart-capex": fig_capex_waterfall(state),
        "chart-econ": fig_economics(state),
        "chart-geo": fig_geopolitics(state),
        "chart-space": fig_space(state),
    }

    config = {"displayModeBar": False, "responsive": True}
    # Each figure is serialised once into a local, then handed to newPlot as
    # f.data / f.layout -- inlining it twice would double the file size.
    plot_calls = []
    for div_id, fig in figures.items():
        payload = json.dumps(fig.to_plotly_json(), cls=plotly.utils.PlotlyJSONEncoder)
        plot_calls.append(
            f"  (function(){{ var f = {payload};\n"
            f"    window.__PLOTS__.push(Plotly.newPlot('{div_id}', f.data, f.layout, "
            f"{json.dumps(config)})); }})();"
        )

    slider_formats = {key: fmt for key, _l, _lo, _hi, _s, _d, fmt, _n in SLIDERS}
    model_and_ui = _model_js() + UI_JS.replace(
        "__THEME__", json.dumps(THEME)).replace(
        "__SLIDER_FORMATS__", json.dumps(slider_formats))

    tabs_html = "".join(
        f"""<button class="tab" role="tab" id="{tid}-btn" aria-controls="{tid}"
                aria-selected="{'true' if i == 0 else 'false'}"
                tabindex="{'0' if i == 0 else '-1'}">{label}</button>"""
        for i, (tid, label) in enumerate(TABS)
    )

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Compute Bottlenecks</title>
<meta name="description" content="Interactive model of the logic, memory and power
 constraints on AI compute scaling, after the Dwarkesh Patel / Dylan Patel podcast.">
{_plotly_script(offline)}
<style>{_css()}</style>
</head>
<body>
<div class="app">

  <div class="sidebar-col"><aside class="sidebar">
    <h2>Simulation controls</h2>
    <p class="hint">Every chart and metric on this page recomputes live from these five inputs.</p>
    {_slider_html()}
    <button class="btn" type="button" id="reset">Reset to defaults</button>
    <div class="sidebar-foot">
      <strong>How to read it.</strong> Each bottleneck is scored as demand over
      deliverable supply at {C['focusYear']}. Above 1.0x that resource is actively
      binding; the largest of the three takes the headline card.
    </div>
  </aside></div>

  <main class="main">
    <div class="page-head">
      <h1>The 3 Bottlenecks to Scaling AI Compute</h1>
      <p>A working model of the logic, memory and power constraints on AI compute
         buildout through 2030 &mdash; plus the hyperscaler/neocloud economics and the
         geopolitical and orbital edge cases that fall out of them.</p>
      <p class="src">After the Dwarkesh Patel podcast with Dylan Patel (SemiAnalysis).
         Figures are a transparent model built on public industry estimates, not
         reported numbers &mdash; see the assumptions under each chart.</p>
    </div>

    <div class="banner" id="plotly-warning" role="status" hidden>
      <strong>Charts unavailable.</strong> Plotly could not be loaded from the CDN, so
      this page has fallen back to its data tables &mdash; every number the charts would
      have drawn is still here, and the sliders still recompute it. To get the charts
      back, reconnect to the network, or regenerate with
      <code>python generate_dashboard.py --offline</code> to inline the library.
    </div>

    <section class="kpis" aria-label="Headline metrics">{_kpi_html(state)}</section>

    <div class="tabs" role="tablist" aria-label="Dashboard sections">{tabs_html}</div>

    <section class="panel" id="tab-bottlenecks" role="tabpanel" aria-labelledby="tab-bottlenecks-btn">
      <div class="grid">
        {_card("chart-logic", "Logic &mdash; EUV tool output vs wafer demand",
               "AI-allocated leading-edge wafer supply against the wafer demand implied by the capex pipeline.",
               "Supply = installed Low-NA EUV scanners (~1.55 kWPM each) plus High-NA from 2027 "
               "(~2.6 kWPM each), times the share of leading-edge capacity foundries allocate to AI "
               "(10% in 2024 rising to 15% by 2030). Demand converts capex into accelerator units, "
               "then into wafers at ~30 H100-equivalents per wafer in 2024, improving 12%/yr.")}
        {_card("chart-memory", "Memory &mdash; the bandwidth wall",
               "HBM bytes delivered per KFLOP of compute, as FLOPs outrun bandwidth.",
               "An H100 starts at 3.35 TB/s against ~1 PFLOP/s dense FP16, so 3.35 B/KFLOP. Compute "
               "per accelerator compounds at 65%/yr; bandwidth compounds at whatever the HBM slider "
               "says. Below ~1.5 B/KFLOP long-context attention inference is bandwidth-starved rather "
               "than compute-starved &mdash; that line is the wall.")}
      </div>
      <div class="grid single" style="margin-top:14px">
        {_card("chart-power", "Power &mdash; installed vs required gigawatts",
               "What the fleet draws against what the grid has actually energised.",
               "Fleet power is summed per vintage: a 2030 accelerator worth 20 H100e does not draw 20x "
               "an H100, so watts-per-H100e falls 22%/yr. Installed capacity runs a commitment pipeline "
               "&mdash; the industry commits to close the gap it can see, capped by turbine, transformer "
               "and interconnect throughput, and that commitment energises one lead time later. The flat "
               "early years are real: capacity landing in 2025 was committed before anyone was planning "
               "for this.")}
      </div>
    </section>

    <section class="panel" id="tab-economics" role="tabpanel" aria-labelledby="tab-economics-btn" hidden>
      <div class="grid single">
        {_card("chart-capex", "Where a year of hyperscaler capex goes",
               "The headline number broken into what it physically buys.",
               "Long-lead items (shells, turbine deposits, PPAs, grid interconnect) are roughly 30% of "
               "spend and are committed years before the silicon they will eventually host &mdash; which is "
               "why a capex number and a compute number are not the same thing on the same date.")}
      </div>
      <div class="grid single" style="margin-top:14px">
        {_card("chart-econ", "Neocloud vs hyperscaler unit economics",
               "Cumulative cash per GPU across a 60-month service life.",
               "Capital is charged up front and financing accrues monthly on the un-recovered balance, "
               "which is where a neocloud at 13.5% cost of capital separates from a hyperscaler at 5%. "
               "The $1.40/hr contract and $2.40/hr surge curves are fixed anchors; the hyperscaler curve "
               "follows the rental-rate slider, on a lower capital base and 85% utilisation.")}
      </div>
    </section>

    <section class="panel" id="tab-geo" role="tabpanel" aria-labelledby="tab-geo-btn" hidden>
      <div class="grid">
        {_card("chart-geo", "US EUV vs China DUV multi-patterning",
               "Good die per tool-year, indexed to the US at each node.",
               "Every critical layer China patterns with DUV needs three or four litho-etch cycles "
               "instead of one EUV exposure. That burns tool-hours and multiplies defect opportunities, "
               "so good die per tool-year falls roughly as the inverse of the cost penalty &mdash; 1.4x at "
               "N7 widening to 5.8x at N2. The US bars lift at N3/N2 with High-NA, which is precisely "
               "the divergence export controls are designed to produce.")}
        {_card("chart-space", "Orbital vs terrestrial compute cost",
               "Dollars per PFLOP-hour delivered, log scale.",
               "Orbit trades a brutal up-front mass cost &mdash; launch, panels, and especially radiators at "
               "~16 kg/kW &mdash; for free power and no cooling plant. Earth trades cheap hardware for an "
               "electricity bill that escalates as the grid tightens, so the terrestrial curve responds "
               "to the capex and lead-time sliders. Orbital only pencils if launch reaches the "
               "$180/kg floor; slow that decay and the crossover never arrives.")}
      </div>
    </section>

    <div class="notes">
      <h4>Assumptions and limits</h4>
      <ul>
        <li>This is a <strong>model, not a forecast</strong>. It is built from public
            industry estimates and the arguments made on the podcast, calibrated so the
            2024 starting values match observable reality (~5 GW of AI datacenter load,
            ~4M H100-class accelerators shipped, ~180 kWPM of leading-edge capacity).</li>
        <li>The three bottleneck pressures are deliberately expressed on one comparable
            scale &mdash; demand over deliverable supply &mdash; so the headline card can rank them.
            All three are reachable as the primary constraint: starve High-NA and raise
            capex for <strong>Logic</strong>, hold HBM scaling low for <strong>Memory</strong>,
            stretch the lead time for <strong>Power</strong>.</li>
        <li>Compute cost is quoted per <strong>PFLOP-hour</strong> rather than per FLOP:
            the same quantity, at a magnitude you can read without counting zeros.
            Divide by 3.6&times;10<sup>18</sup> for dollars per FLOP.</li>
        <li>Every chart has a <strong>table view</strong> behind the "Table" button, reading
            the same numbers the plot is drawing.</li>
      </ul>
    </div>
  </main>
</div>

<script>
{model_and_ui}
</script>

<script>
window.__PLOTS__ = [];
{chr(10).join(plot_calls)}
</script>

</body>
</html>
"""


# ==========================================================================
# 11. ENTRY POINT
# ==========================================================================

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the AI compute bottlenecks dashboard.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-o", "--output", default="ai_compute_bottlenecks.html",
                        help="output HTML path (default: ai_compute_bottlenecks.html)")
    parser.add_argument("--self-test", action="store_true",
                        help="verify the Python and JavaScript models agree, then exit")
    parser.add_argument("--csv", metavar="PATH", default=None,
                        help="also write every modelled series to a tidy CSV")
    parser.add_argument("--offline", action="store_true",
                        help="inline plotly.js instead of loading it from the CDN "
                             "(much larger file, but works with no network at all)")
    args = parser.parse_args(argv)

    if args.self_test:
        return 0 if run_self_test() else 1

    d = C["defaults"]
    state = compute_state(d["capex"], d["rate"], d["highNaTools"],
                          d["leadTime"], d["hbmScaling"])
    html = build_html(state, offline=args.offline)

    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write(html)

    if args.csv:
        tidy = frames_to_tidy(model_frames(state))
        tidy.to_csv(args.csv, index=False)
        print(f"Wrote {args.csv}  ({len(tidy):,} rows across "
              f"{tidy['block'].nunique()} model blocks)")

    size_kb = os.path.getsize(args.output) / 1024
    k = state["kpi"]
    print(f"Wrote {args.output}  ({size_kb:,.0f} KB)")
    print(f"  Default scenario: ${d['capex']:.0f}B capex · {d['highNaTools']:.0f} High-NA tools/yr "
          f"· {d['leadTime']} yr lead time · {d['hbmScaling']:.0f}% HBM scaling")
    print(f"  {C['focusYear']} primary bottleneck: {k['bottleneck']} "
          f"({k['bottleneckPressure']:.2f}x) · power deficit {k['powerDeficit']:.1f} GW "
          f"· fleet {k['fleetSize'] / 1e6:.1f}M H100e")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
