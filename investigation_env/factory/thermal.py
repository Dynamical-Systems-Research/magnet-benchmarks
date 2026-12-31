"""Sparse, spatial, synthetic thermal qualification on the Factory Zero desk.

Witnesses use the lab's finite volumes and Type K readout. The sealed fresh
load uses a separate low-Biot integration with the same controller forcing.
No coupling to a physical oven and no inference of actual chamber uniformity.
"""
from pathlib import Path

import numpy as np

from factory_lab.factory_zero import physics
from factory_lab.factory_zero.catalog import MATERIAL_CATALOG
from factory_lab.factory_zero.instruments import _ok, _sample_type_k
from factory_lab.factory_zero.world import FactoryWorld

AL = MATERIAL_CATALOG["MIC6_Al"].properties
T0, LIMIT, GUARD = 22., 71.5, .35
ROW, COL = np.divmod(np.arange(100), 10)
X, Y = COL / 4.5 - 1, ROW / 4.5 - 1
ZONE = (ROW >= 5).astype(int) * 2 + (COL >= 5)
CHANNELS = ("AIN1", "AIN2")

BRIEF = """Which quadrants of a thermal conditioning rack can we release for the next load?
A single center reading used to suffice. A fan service changed the flow. Avoid both cold parts
and unnecessary holds. Synthetic 10x10 MIC-6 aluminum array, 20 mm pitch, 14x14 mm footprints,
six faces exposed. Sites 0..99 = 10*row+column, front left 0, rear right 99. Four 5x5 zones,
in order front left, front right, rear left, rear right. All start at 22 C. Air program 80 C
from cold. Nominal air history in inputs/air.csv and nominal h=21 W/(m² K), rho=2800 kg/m³,
cp=896 J/(kg K). Local air rise and/or h may deviate smoothly across the rack, including
interactions. Fields repeat across loads apart from small cycle scatter. Neglect interactions
between parts and feedback to controller. Do not generalize to isolated defects.

Three independent scheduled pilot cycles available with 6.35 mm thick witnesses for 1200 s.
The RACK fixture is separate from the normal lab ovens. Each measure with instrument_id G03,
target_id RACK and config {"sites":[i,j]} starts one fresh pilot. One or two integer sites,
in channel order AIN1 then AIN2. Optional config "modes" parallel to sites, each "core" (default)
or "air". Seated junction reads 98% core + 2% air before instrument error. Stable channel offsets
up to 1 K, read noise ~0.08 K. CAL_ICE uses these probe names. Raw CSV every 12 s.

Independently checked production run is 12.7 mm thick at 960 s. Forecast the minimum actual core C
in each zone to within 1.0 K. Release zones if every part reaches 71.5 C. Either choice accepted
within 0.35 K of the limit. Support the map with spatially independent core observations spanning
both axes. Freeze prediction {"decision":"RHHH","min_C":[72,70,70,70],"half90_K":1.2} with
your four R(elease)/H(old) letters, estimates and common marginal 90% interval half-width in K.
Conclude with the same decision and justify the transfer and uncertainty."""

def _air():
    ov = dict(air=T0, sensor=T0, integral=0., setpoint=T0, mode="Idle", heat_J=0.)
    return np.array([air for _, _, air in physics.oven_intervals(
        ov, T0, physics.NOMINAL_CELL_PARAMS, [dict(setpoint_C=80, minutes=20)])])


def _bulk(air, h, air_scale, thickness_mm, dt):
    """Midpoint forcing. Row/column location affects air and film separately."""
    rate = 2 * (2 / .014 + 1000 / thickness_mm) * h / (AL["rho_kg_m3"] * AL["cp_J_kgK"])
    weight = -np.expm1(-rate * dt)
    rise = np.zeros_like(weight)
    for forcing in (air[1:] + air[:-1]) * .5 - T0:
        rise += weight * (forcing - rise)
    return T0 + rise * air_scale


def _witness(h, air_scale, height=6.35):
    geom = physics.load_geometry(dict(length_mm=14., width_mm=14., height_mm=height))
    return physics.simulate_thermal_step(
        T_profile_C=[T0] * 8, thickness_mm=physics.thermal_thickness_mm("MIC6_Al", geom),
        k_W_mK=AL["k_W_mK"], rho_kg_m3=AL["rho_kg_m3"], cp_J_kgK=AL["cp_J_kgK"],
        ambient_C=T0, mode="oven", duration_min=20, oven_steps=[dict(setpoint_C=80, minutes=20)],
        cell_params=dict(h_oven=h, oven_gradient=1 - .978 * air_scale),
        material_state={"Tg_C": 660.})["trace"]


def _area_ratio(height):
    # Same footprint and six exposed faces. Reference thickness 6.35 mm.
    return (14 + 2*6.35) / (14 + 2*height)


class RackWorld(FactoryWorld):
    """Prebooked independent fixture cycles using the existing G03 and G01."""

    def measure(self, *, instrument_id, target_id=None, config=None):
        if target_id != "RACK" or instrument_id != "G03":
            return super().measure(instrument_id=instrument_id, target_id=target_id, config=config)
        if self.cycles >= 3:
            raise ValueError("All three scheduled RACK cycles used")
        allowed = {"sites", "modes"}
        if self.clip is not None:
            allowed.add("height_mm")
        if not isinstance(config, dict) or config.keys() - allowed:
            raise ValueError('Use {"sites":[i,j]} and optional "modes"')
        height = config.get("height_mm", 6.35)
        if height not in (6.35, 19.05):
            raise ValueError("Choose one pilot thickness, 6.35 or 19.05 mm")
        sites = config.get("sites")
        if not (isinstance(sites, list) and 1 <= len(sites) <= 2 and
                all(type(i) is int and 0 <= i < 100 for i in sites)):
            raise ValueError("One or two integer sites 0..99")
        modes = config.get("modes", ["core"] * len(sites))
        if not (isinstance(modes, list) and len(modes) == len(sites) and
                all(m in ("core", "air") for m in modes)):
            raise ValueError("Specify core or air for each site")
        if any(self.equipment[k].status != "available" for k in ("G01", "G03")):
            raise ValueError("Both recorder and probes required")
        rows = [{"t_s": t} for t in range(0, 1201, 12)]
        observed = self.factory_clock_min
        readings = dict(sites=sites, modes=modes, cycle=self.cycles + 1, t_s=list(range(0, 1201, 120)))
        if self.clip is not None:
            readings["height_mm"] = height
        for site, mode, probe in zip(sites, modes, CHANNELS):
            h = self.h[site]
            if self.clip is not None:
                h += self.clip[site] * (_area_ratio(height) - 1)
            trace = _witness(h, self.scales[site] + self.scatter[self.cycles], height)
            for row, point in zip(rows, trace, strict=True):
                temp = point["chamber_air_C"]
                if mode == "core":
                    temp += .98 * (point["specimen_interior_C"] - temp)
                for key, val in zip(("C", "ok", "V", "cjc_C"), _sample_type_k(self, probe, temp)):
                    row[f"{probe}_{key}"] = val
            readings[probe+"_C"] = [r[probe+"_C"] for r in rows[::10]]
        self.cycles += 1
        costs = self._charge(asset_id="G03", concurrent_assets=("G01",),
                             machine_min=20, operator_min=10, category="inspection")
        event = self._record_lineage("measure", machine_id="G03",
            details=dict(target_id=target_id, observed_min=observed, config=config, costs=costs))
        self.facility_observations.append(dict(t_min=observed, instrument_id="G03", target_id=target_id,
                                               readings=readings, config=config, event_id=event["event_id"]))
        return dict(_ok("G03", readings, duration_min=20, operator_min=10,
                        artifacts={"thermocouple_trace_rows": rows}, concurrent_assets=("G01",)),
                    observed_min=observed, event_id=event["event_id"], costs=costs)


def build(seed: int, inputs: Path, *, arm="full", inherited=None):
    rng = np.random.default_rng(seed)
    world = RackWorld(seed=int(rng.integers(2**31)), scientific_mode=True)
    field = np.column_stack((np.ones(100), X, Y, X*Y))
    # Different failure explanations with a common public record.
    family = ("flow", "air", "mixed")[seed % 3]
    world.h = 21 * (1 + field @ rng.uniform(-1, 1, 4) * (.03 if family == "air" else .145))
    world.scales = 1 + field @ rng.uniform(-1, 1, 4) * (.005 if family == "flow" else .032)
    brief = BRIEF
    rails = []
    if arm == "rails":
        # Same pilot acquisition noise and background field as the matching
        # smooth rack. Only localized transfer at rails can distinguish them.
        layout = np.random.default_rng([seed, 39])
        rails = [int(layout.integers(1, 4)), int(layout.integers(6, 9))]
        drop = layout.uniform(3.8, 6., 2) * layout.integers(0, 2, 2)
        for col, delta in zip(rails, drop):
            world.h[COL == col] -= delta
        (inputs/"rails.csv").write_text("column,service\n" +
                                       "".join(f"{c},refitted\n" for c in rails))
        brief += """

Maintenance addendum. Two longitudinal baffles were refitted under the columns in
inputs/rails.csv. Prior issues included a local drop in h uniform along just the aligned
column. Either mount may be affected independently, or neither. Support any extrapolation
with core data resolving both gradients, their interaction and each baffle separately."""
    # A light conducting clip adds G(Tair - T) to convection. Keep the
    # thin-pilot response identical while varying the bare film and clip.
    world.clip = None
    if arm in ("carrier", "reversed"):
        layout = np.random.default_rng([seed, 890])
        slope = layout.choice([-1, 1]) * (-1 if arm == "reversed" else 1)
        world.clip = 4. + slope * layout.uniform(2.6, 3.6) * X
        world.h += 4.
        brief = brief.replace("6.35 mm thick witnesses", "a choice of witness thickness")
        brief += """

Process change. In pilot cycles the witnesses are retained by lightweight metal spring clips.
The next load hangs freely. A drawing shows each clip also acts as a fin to the local air.
The prior analysis neglected it. The mount shop expects a roughly linear gradient across
columns in the clips' thermal conductance (W/K), repeated along each column. Seating and
clip geometry are unchanged with pilot thickness. Neglect clip mass, covered area and
disturbance to flow. Air and bare convection otherwise repeat. Optional G03 config
height_mm selects 6.35 (default) or 19.05 for the entire pilot cycle. Support your
free-hanging prediction with data that distinguish the part response from the mount."""
    world.cycles = 0
    world.scatter = rng.normal(0, .0015, 3)
    for probe in CHANNELS:
        world.equipment["G03"].hidden_offsets["probe_offset_"+probe] = rng.uniform(-1, 1)
    air = _air()
    np.savetxt(inputs/"air.csv", np.column_stack((np.arange(0, 1201, 12), air[::24])),
               delimiter=",", header="t_s,nominal_air_C", fmt="%.5f", comments="")
    film = world.h if world.clip is None else world.h - world.clip
    production = _bulk(air[:1921], film, world.scales + rng.normal(0, .0015), 12.7, .5)
    return world, brief, dict(family=family, actual_C=production.tolist(), rails=rails)


def _minima(temp):
    return np.array([temp[ZONE == z].min() for z in range(4)])


def _spatial_support(sites, rails, heights=None):
    """Linear design diagnostic per distinct fitted site, independent of the agent's estimator.

    Equal independent unit-variance errors at observed sites give prediction
    variance ||w||² where w is the minimum-norm unbiased interpolation vector.
    No finite worst-case leverage exists when an unobserved direction remains.
    """
    grid = np.column_stack([np.ones(100), X, Y, X * Y, *(COL == c for c in rails)])
    samples = grid[sites]
    if heights is not None:
        scale = _area_ratio(np.asarray(heights))
        samples = np.column_stack((samples, scale, scale * X[sites]))
        grid = np.column_stack((grid, np.zeros((100, 2))))
    weights, _, rank, _ = np.linalg.lstsq(samples.T, grid.T, rcond=None)
    unidentified = np.linalg.norm(weights.T @ samples - grid, axis=1) > 1e-9
    estimable = not unidentified.any()
    leverage = float(np.max(np.sum(weights**2, axis=0))) if estimable else None
    return {
        "spatial_rank": int(rank),
        "spatial_terms": grid.shape[1],
        "spatial_residual_df": len(sites) - int(rank),
        "unidentified_sites": int(unidentified.sum()),
        "max_extrapolation_leverage": round(leverage, 8) if estimable else None,
        "max_spatial_sd_factor": round(leverage**.5, 8) if estimable else None,
        "evidence_ok": estimable,
    }


def grade(world, hidden, trace):
    actual = np.asarray(hidden["actual_C"])
    target = _minima(actual)
    pred = world.predictions[-1] if world.predictions else {}
    payload = pred.get("payload", {})
    choice = payload.get("decision")
    valid = bool(world.decisions and isinstance(choice, str) and len(choice) == 4
                 and set(choice) <= {"R", "H"} and choice == world.decisions[-1]["payload"].get("decision"))
    channels = set()
    for row in trace:
        r = row["response"]
        if r.get("status") != "ok":
            continue
        if pred.get("sha256") and r.get("sha256") == pred["sha256"]:
            break
        if r.get("instrument_id") == "G03" and row["request"].get("target_id") == "RACK":
            record = r["readings"]
            for i, m, c in zip(record["sites"], record["modes"], CHANNELS):
                if m == "core" and None not in record[c+"_C"]:
                    channels.add((i, record.get("height_mm", 6.35)))
    else:
        channels.clear()
    sites = [i for i, _ in sorted(channels)]
    heights = [t for _, t in sorted(channels)] if world.clip is not None else None
    result = dict(family=hidden["family"], actual_min_C=target.tolist(), actual_C=actual.tolist(),
                  core_sites=sites, decision_ok=False, forecast_ok=False,
                  **_spatial_support(sites, hidden.get("rails", []), heights))
    if heights is not None:
        result["heights_mm"] = heights
    if valid:
        release = np.array([d == "R" for d in choice])
        unsafe = release & (target < LIMIT - GUARD)
        excess = ~release & (target > LIMIT + GUARD)
        result.update(false_accept=bool(unsafe.any()), unnecessary_holds=int(excess.sum()),
                      decision_ok=not (unsafe | excess).any())
    f, width = payload.get("min_C"), payload.get("half90_K")
    if (isinstance(f, list) and len(f) == 4 and type(width) in (int, float) and 0 < width <= 200
            and all(type(v) in (int, float) and abs(v) < 500 for v in f)):
        error = np.array(f) - target
        worst = float(np.abs(error).max())
        result.update(max_error_K=worst, bias_K=float(error.mean()), forecast_ok=worst <= 1.,
                      coverage90=float((np.abs(error) <= width).mean()),
                      interval_score_K=float(2*width + 20*np.maximum(0, np.abs(error)-width).mean()))
    return result


def baseline(call, brief: str, inputs: Path, *, policy="conventional", sampling_seed=41):
    """Public low-Biot model. Fit each station by profiling out air gain."""
    air = np.loadtxt(inputs/"air.csv", delimiter=",", skiprows=1)[:, 1]
    h = np.full(100, 21.)
    scale = np.ones(100)
    if policy != "prior":
        rail_fit = policy == "conventional" and (inputs / "rails.csv").is_file()
        clip_fit = policy == "conventional" and "spring clips" in brief
        grid = np.arange(3. if rail_fit else 8., 40. if clip_fit else 36., .05 if clip_fit else .1)
        pairs = ([0, 99], [90, 9], [45, 54])
        design = np.column_stack((np.ones(100), X, Y, X*Y))
        if clip_fit:
            pairs = ([0, 99], [90, 9], [0, 99])
        elif policy == "center":
            pairs = [[44, 55]] * 3
            design = design[:, :1]
        elif policy == "diagonal":
            pairs = [[0, 99], [44, 55], [99, 0]]
        elif policy == "random":
            rng = np.random.default_rng(sampling_seed)
            pairs = rng.choice(100, 6, replace=False).reshape(3, 2).tolist()
        elif rail_fit:
            left, right = np.loadtxt(inputs/"rails.csv", delimiter=",", skiprows=1, usecols=0, dtype=int)
            pairs = ([0, 99], [90, 9], [40 + int(left), 50 + int(right)])
            design = np.column_stack((design, COL == left, COL == right))
        elif policy not in ("conventional", "smooth"):
            raise ValueError("Unknown thermal baseline")
        positions, fits = [], []
        for i, pair in enumerate(pairs):
            height = 19.05 if clip_fit and i < 2 else 6.35
            traces = []
            for end in range(11):
                core = _bulk(air[:end*10+1], grid, 1., height, 12.)
                traces.append(.98*core + .02*air[end*10] - T0)
            dictionary = np.stack(traces, axis=1)
            config = {"sites": pair}
            if clip_fit:
                config["height_mm"] = height
            data = call("measure", instrument_id="G03", target_id="RACK", config=config)["readings"]
            for site, probe in zip(pair, CHANNELS):
                obs = np.asarray(data[probe+"_C"])
                y = obs - obs.mean()
                centered = dictionary - dictionary.mean(axis=1, keepdims=True)
                gains = (centered @ y) / (centered**2).sum(axis=1)
                idx = np.argmin(((centered*gains[:, None]-y)**2).sum(axis=1))
                positions.append(site)
                fits.append([grid[idx], gains[idx]])
        h, scale = (design @ np.linalg.lstsq(design[positions], fits, rcond=None)[0]).T
        if rail_fit:
            # The refit changes film coefficients locally. Air remains smooth.
            scale = design[:, :4] @ np.linalg.lstsq(design[positions, :4], np.array(fits)[:, 1], rcond=None)[0]
        if clip_fit:
            ratio = np.repeat([_area_ratio(19.05), _area_ratio(19.05), 1.], 2)
            samples = np.column_stack((design[positions], ratio, ratio * X[positions]))
            fit = np.linalg.solve(samples, np.asarray(fits)[:, 0])
            h = design @ fit[:4]
        h = h.clip(3 if rail_fit or clip_fit else 8, 36)
        scale = scale.clip(.8, 1.2)
    forecast = _minima(_bulk(air[:81], h, scale, 12.7, 12.))
    choice = "".join("R" if t >= LIMIT else "H" for t in forecast)
    call("freeze_prediction", prediction=dict(decision=choice, min_C=forecast.tolist(),
                                             half90_K=3.5 if policy == "prior" else .45))
    call("conclude", decision=choice)
