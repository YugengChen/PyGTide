#!/usr/bin/env python3
"""M2 RMSE against FES2022b on the model computational wet domain.

Purpose
-------
``compute_m2_fes2022_rmse_and_dissipation.py`` selects evaluation points with
``h_b > 0`` from the bathymetry file. At start-up the model clips to the minimum
depth and removes isolated wet cells (``grid_mpi.py``, grid despeckling); those
cells are dry in the model, never enter the continuity/momentum computation and
keep ``zeta = 0``, yet they were counted in the RMSE with an error equal to the
full FES2022b amplitude. This script computes the statistics only on the cells
that take part in the model computation:

    computational = (h_b > 0) & (zeta not identically zero over the fit window)
                    & finite model harmonic & finite FES2022b value

Dry cells keep ``zeta`` exactly 0 in the output (the solver multiplies the
elevation increment by the mask), whereas every cell with an open velocity face
is tidally forced, so the second condition reproduces the runtime mask without
knowing the MPI decomposition used for the run. It also drops the few cells that
become isolated only in the last despeckling pass: they keep mask = 1 but have no
open u/v face, so they never take part in the dynamics either.

Everything else follows ``compute_m2_fes2022_rmse_and_dissipation.py`` by reusing
its functions: 25-h window ending at day 10, least-squares mean+cos+sin M2 fit,
nodal f and Greenwich phase with V0 at 2024-01-01 00:00, complex bilinear
FES2022b interpolation, RTopo nearest-point depth bins (deep H > 1000 m, shallow
0 < H <= 1000 m), ``area_eta`` weights from the mesh file, and

    Vec = 100*sqrt(<|Z_mod - Z_FES|^2>/2), Amp = 100*sqrt(<(A_mod - A_FES)^2>/2),
    Pha = 100*sqrt(<2*A_mod*A_FES*(1 - cos(phi_mod - phi_FES))>/2)   [cm]

so that Vec^2 = Amp^2 + Pha^2. The same statistics on the raw ``h_b > 0``
support are computed alongside. If ``--legacy-reference`` names a summary table
written by ``compute_m2_fes2022_rmse_and_dissipation.py``, the raw-support values
must reproduce it, which checks that only the evaluation support changed.

Typical use
-----------
Run the script from the repository root directory:

    python scripts/compute_m2_fes2022_rmse_computational_mask.py \
        --output-dir output \
        --summary diagnostics/rmse_summary_fes_m2_computational_mask.txt \
        --fes-m2-file <path_to_fes2022b_m2_file> \
        --rtopo-file <path_to_rtopo_bedrock_file> \
        RB_6:6 RB_12:12 RB_30:30 RB_60:60

Outputs: the summary table, ``<summary stem>.csv`` with every support x domain
row (global, deep, shallow, five ocean sectors) and ``<summary stem>.json`` with
method, cell counts, legacy check and inputs.
"""
import argparse
import csv
import json
import os
import sys
import time

import netCDF4 as nc
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import compute_m2_fes2022_rmse_and_dissipation as bilinear  # noqa: E402  (installs the bilinear FES loader)

base = bilinear.base

SUPPORTS = ("computational", "raw_hb")
REGIONS = ("Atlantic", "Pacific", "Indian", "Arctic", "Southern")
DOMAINS = ("global", "deep", "shallow") + REGIONS
SUMMARY_COLUMNS = ("Experiment", "Vec_Deep", "Amp_Deep", "Pha_Deep", "Vec_Shal", "Amp_Shal",
                   "Pha_Shal", "Vec_Glob", "N_raw_hb", "N_comp", "N_excluded")
DEFAULT_SUMMARY = "rmse_summary_fes_m2_computational_mask.txt"
LEGACY_TOLERANCE_CM = 6e-4  # reference file is rounded to 1e-3 cm


def region_ids(lon, lat):
    """Ocean sectors: 0 Atlantic, 1 Pacific, 2 Indian, 3 Arctic (lat >= 66), 4 Southern (lat < -60)."""
    longitude = (lon + 180) % 360 - 180
    west = np.where(lat >= 20, -100., np.where(lat >= 10, -83. - 1.7 * (lat - 10),
                    np.where(lat >= 0, -70. - 1.3 * lat, -70.)))
    east = np.where(lat >= 0, 100., np.where(lat >= -10, 100. - 4.7 * lat, 147.))
    regions = np.ones(lon.shape, dtype=np.int8)
    atlantic = ((longitude >= west) & (longitude < 20)) | ((lat >= 30) & (longitude >= 20) & (longitude < 45))
    regions[atlantic] = 0
    regions[(longitude >= 20) & (longitude < east) & ~atlantic] = 2
    regions[lat >= 66] = 3
    regions[lat < -60] = 4
    return regions


def new_sums():
    return dict(n=0, area_m2=0.0, vec=0.0, amp=0.0, pha=0.0)


def accumulate(sums, selected, area, errors):
    if not np.any(selected):
        return
    w = area[selected]
    sums["n"] += int(np.count_nonzero(selected))
    sums["area_m2"] += float(np.sum(w, dtype=np.float64))
    for key, values in zip(("vec", "amp", "pha"), errors):
        sums[key] += float(np.sum(w * values[selected], dtype=np.float64))


def finish(sums):
    """Area-weighted RMSE in cm."""
    out = dict(n=sums["n"], area_m2=sums["area_m2"])
    for key in ("vec", "amp", "pha"):
        out[f"{key}_rmse_cm"] = (100.0 * np.sqrt(max(sums[key], 0.0) / (2.0 * sums["area_m2"]))
                                 if sums["n"] else float("nan"))
    return out


def read_raw_wet_mask(bathy_file):
    with nc.Dataset(bathy_file) as ds:
        ds.set_auto_mask(False)
        return np.asarray(ds.variables["h_b"][:] > 0.0, dtype=bool)


def resolve_bathy_file(exp_name, resolution):
    """BATHY_FILE used by the run: config copy in the output directory, else experiments.tsv."""
    bathy_file, source = base.resolve_experiment_bathy_file(exp_name, resolution)
    if bathy_file is None:
        raise FileNotFoundError(f"no bathymetry file found for {exp_name} (config in output directory "
                                f"or {base.EXPERIMENTS_TABLE})")
    return bathy_file, source


def process_experiment(exp_name, resolution, interpolators, astro_params):
    """Stream one experiment row block by row block; returns per-support/domain results."""
    v0_deg, f_val, u_deg = astro_params
    exp_dir = os.path.join(base.BASE_OUTPUT_DIR, exp_name)
    print("\n" + "-" * 60)
    print(f">>> Processing experiment: {exp_name} (1/{resolution} deg)", flush=True)

    bathy_file, config_path = resolve_bathy_file(exp_name, resolution)
    raw_wet = read_raw_wet_mask(bathy_file)
    area = base.load_grid_area_eta(resolution)
    print(f"    Bathymetry source: {config_path}\n    Bathymetry (raw h_b>0): {bathy_file}", flush=True)

    kind, datasets, sample_refs, t_vals, t0, t1, t_first = base.load_selected_model_datasets(exp_dir)
    if kind is None:
        raise FileNotFoundError(f"no tide_frame_*/tide_chk_* files in {exp_dir}")
    coord_file = os.path.join(exp_dir, base.COORD_FILENAME)
    try:
        if len(sample_refs) < 13:
            raise ValueError(f"{exp_name}: only {len(sample_refs)} samples in the fit window")
        print(f"    Fit window: day {(t0 - t_first) / 86400:.4f} to {(t1 - t_first) / 86400:.4f}, "
              f"{len(sample_refs)} samples", flush=True)
        hours = t_vals / 3600.0
        omega = np.radians(base.M2_FREQ_CPH)
        x_pinv = np.linalg.pinv(np.column_stack((np.ones_like(hours), np.cos(omega * hours),
                                                 np.sin(omega * hours))))
        zeta_refs = [(datasets[d].variables["zeta"], t) for d, t in sample_refs]
        fill_threshold = 0.1 * float(getattr(zeta_refs[0][0], "_FillValue", 1e20))

        sums = {(s, d): new_sums() for s in SUPPORTS for d in DOMAINS}
        counts = dict(raw_hb=0, computational=0, excluded_dry=0, excluded_nonfinite_model=0,
                      excluded_no_fes=0, active_outside_raw_hb=0)
        coord_ctx = nc.Dataset(coord_file) if kind == "frame" else datasets[0]
        with coord_ctx as dcoord:
            dcoord.set_auto_mask(False)
            lat_var, lon_var = dcoord.variables["lat"], dcoord.variables["lon"]
            ny, nx = lat_var.shape
            if raw_wet.shape != (ny, nx) or area.shape != (ny, nx):
                raise ValueError(f"shape mismatch: h_b {raw_wet.shape}, area {area.shape}, model {(ny, nx)}")
            chunk = base.suggest_chunk_size_lat(len(zeta_refs), nx)
            eta = np.empty((len(zeta_refs), chunk, nx), dtype=np.float64)
            for j0 in range(0, ny, chunk):
                j1 = min(j0 + chunk, ny)
                rows = j1 - j0
                block = eta[:, :rows, :]
                for it, (var, t_index) in enumerate(zeta_refs):
                    block[it] = var[t_index, j0:j1, :]
                block[np.abs(block) >= fill_threshold] = np.nan
                flat = block.reshape(len(zeta_refs), rows * nx)

                active = np.any(flat != 0.0, axis=0)   # NaN != 0 is True; NaN cells fail `finite`
                amp_mod, pha_mod = base.solve_m2_chunk(x_pinv, flat, v0_deg, f_val, u_deg)
                finite_model = np.isfinite(amp_mod) & np.isfinite(pha_mod)

                lat = lat_var[j0:j1, :].astype(np.float64).reshape(-1)
                lon = lon_var[j0:j1, :].astype(np.float64).reshape(-1)
                pts = np.column_stack((lat, np.mod(lon, 360.0)))
                amp_fes = interpolators["amp"](pts)
                pha_fes = interpolators["pha"](pts)
                finite_fes = np.isfinite(amp_fes) & np.isfinite(pha_fes)
                lon_b = base.normalize_longitudes(lon, interpolators["bathy_lon_mode"])
                depth = interpolators["bathy"](np.column_stack((lat, lon_b)))

                w = area[j0:j1, :].reshape(-1)
                raw = raw_wet[j0:j1, :].reshape(-1) & np.isfinite(w)
                comp = raw & active
                counts["raw_hb"] += int(raw.sum())
                counts["computational"] += int((comp & finite_model & finite_fes).sum())
                counts["excluded_dry"] += int((raw & ~active).sum())
                counts["excluded_nonfinite_model"] += int((comp & ~finite_model).sum())
                counts["excluded_no_fes"] += int((comp & finite_model & ~finite_fes).sum())
                counts["active_outside_raw_hb"] += int((active & ~raw_wet[j0:j1, :].reshape(-1)).sum())

                z_mod = amp_mod * np.exp(1j * np.radians(pha_mod))
                z_fes = amp_fes * np.exp(1j * np.radians(pha_fes))
                errors = (np.abs(z_mod - z_fes) ** 2, (amp_mod - amp_fes) ** 2,
                          2.0 * amp_mod * amp_fes * np.maximum(1.0 - np.cos(np.radians(pha_mod - pha_fes)), 0.0))
                regions = region_ids(lon, lat)
                valid_common = finite_model & finite_fes
                support_masks = dict(computational=comp & valid_common, raw_hb=raw & valid_common)
                depth_masks = dict(**{"global": depth > 0.0, "deep": depth > 1000.0,
                                      "shallow": (depth > 0.0) & (depth <= 1000.0)},
                                   **{r: (depth > 0.0) & (regions == i) for i, r in enumerate(REGIONS)})
                for support, smask in support_masks.items():
                    for domain, dmask in depth_masks.items():
                        accumulate(sums[(support, domain)], smask & dmask, w, errors)
                if j0 % max(chunk * 10, 1) == 0:
                    print(f"      rows {j0} -> {j1} / {ny}", flush=True)
    finally:
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass

    if counts["active_outside_raw_hb"]:
        raise RuntimeError(f"{exp_name}: {counts['active_outside_raw_hb']} cells with nonzero zeta "
                           "where h_b <= 0; bathymetry file does not match the run")
    results = {(s, d): finish(sums[(s, d)]) for s in SUPPORTS for d in DOMAINS}
    for s in SUPPORTS:
        r = results[(s, "deep")]
        q = results[(s, "shallow")]
        print(f"    [{s:13s}] Vec deep/shallow = {r['vec_rmse_cm']:.3f}/{q['vec_rmse_cm']:.3f} cm | "
              f"Amp {r['amp_rmse_cm']:.3f}/{q['amp_rmse_cm']:.3f} | Pha {r['pha_rmse_cm']:.3f}/{q['pha_rmse_cm']:.3f} "
              f"| n deep/shallow = {r['n']}/{q['n']}", flush=True)
    print(f"    Cells: {json.dumps(counts)}", flush=True)
    provenance = dict(bathy_source=config_path, bathy_file=bathy_file, coord_file=coord_file,
                      grid_file=base.GRID_FILE_TEMPLATE.format(resolution=resolution),
                      sample_source=kind, n_samples=len(sample_refs),
                      window_days=[(t0 - t_first) / 86400.0, (t1 - t_first) / 86400.0])
    return results, counts, provenance


def read_legacy_reference(path):
    table = {}
    if not path or not os.path.exists(path):
        return table
    with open(path, encoding="utf-8") as fobj:
        header = fobj.readline().split()
        for line in fobj:
            parts = line.split()
            if len(parts) == len(header):
                table[parts[0]] = dict(zip(header[1:], map(float, parts[1:])))
    return table


def legacy_check(exp_name, results, reference):
    if exp_name not in reference:
        return None
    ref = reference[exp_name]
    diffs = {}
    for domain, suffix in (("deep", "Deep"), ("shallow", "Shal")):
        for key, column in (("vec", "Vec"), ("amp", "Amp"), ("pha", "Pha")):
            name = f"{column}_{suffix}"
            if name in ref:
                diffs[name] = results[("raw_hb", domain)][f"{key}_rmse_cm"] - ref[name]
    worst = max((abs(v) for v in diffs.values()), default=0.0)
    return dict(differences_cm=diffs, max_abs_diff_cm=worst, passed=bool(worst <= LEGACY_TOLERANCE_CM))


def write_outputs(summary_path, rows, metadata):
    stem = os.path.splitext(summary_path)[0]
    table = [list(SUMMARY_COLUMNS)]
    for exp, info in metadata["experiments"].items():
        res = rows[exp]
        table.append([exp,
                      *(f"{res[('computational', d)][f'{k}_rmse_cm']:.3f}" for d in ("deep", "shallow")
                        for k in ("vec", "amp", "pha")),
                      f"{res[('computational', 'global')]['vec_rmse_cm']:.3f}",
                      str(info["cells"]["raw_hb"]), str(info["cells"]["computational"]),
                      str(info["cells"]["excluded_dry"])])
    widths = [max(len(r[i]) for r in table) for i in range(len(SUMMARY_COLUMNS))]
    lines = ["  ".join(v.ljust(w) if i == 0 else v.rjust(w) for i, (v, w) in enumerate(zip(r, widths)))
             for r in table]
    with open(summary_path, "w", encoding="utf-8") as fobj:
        fobj.write("\n".join(lines) + "\n")
    with open(stem + ".csv", "w", newline="", encoding="utf-8") as fobj:
        writer = csv.writer(fobj)
        writer.writerow(("experiment", "support", "domain", "n", "area_m2",
                         "vec_rmse_cm", "amp_rmse_cm", "pha_rmse_cm"))
        for exp in metadata["experiments"]:
            for s in SUPPORTS:
                for d in DOMAINS:
                    r = rows[exp][(s, d)]
                    writer.writerow((exp, s, d, r["n"], f"{r['area_m2']:.6e}", f"{r['vec_rmse_cm']:.6f}",
                                     f"{r['amp_rmse_cm']:.6f}", f"{r['pha_rmse_cm']:.6f}"))
    with open(stem + ".json", "w", encoding="utf-8") as fobj:
        json.dump(metadata, fobj, indent=1, allow_nan=True)
    print("\n" + "\n".join(lines))
    print(f">>> Summary: {os.path.abspath(summary_path)}\n>>> Rows: {os.path.abspath(stem + '.csv')}\n"
          f">>> Metadata: {os.path.abspath(stem + '.json')}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="FES2022b M2 RMSE on the model computational wet domain. "
                                "Experiments are given as EXP_NAME:RES, e.g. RB_12:12.")
    p.add_argument("experiments", nargs="*",
                   help="Experiment specs EXP_NAME:RES (default: the experiments in experiments.tsv)")
    p.add_argument("--summary", default=DEFAULT_SUMMARY, help=f"Summary filename (default {DEFAULT_SUMMARY})")
    p.add_argument("--output-dir", default=base.BASE_OUTPUT_DIR, help="Base model output directory")
    p.add_argument("--start-time", default=base.START_TIME_STR)
    p.add_argument("--window-hours", type=float, default=base.WINDOW_HOURS)
    p.add_argument("--target-day", type=float, default=base.TARGET_DAY)
    p.add_argument("--fes-m2-file", default=base.FES_M2_FILE)
    p.add_argument("--rtopo-file", default=base.RTOPO_FILE)
    p.add_argument("--chunk-size-lat-max", type=int, default=base.CHUNK_SIZE_LAT_MAX)
    p.add_argument("--target-chunk-gb", type=float, default=base.TARGET_CHUNK_GB)
    p.add_argument("--grid-template", default=base.GRID_FILE_TEMPLATE,
                   help="Mesh file template with {resolution} (provides area_eta)")
    p.add_argument("--legacy-reference", default="",
                   help="Summary table from compute_m2_fes2022_rmse_and_dissipation.py whose raw-h_b "
                        "values must be reproduced (default: no check)")
    return p.parse_args()


def main():
    args = parse_args()
    started = time.monotonic()
    base.BASE_OUTPUT_DIR = args.output_dir
    base.START_TIME_STR = args.start_time
    base.WINDOW_HOURS = args.window_hours
    base.TARGET_DAY = args.target_day
    base.FES_M2_FILE = args.fes_m2_file
    base.RTOPO_FILE = args.rtopo_file
    base.CHUNK_SIZE_LAT_MAX = args.chunk_size_lat_max
    base.TARGET_CHUNK_GB = args.target_chunk_gb
    base.GRID_FILE_TEMPLATE = args.grid_template
    experiments = base.build_experiment_list(args.experiments, None)
    print(">>> M2 RMSE vs FES2022b on the model computational wet domain", flush=True)
    print(f">>> Output dir: {base.BASE_OUTPUT_DIR}\n>>> Window: {base.WINDOW_HOURS} h ending day {base.TARGET_DAY}",
          flush=True)

    astro = base.calculate_astronomy_numpy(base.START_TIME_STR)
    interpolators = base.load_fes_and_bathy_interpolators()
    if interpolators["bathy"] is None:
        raise RuntimeError("RTopo depth is required for the depth bins")
    reference = read_legacy_reference(args.legacy_reference)
    rows, meta_exp, failed, errors = {}, {}, [], {}
    for exp_name, resolution in experiments.items():
        try:
            results, counts, provenance = process_experiment(exp_name, resolution, interpolators, astro)
        except Exception as exc:  # keep the other experiments; reported and fatal at the end
            errors[exp_name] = f"{type(exc).__name__}: {exc}"
            print(f"!!! {exp_name} skipped: {errors[exp_name]}", flush=True)
            continue
        check = legacy_check(exp_name, results, reference)
        if check is not None:
            print(f"    Legacy raw-h_b check vs {os.path.basename(args.legacy_reference)}: "
                  f"max |diff| = {check['max_abs_diff_cm']:.2e} cm -> {'PASS' if check['passed'] else 'FAIL'}",
                  flush=True)
            if not check["passed"]:
                failed.append(exp_name)
        rows[exp_name] = results
        meta_exp[exp_name] = dict(resolution=resolution, cells=counts, legacy_check=check, **provenance)

    metadata = dict(
        description="M2 RMSE vs FES2022b; area-weighted over the model computational wet domain",
        support_computational="h_b>0 & zeta not identically zero in the fit window & finite model and FES M2",
        support_raw_hb="h_b>0 & finite model and FES M2 (support of compute_m2_fes2022_rmse_and_dissipation.py)",
        domains="global: RTopo H>0; deep: H>1000 m; shallow: 0<H<=1000 m; five ocean sectors",
        harmonics=f"LSQ mean+cos+sin M2 over {base.WINDOW_HOURS} h ending day {base.TARGET_DAY}; amplitude/f, phase+V0+u",
        astronomy=dict(zip(("v0_deg", "f", "u_deg"), map(float, astro))),
        fes=dict(file=base.FES_M2_FILE, interpolation="complex bilinear, native 1/30 deg grid"),
        rtopo=base.RTOPO_FILE, weights=f"area_eta from {base.GRID_FILE_TEMPLATE}",
        metrics="Vec=100*sqrt(<|dZ|^2>/2); Amp=100*sqrt(<dA^2>/2); Pha=100*sqrt(<2AmAf(1-cos dphi)>/2) [cm]",
        legacy_reference=args.legacy_reference or None, job_id=os.environ.get("SLURM_JOB_ID"),
        script=os.path.basename(__file__), experiments=meta_exp, errors=errors,
        rows={exp: {f"{s}/{d}": r[(s, d)] for s in SUPPORTS for d in DOMAINS} for exp, r in rows.items()},
        elapsed_s=time.monotonic() - started)
    if rows:
        write_outputs(args.summary, rows, metadata)
    if errors:
        print(f"!!! Experiments not evaluated: {json.dumps(errors, indent=1)}", flush=True)
    if failed or errors:
        raise SystemExit(f"Legacy check failed for {failed}; not evaluated: {sorted(errors)}")
    print(f"DONE in {time.monotonic() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
