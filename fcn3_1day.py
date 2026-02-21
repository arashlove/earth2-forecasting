#!/usr/bin/env python3
"""
FourCastNet (NIM) 1-day forecast runner using ERA5 initial + ERA5 terminal verification.

Pipeline:
  1) Initial condition: download ERA5 at t0 via ARCO, or use an existing .npy (--input)
  2) Call NIM /v1/infer for 4 steps (24 hours @ 6h)
  3) Extract forecast outputs
  4) Optional: download ERA5 at t0+24h and compute RMSE (skip with --no-verify)

Notes:
- ERA5 via ARCO can be large/slow; use --input to provide a pre-downloaded initial state and
  --no-verify to skip terminal ERA5 download and RMSE (forecast-only run).
- NIM server does the inference; ERA5 is via Earth2Studio ARCO (no CDS key needed).
"""

from __future__ import annotations

import argparse
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests
import xarray as xr

# Grid size for 0.25° ERA5/FCN3
LAT_SIZE = 721
LON_SIZE = 1440


def parse_iso_datetime(s: str) -> datetime:
    # Accepts "YYYY-MM-DDTHH:MM:SS" or "....Z"
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def download_era5_arco(t: datetime) -> xr.DataArray:
    """
    Download ERA5 state at time t using Earth2Studio ARCO and SFNO variable list.
    Returns xarray DataArray with coords (variable, lat, lon).
    """
    from earth2studio.data import ARCO
    from earth2studio.models.px.sfno import VARIABLES

    ds = ARCO()
    da = ds(time=t.replace(tzinfo=None), variable=VARIABLES)  # ARCO expects naive dt
    return da.load()


def save_fcn_input_npy(da: xr.DataArray, out_path: Path) -> None:
    """
    Save input in the format NIM expects: float32, shape (1, 1, 73, 721, 1440).
    Dimensions: (batch size, lead time, variables, latitudes, longitudes) per API docs.
    ARCO may return extra leading dims (e.g. time); we squeeze to (C, H, W) then add batch and lead time.
    """
    arr = da.to_numpy().astype("float32")
    arr = squeeze_to_spatial_3d(arr)  # -> (C, H, W)
    arr = arr[None, None, ...]  # -> (1, 1, C, H, W)
    np.save(out_path, arr)
    print(f"[ok] wrote input: {out_path}  shape={arr.shape} dtype={arr.dtype}")


def call_nim_infer(
    nim_url: str,
    input_npy: Path,
    input_time_utc: datetime,
    simulation_length: int,
    out_tar: Path,
    timeout_s: int = 1800,
) -> None:
    """POST to NIM /v1/infer (blocking; response saved as tar)."""
    endpoint = nim_url.rstrip("/") + "/v1/infer"
    headers = {"accept": "application/x-tar"}
    with input_npy.open("rb") as f:
        files = {"input_array": f}
        data = {
            "input_time": input_time_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "simulation_length": str(simulation_length),
        }
        print(f"[run] POST {endpoint}  steps={simulation_length}")
        resp = requests.post(
            endpoint, files=files, data=data, headers=headers, timeout=timeout_s
        )
        resp.raise_for_status()
        out_tar.write_bytes(resp.content)
    print(f"[ok] saved forecast tar: {out_tar}  bytes={out_tar.stat().st_size}")


def call_nim_infer_stream(
    nim_url: str,
    input_npy: Path,
    input_time_utc: datetime,
    simulation_length: int,
    out_dir: Path,
    timeout_s: int = 1800,
) -> list[Path]:
    """
    POST to NIM /v1/infer with stream=True; extract each .npy to out_dir as it arrives.
    Returns list of extracted .npy paths. Does not write a tar file.
    """
    endpoint = nim_url.rstrip("/") + "/v1/infer"
    headers = {"accept": "application/x-tar"}
    ensure_dir(out_dir)
    data = {
        "input_time": input_time_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "simulation_length": str(simulation_length),
    }
    print(f"[run] POST {endpoint}  steps={simulation_length} (streaming)")
    with input_npy.open("rb") as f:
        files = {"input_array": f}
        resp = requests.post(
            endpoint,
            files=files,
            data=data,
            headers=headers,
            timeout=timeout_s,
            stream=True,
        )
        resp.raise_for_status()
        with tarfile.open(fileobj=resp.raw, mode="r|") as tar_stream:
            extracted = []
            for member in tar_stream:
                if not member.isfile():
                    continue
                buf = tar_stream.extractfile(member)
                if buf is None:
                    continue
                content = buf.read()
                out_path = out_dir / Path(member.name).name
                out_path.write_bytes(content)
                extracted.append(out_path)
                print(f"     received {out_path.name}")
    npy_files = sorted(out_dir.glob("*.npy"))
    print(f"[ok] extracted {len(npy_files)} npy files to {out_dir}")
    return npy_files


def extract_tar_bytes(tar_path: Path, out_dir: Path) -> list[Path]:
    """Extract tar to out_dir and return list of extracted .npy files."""
    ensure_dir(out_dir)
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(out_dir)
    npy_files = sorted(out_dir.glob("*.npy"))
    print(f"[ok] extracted {len(npy_files)} npy files to {out_dir}")
    if npy_files:
        print("     first files:", ", ".join(p.name for p in npy_files[:5]))
    return npy_files


def squeeze_to_spatial_3d(arr: np.ndarray) -> np.ndarray:
    """Reduce to (C, H, W) by squeezing leading singleton dimensions."""
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def ensure_nim_input_shape(arr: np.ndarray) -> np.ndarray:
    """Return array with shape (1, 1, 73, 721, 1440) for NIM. Handles old (1,1,1,...) or (1,73,...) etc."""
    arr = squeeze_to_spatial_3d(arr)
    return arr[None, None, ...].astype(np.float32)


def ensure_lat_lon_layout(arr: np.ndarray) -> np.ndarray:
    """
    Ensure array is (C, lat, lon) = (C, 721, 1440). NIM may use (C, lon, lat) or flattened.
    """
    if arr.ndim != 3:
        return arr
    c, d1, d2 = arr.shape
    if d1 == LAT_SIZE and d2 == LON_SIZE:
        return arr
    if d1 == LON_SIZE and d2 == LAT_SIZE:
        return np.transpose(arr, (0, 2, 1)).copy()  # (C, lon, lat) -> (C, lat, lon)
    if d1 == 1 and d2 == LAT_SIZE * LON_SIZE:
        return arr.reshape(c, LAT_SIZE, LON_SIZE)
    if d1 == LAT_SIZE * LON_SIZE and d2 == 1:
        return arr.reshape(c, LAT_SIZE, LON_SIZE)
    return arr


def load_forecast_step(out_dir: Path, hour: int) -> np.ndarray:
    """
    NIM typically writes files named like:
      000_000.npy, 006_000.npy, 012_000.npy, 018_000.npy, 024_000.npy, ...
    """
    fname = f"{hour:03d}_000.npy"
    path = out_dir / fname
    if not path.exists():
        matches = sorted(out_dir.glob(f"{hour:03d}_*.npy"))
        if not matches:
            raise FileNotFoundError(
                f"Could not find forecast file for hour={hour} in {out_dir}"
            )
        path = matches[0]
    arr = np.load(path)
    arr = squeeze_to_spatial_3d(arr)
    return arr.astype(np.float32)


def australia_mask(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Build index masks for an Australia bounding box.
    Approx bbox: lat -45..-10, lon 110..155 (lon normalized to 0..360).
    """
    lat_mask = (lat >= -45.0) & (lat <= -10.0)
    lon_norm = np.where(lon < 0.0, lon + 360.0, lon)
    lon_mask = (lon_norm >= 110.0) & (lon_norm <= 155.0)
    return lat_mask, lon_mask


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    d = (a - b).astype(np.float64)
    return float(np.sqrt(np.mean(d * d)))


def standard_lat_lon_025() -> tuple[np.ndarray, np.ndarray]:
    """Standard 0.25° grid for ERA5/FCN3."""
    lat = np.linspace(90.0, -90.0, LAT_SIZE)
    lon = np.linspace(0.0, 360.0, LON_SIZE, endpoint=False)
    return lat, lon


def _save_forecast_plot(out_dir: Path, workdir: Path, steps: int) -> None:
    """Plot first channel at lead 0/6/12/18h into workdir/forecast_plot.png."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib not installed; skipping --plot")
        return
    n_plots = min(4, steps + 1)
    fig, axes = plt.subplots(2, 2)
    axes = axes.flatten()
    for i in range(n_plots):
        hour = i * 6
        arr = load_forecast_step(out_dir, hour)
        # First channel (e.g. 10m wind component or similar)
        field = arr[0]
        axes[i].set_title(f"Lead time: {hour}h")
        axes[i].imshow(field, vmin=-10, vmax=10, cmap="coolwarm")
    for j in range(n_plots, 4):
        axes[j].set_visible(False)
    plt.tight_layout()
    out_path = workdir / "forecast_plot.png"
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"[ok] saved plot: {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="1-day FCN3 forecast via NIM with ERA5 initial + terminal verification."
    )
    p.add_argument(
        "--t0",
        default="2023-01-01T00:00:00Z",
        help="Initial time (UTC ISO). ARCO ERA5 is only available before 2023-11-10.",
    )
    p.add_argument("--nim-url", default="http://localhost:8000", help="NIM base URL.")
    p.add_argument(
        "--steps",
        type=int,
        default=4,
        help="Forecast steps (6h each). 4 = 24h.",
    )
    p.add_argument(
        "--workdir",
        default="runs/fcn3_1day",
        help="Output working directory.",
    )
    p.add_argument(
        "--australia",
        action="store_true",
        help="Compute metrics over Australia bbox only.",
    )
    p.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="HTTP timeout for inference (sec).",
    )
    p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Use this existing initial-condition .npy instead of downloading ERA5 (same format: float32, shape (1, 1, 73, 721, 1440) or (1, C, H, W)).",
    )
    p.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip ERA5 terminal download and RMSE; only run forecast and extract outputs.",
    )
    p.add_argument(
        "--terminal-input",
        type=Path,
        default=None,
        help="Use this .npy as terminal (truth) state instead of downloading ERA5. Same format as forecast: (C, H, W) or (1, C, H, W). Use with --input to run with zero downloads.",
    )
    p.add_argument(
        "--stream",
        action="store_true",
        help="Stream inference response and extract each time-step as it arrives (no forecast.tar written).",
    )
    p.add_argument(
        "--plot",
        action="store_true",
        help="Save a simple forecast plot (first channel, lead 0/6/12/18h) to workdir/forecast_plot.png.",
    )
    args = p.parse_args()

    t0 = parse_iso_datetime(args.t0)
    tT = t0 + timedelta(hours=6 * args.steps)  # terminal time (+24h if steps=4)

    workdir = Path(args.workdir)
    ensure_dir(workdir)
    out_dir = workdir / "forecast_npy"
    ensure_dir(out_dir)

    # 0) Health check
    ready = requests.get(
        args.nim_url.rstrip("/") + "/v1/health/ready",
        timeout=10,
    )
    print("[health]", ready.text.strip())

    # 1) Initial condition: existing file or download ERA5
    if args.input is not None:
        input_npy = Path(args.input)
        if not input_npy.is_absolute():
            input_npy = input_npy.resolve()
        if not input_npy.exists():
            raise FileNotFoundError(f"Initial condition file not found: {input_npy}")
        print(f"[ok] using existing input: {input_npy}")
    else:
        print(f"[data] downloading ERA5 initial: {t0.isoformat()}")
        da0 = download_era5_arco(t0)
        input_npy = workdir / "fcn_inputs.npy"
        save_fcn_input_npy(da0, input_npy)

    # 2) Forecast via NIM (blocking or streaming). Normalize input to (1, 1, 73, 721, 1440) so old cached files work.
    nim_input_path = workdir / "fcn_inputs_for_nim.npy"
    arr = np.load(input_npy).astype(np.float32)
    np.save(nim_input_path, ensure_nim_input_shape(arr))
    if args.stream:
        call_nim_infer_stream(
            nim_url=args.nim_url,
            input_npy=nim_input_path,
            input_time_utc=t0,
            simulation_length=args.steps,
            out_dir=out_dir,
            timeout_s=args.timeout,
        )
    else:
        out_tar = workdir / "forecast.tar"
        call_nim_infer(
            nim_url=args.nim_url,
            input_npy=nim_input_path,
            input_time_utc=t0,
            simulation_length=args.steps,
            out_tar=out_tar,
            timeout_s=args.timeout,
        )
        extract_tar_bytes(out_tar, out_dir)

    if args.plot:
        _save_forecast_plot(out_dir, workdir, args.steps)

    if args.no_verify:
        print(f"[done] outputs in: {workdir} (verification skipped)")
        return

    # 3) Load forecast at terminal lead time
    terminal_hour = 6 * args.steps
    yT = load_forecast_step(out_dir, terminal_hour)
    print(f"[ok] loaded forecast +{terminal_hour}h shape={yT.shape} dtype={yT.dtype}")

    # 4) Terminal state: from file or download ERA5
    if args.terminal_input is not None:
        tpath = Path(args.terminal_input)
        if not tpath.is_absolute():
            tpath = tpath.resolve()
        if not tpath.exists():
            raise FileNotFoundError(f"Terminal state file not found: {tpath}")
        xT = np.load(tpath).astype(np.float32)
        xT = squeeze_to_spatial_3d(xT)
        print(f"[ok] using existing terminal state: {tpath}")
        lat, lon = standard_lat_lon_025()
    else:
        print(f"[data] downloading ERA5 terminal: {tT.isoformat()}")
        daT = download_era5_arco(tT)
        xT = daT.to_numpy().astype(np.float32)
        # Save for reuse (same layout as forecast: C, H, W)
        terminal_npy = workdir / "era5_terminal.npy"
        np.save(terminal_npy, xT)
        print(f"[ok] saved terminal state for reuse: {terminal_npy}")
        lat = (
            daT["lat"].to_numpy()
            if "lat" in daT.coords
            else daT["latitude"].to_numpy()
        )
        lon = (
            daT["lon"].to_numpy()
            if "lon" in daT.coords
            else daT["longitude"].to_numpy()
        )

    # 5) Load initial state for persistence baseline (forecast = "no change")
    x0 = np.load(input_npy).astype(np.float32)
    x0 = squeeze_to_spatial_3d(x0)
    # Normalize to (C, lat, lon) = (C, 721, 1440) for consistent masking
    yT = ensure_lat_lon_layout(yT)
    xT = ensure_lat_lon_layout(xT)
    x0 = ensure_lat_lon_layout(x0)

    # 6) Apply region mask if requested
    do_australia = args.australia and (yT.shape[1] == LAT_SIZE and yT.shape[2] == LON_SIZE)
    if args.australia and not do_australia:
        print(
            f"[warn] forecast shape {yT.shape} is not (C, {LAT_SIZE}, {LON_SIZE}); "
            "skipping Australia mask, using global."
        )
    if do_australia:
        lat_mask, lon_mask = australia_mask(lat, lon)
        yT_eval = yT[:, lat_mask, :][:, :, lon_mask]
        xT_eval = xT[:, lat_mask, :][:, :, lon_mask]
        x0_eval = x0[:, lat_mask, :][:, :, lon_mask]
        region_label = "Australia bbox"
    else:
        yT_eval = yT
        xT_eval = xT
        x0_eval = x0
        region_label = "global"

    # 7) Overall RMSE and persistence baseline
    score = rmse(yT_eval, xT_eval)
    score_persist = rmse(x0_eval, xT_eval)
    better = "yes" if score < score_persist else "no"
    print(f"\n[metric] RMSE (+{terminal_hour}h) ({region_label}):")
    print(f"  model:   {score:.4f}")
    print(f"  persist: {score_persist:.4f}  (model < persist? {better})")
    print("  Persistence = using initial state as +24h forecast (no model).")
    print(f"\n[done] outputs in: {workdir}")


if __name__ == "__main__":
    main()
