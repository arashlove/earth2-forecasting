# Earth-2 FourCastNet 3 Forecasting

Run a **1-day forecast** from **ERA5** initial conditions using **FourCastNet 3** in a Docker container (WSL2). The script **`fcn3_1day.py`** pulls ERA5 via ARCO, calls the NIM inference server, and computes RMSE (global or Australia-only) against ERA5 at +24h.

**What is NIM?**  
**NIM** (NVIDIA Inference Microservices) is NVIDIA’s way of packaging a model as a **ready-to-run API in a container**. You run the FourCastNet NIM container (Docker with GPU); it serves an HTTP API (`/v1/health/ready`, `/v1/infer`). You don’t load the model in your own Python — you send an input `.npy` and get back the forecast. So: **NIM = the FourCastNet 3 model served as an HTTP inference API.**

---

## Requirements

- **WSL2** (or Linux) — the pipeline uses Earth2Studio/ARCO; it does not run on Windows.
- **Python** 3.11+
- **NVIDIA GPU** and **FourCastNet NIM container** running at `http://localhost:8000` (see Prerequisites below).

---

## Prerequisites: Get the NIM container running (WSL2)

Do these steps **once** before installing pip dependencies or running the script. Order matters.

### 0) Confirm GPU works inside WSL2

In Ubuntu (WSL2):

```bash
nvidia-smi
```

You should see your NVIDIA GPU. If not, install/update WSL2 and NVIDIA drivers for WSL.

---

### 1) Install and enable Docker for WSL2

1. Install **Docker Desktop for Windows**.
2. Enable **WSL2 backend** in Docker Desktop.
3. **Docker Desktop → Settings → Resources → WSL Integration** → enable your Ubuntu distro.
4. In WSL, verify:
   ```bash
   docker --version
   docker ps
   ```

---

### 2) Create an NVIDIA Cloud Organization

1. Log in at [NGC](https://ngc.nvidia.com).
2. Create an **Organization** (e.g. `wsl2-dev`) so you are not “Welcome Guest”.

---

### 3) Generate an NGC API key (Personal Key)

1. In NGC: **Setup → Generate Personal Key**.
2. Key name (e.g. `wsl2-fourcastnet`), set expiration (e.g. 12 months), select required services.
3. **Generate** and **copy the key** (shown once).

---

### 4) Log in to the NVIDIA Container Registry (in WSL)

```bash
docker login nvcr.io
```

- Username: `$oauthtoken`
- Password: `<your personal key>`

You should see `Login Succeeded`.

---

### 5) Run the FourCastNet NIM container

In WSL:

```bash
export NGC_API_KEY="<your personal key>"
docker run --rm --gpus all --shm-size 4g -p 8000:8000 -e NGC_API_KEY nvcr.io/nim/nvidia/fourcastnet:1.1.0
```

Leave this terminal open. On first run the model is downloaded from NGC (can take a while). Wait until the container is ready.

---

### 6) Check the service is up

In a **second** WSL terminal:

```bash
curl http://localhost:8000/v1/health/ready
```

When it returns `ready`, the NIM API is running. You can now install the Python deps and run the script (below).

---

## Deployment Guide for NVIDIA Earth-2 FourCastNet NIM

Use this section for detailed deployment options (cache, air-gap, stopping the container). Before you start, satisfy all [Prerequisites](#prerequisites-get-the-nim-container-running-wsl2) above.

### View available container information

Container image tags and metadata (NGC CLI):

```bash
ngc registry image info nvcr.io/nim/nvidia/fourcastnet:1.1.0
```

### Pull the container image

**Docker:**

```bash
docker pull nvcr.io/nim/nvidia/fourcastnet:1.1.0
```

The container image is ~34 GB (uncompressed). Download time depends on your connection.

**NGC CLI:**

```bash
ngc registry image pull nvcr.io/nim/nvidia/fourcastnet:1.1.0
```

### Run the container

Minimal run (no cache):

```bash
export NGC_API_KEY="<your NGC API key>"
docker run --rm --name fourcastnet --runtime=nvidia --gpus all --shm-size 4g \
  -p 8000:8000 \
  -e NGC_API_KEY \
  nvcr.io/nim/nvidia/fourcastnet:1.1.0
```

**Recommended:** use a local cache so the model (~6 GB) is downloaded once and reused:

```bash
export LOCAL_NIM_CACHE=~/.cache/nim
export NGC_API_KEY="<your NGC API key>"
mkdir -p $LOCAL_NIM_CACHE

docker run --rm --name fourcastnet --runtime=nvidia --gpus all --shm-size 4g \
  -p 8000:8000 \
  -e NGC_API_KEY \
  -v $LOCAL_NIM_CACHE:/opt/nim/.cache \
  -u $(id -u) \
  nvcr.io/nim/nvidia/fourcastnet:1.1.0
```

- `--shm-size 4g` — shared memory for Triton; increase if needed for larger requests.
- `-v $LOCAL_NIM_CACHE:/opt/nim/.cache` — persist model files on the host.
- `-u $(id -u)` — run as your user so cache files have correct permissions.

On first run the model is downloaded from NGC; later runs use the cache.

### Check status

List running containers:

```bash
docker ps
```

Health check (wait until the NIM is ready, may take a few minutes):

```bash
curl -X GET 'http://localhost:8000/v1/health/ready' -H 'accept: application/json'
```

Expect `{"status":"ready"}` when the NIM is ready to serve.

### Stop a running container

```bash
docker kill <container_id>
```

Use the container ID from `docker ps`. In-flight requests will be cancelled.

### Model checkpoint caching

Creating a cache directory and mounting it (as in the “Run the container” section above) lets the NIM reuse the downloaded model on subsequent runs. This saves considerable time after the first run.

Ensure the cache directory has read/write permissions for the user running inside the container (e.g. use `-u $(id -u)` and `mkdir -p $LOCAL_NIM_CACHE` with your user).

### Air-gap deployment (offline cache)

On a machine with NGC access, run once with a mounted cache so the model is downloaded:

```bash
export LOCAL_NIM_CACHE=/path/to/cache
export NGC_API_KEY="<your key>"
docker run --rm --runtime=nvidia --gpus all --shm-size 4g \
  -p 8000:8000 -e NGC_API_KEY \
  -v ${LOCAL_NIM_CACHE}:/opt/nim/.cache \
  -u $(id -u) \
  nvcr.io/nim/nvidia/fourcastnet:1.1.0
```

Copy `LOCAL_NIM_CACHE` to the air-gapped host. On the air-gapped machine, run **without** `NGC_API_KEY`:

```bash
export LOCAL_NIM_CACHE=/path/to/copied/cache
docker run --rm --runtime=nvidia --gpus all --shm-size 4g \
  -p 8000:8000 \
  -v ${LOCAL_NIM_CACHE}:/opt/nim/.cache \
  -u $(id -u) \
  nvcr.io/nim/nvidia/fourcastnet:1.1.0
```

### Air-gap deployment (local model)

Download the model with NGC CLI on a machine with NGC access:

```bash
ngc registry model download-version nim/nvidia/earth2-sfno-era5-73ch:1.0.0-finetuned
```

Copy the downloaded folder to the air-gapped host, then run with that folder mounted as the NIM workspace and model download disabled:

```bash
export LOCAL_NIM_CACHE=/path/to/earth2-sfno-era5-73ch_v1.0.0-finetuned
docker run --rm --runtime=nvidia --gpus all --shm-size 4g \
  -p 8000:8000 \
  -e NIM_DISABLE_MODEL_DOWNLOAD=1 \
  -v ${LOCAL_NIM_CACHE}:/opt/nim/workspace/ \
  -u $(id -u) \
  nvcr.io/nim/nvidia/fourcastnet:1.1.0
```

---

## Setup: Install Python dependencies (one-time)

In WSL, from the project directory. If you have an existing `.venv` from Windows, remove it first so WSL creates a Linux venv:

```bash
cd "/mnt/c/Users/arashk/OneDrive - decisionsigma.ai/Documents/GitHub/earth2-forecasting"
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Install time:** There are about more than **200 packages** to install (PyTorch, Earth2Studio with data extras, xarray, and their dependencies). Expect **about 2 to 3 hours** on a typical connection; the first run may be longer if many wheels are downloaded or some packages build from source. This is a one-time setup.

---

## How to run

1. **NIM container** must be running (see [Prerequisites](#prerequisites-get-the-nim-container-running-wsl2)). If you stopped it, start it again in one terminal (step 5 above).

2. **In another WSL terminal**, activate the venv and run:

   ```bash
   cd "/mnt/c/Users/arashk/OneDrive - decisionsigma.ai/Documents/GitHub/earth2-forecasting"
   source .venv/bin/activate
   python fcn3_1day.py --t0 2023-01-01T00:00:00Z --steps 4
   ```

   For Australia-only RMSE: add `--australia`.

3. **Outputs** go to `runs/fcn3_1day/` (input `.npy`, `forecast.tar`, extracted `.npy` files). RMSE is printed in the terminal.

---

## 1-day pipeline: script details (`fcn3_1day.py`)

**Data size:** ERA5 via ARCO can be large and slow (initial + terminal = two global-state downloads). Use `--input` to provide your own initial-condition file and/or `--no-verify` to skip terminal download and RMSE.

**What the script does:**

1. **Initial condition:** Download ERA5 at `--t0` via ARCO, or use an existing `.npy` with `--input`.
2. Call NIM `/v1/infer` for `--steps` (default 4 = 24h); use `--stream` to stream the response and extract each time-step as it arrives (no `forecast.tar` written).
3. Extract forecast `.npy` files from the response (or from the stream).
4. **Optional:** Save a quick plot with `--plot` (first channel at 0/6/12/18h → `forecast_plot.png`).
5. **Optional:** Download ERA5 at t0+24h and compute RMSE (skip with `--no-verify`).

**Input shape and API:** The NIM expects input arrays with shape **(1, 1, 73, 721, 1440)** — (batch size, lead time, variables, latitudes, longitudes). The script saves this format when downloading ERA5; see the [NIM API documentation](https://docs.nvidia.com/nim/earth-2/fourcastnet/latest/index.html) and model card for channel details.

**Outputs** (under `--workdir`, default `runs/fcn3_1day/`):

- `fcn_inputs.npy` — input state (float32, shape (1, 1, 73, 721, 1440))
- `forecast.tar` — raw NIM response (omitted if `--stream`)
- `forecast_npy/*.npy` — extracted forecast steps (naming: `{lead_time}_{batch_idx}.npy`, e.g. `024_000.npy`)
- `forecast_plot.png` — when `--plot` is used
- `era5_terminal.npy` — after first verification run (for reuse with `--terminal-input`)

**Example commands:**

```bash
# Global RMSE, 1-day (4 × 6h steps)
python fcn3_1day.py --t0 2023-01-01T00:00:00Z --steps 4

# Australia-only RMSE
python fcn3_1day.py --t0 2023-01-01T00:00:00Z --steps 4 --australia

# Custom workdir and timeout
python fcn3_1day.py --t0 2023-06-15T12:00:00Z --workdir runs/my_run --timeout 3600

# Use your own initial .npy (no ERA5 initial download)
python fcn3_1day.py --input /path/to/fcn_inputs.npy --t0 2023-01-01T00:00:00Z --steps 4

# Forecast only: skip ERA5 terminal download and RMSE
python fcn3_1day.py --t0 2023-01-01T00:00:00Z --steps 4 --no-verify

# Your own input + no verification
python fcn3_1day.py --input /path/to/fcn_inputs.npy --t0 2023-01-01T00:00:00Z --no-verify

# Zero downloads: reuse both initial and terminal from a previous run (e.g. after first run saves era5_terminal.npy)
python fcn3_1day.py --input runs/fcn3_1day/fcn_inputs.npy --terminal-input runs/fcn3_1day/era5_terminal.npy --t0 2023-01-01T00:00:00Z --steps 4
python fcn3_1day.py --input runs/fcn3_1day/fcn_inputs.npy --terminal-input runs/fcn3_1day/era5_terminal.npy --t0 2023-01-01T00:00:00Z --steps 4 --australia

# Stream inference (extract each time-step as it arrives; no forecast.tar)
python fcn3_1day.py --t0 2023-01-01T00:00:00Z --steps 4 --stream

# Save a simple forecast plot (first channel, lead 0/6/12/18h)
python fcn3_1day.py --t0 2023-01-01T00:00:00Z --steps 4 --plot
```

Verification prints **overall RMSE** and a **persistence baseline** (using the initial state as the +24h “forecast”). If **model RMSE < persistence RMSE**, the model is adding value; otherwise the naive “no change” forecast would be better. Use this to judge whether the value is “small” (good) or “large” (bad) in context.

**Option reference:**

| Option | Default | Description |
|--------|---------|-------------|
| `--t0` | `2023-01-01T00:00:00Z` | Initial condition time (UTC, ISO format). ARCO ERA5 only has data before 2023-11-10. |
| `--nim-url` | `http://localhost:8000` | Base URL of the NIM inference server. |
| `--steps` | `4` | Number of forecast steps (each step = 6 h). 4 steps = 24 h (1 day). |
| `--workdir` | `runs/fcn3_1day` | Directory for outputs: `fcn_inputs.npy`, `forecast.tar`, `forecast_npy/`, `era5_terminal.npy` (after first verify). |
| `--australia` | off | Compute RMSE over Australia bbox only (lat -45..-10, lon 110..155). |
| `--timeout` | `1800` | HTTP timeout in seconds for the NIM `/v1/infer` request. |
| `--input PATH` | — | Use this existing initial-condition `.npy` instead of downloading ERA5. Skips the initial ERA5 download. |
| `--terminal-input PATH` | — | Use this `.npy` as terminal (truth) state instead of downloading ERA5. Same shape as forecast (C, H, W). Use with `--input` for zero downloads. |
| `--no-verify` | off | Skip ERA5 terminal download and RMSE; only run forecast and extract outputs. |
| `--stream` | off | Stream inference response; extract each time-step as it arrives (no `forecast.tar` written). |
| `--plot` | off | Save a simple forecast plot (first channel at 0/6/12/18h) to `workdir/forecast_plot.png`. Requires matplotlib. |

---

## Options for running FourCastNet

**NIM server (this project)** — Best for reliable forecasts and integration. Model is in a container; you call the API. Pattern: ERA5 → NIM inference → postprocess → verify.

**Local Earth2Studio (no NIM)** — Best for research and custom Python loops; more setup and version-sensitive.

---

## Integrating with Australian data

- **Australia-only evaluation** — Use `--australia` for RMSE over Australia bbox (lat -45..-10, lon 110..155). Can extend to state/catchment masks.
- **Bias correction** — Add e.g. quantile mapping using BoM or ACCESS.
- **Downscaling** — FCN is ~0.25°; use statistical/ML downscaling or blend with regional models for finer AU workflows.
- **Extensions** — Overall RMSE is printed at verification; save outputs as NetCDF or Zarr for plotting/GIS.

---

## References

- [nvidia/fourcastnet3 on Hugging Face](https://huggingface.co/nvidia/fourcastnet3)
- [NVIDIA NIM for Earth-2 FourCastNet](https://docs.nvidia.com/nim/earth-2/fourcastnet/latest/index.html)
