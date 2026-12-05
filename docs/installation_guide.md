# Installation Guide

This guide reproduces the environment used for the final RoadGuard AI run and the
generic CPU/GPU paths.

## 1. Verified environment (this submission)

| Item | Value |
|---|---|
| OS | Fedora Linux 45 |
| Python | 3.14.7 (virtual environment `.venv`) |
| PyTorch | 2.15.0+cpu |
| Ultralytics | 8.4.227 |
| Device | CPU only (AMD Ryzen 5 7520U, 8 threads, 14 GB RAM) |
| Disk free during run | ~345 GB |

The project also runs on Python 3.10–3.13. Use 3.12 if your platform does not
yet provide wheels for very new Python versions.

## 2. System packages (Fedora)

```bash
sudo dnf install -y git gcc gcc-c++ make cmake libGL glib2 libSM libXext libXrender python3-pip
```

For OpenCV headless (used by this project) no desktop GUI libraries are required
at runtime beyond the packages above.

## 3. Create the environment

```bash
cd RoadGuard-AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### CPU-only PyTorch (used here)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### NVIDIA GPU (optional)

```bash
# Choose the CUDA build matching your driver: https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Verify:

```bash
python -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"
pip check
```

Expected on the verified CPU machine: `2.15.0+cpu False 8.4.227` and
`No broken requirements found.`

## 4. Optional: Playwright for screenshots/tests

The application does **not** require Playwright. It was installed only to capture
the submission screenshots from this headless machine:

```bash
pip install playwright
# Chromium is already cached on the verified machine; otherwise:
# playwright install chromium
```

## 5. Dataset and model

The repository does **not** commit the 13.2 GB RDD2022 archive or `.pt` weights.
Follow:

1. `docs/dataset_documentation.md` – download + checksum + extraction.
2. `docs/training_guide.md` – prepare the subset, train, and evaluate.
3. `docs/user_guide.md` – run the Streamlit application.

If `models/trained/best.pt` is absent, the application still starts and clearly
reports that setup is required.

## 6. Run the application

```bash
source .venv/bin/activate
streamlit run app.py
```

Open <http://localhost:8501>. Health check:

```bash
curl http://127.0.0.1:8501/_stcore/health
# ok
```

## 7. Run the tests

```bash
pytest -q
```

The full suite must pass without a trained model; tests that need real weights
skip gracefully when weights are unavailable.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `libGL.so.1` missing | `sudo dnf install mesa-libGL` |
| PyTorch wheel not found on Python 3.14 | Use Python 3.12 in a conda/venv environment |
| Model download blocked | Put `yolo11n.pt` in `models/pretrained/` manually |
| Port 8501 busy | `streamlit run app.py --server.port 8502` |
| CUDA out of memory | Lower `--batch`, or use `--device cpu` |
| Training is very slow | Use the documented CPU subset (`--max-images 2000`) and `--imgsz 416` |
