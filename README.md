# Spray Segmentation Backend

![](./output_masks.png)

Python backend for Spray hold segmentation using SAM2 point prompts, Detectron2 path filtering, and Detectron2 color-based hold filtering.

Client-facing API documentation is available in [API.md](API.md).

## Environment

No `.env` file or database configuration is required for this backend.

## Prerequisites

### 1. Python virtual environment

Create and activate a Python >= 3.11 virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. SAM2

Clone and install [SAM2](https://github.com/facebookresearch/sam2) into the `sam/` directory, then download checkpoints:

```bash
git clone https://github.com/facebookresearch/sam2.git sam
uv pip install -e sam
cd sam/checkpoints && ./download_ckpts.sh && cd ../..
```

### 3. Detectron2 (required for `mode=path_filter` and `mode=color_filter`)

Clone and install [Detectron2](https://github.com/facebookresearch/detectron2) into the `detectron2/` directory.

> **Note (GPU servers with CUDA 13.0+):** The PyTorch cu130 wheel ships with NCCL 2.27.5, which is missing a symbol present only in NCCL 2.28+. Work around this by symlinking the system NCCL over the bundled one before installing Detectron2:
>
> ```bash
> # Install torch matching system CUDA
> uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
>
> # Replace bundled NCCL with system NCCL 2.28+
> mv .venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2 \
>    .venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2.bak
> ln -sf /usr/local/cuda-13.0/lib/libnccl.so.2.28.3 \
>    .venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2
>
> # Verify torch works
> python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
> ```

```bash
git clone https://github.com/facebookresearch/detectron2.git
sudo apt-get install -y ninja-build   # speeds up C++ compilation
uv pip install -e detectron2 --no-build-isolation
```

## Run

```bash
# After completing Prerequisites above:
pip install -r requirements.txt
```

```bash
uvicorn app.main:app --port 5005
```

```bash
uvicorn app.main:app --reload --port 5005
```

```bash
# legacy entrypoint still works
python app.py
```

## Notes

- Keep the service on port `5005` to match the existing client/backend integration.
- `mode=point` works with the SAM2 dependencies only.
- `mode=path_filter` additionally requires Detectron2, the local checkpoint at `models/baseline_20260407.pth`, and the local COCO annotations file at `models/instances_train.json`.
- `mode=color_filter` uses Detectron2 instance masks plus a post-process color classifier with defaults defined in `app/color_filter.py`.
