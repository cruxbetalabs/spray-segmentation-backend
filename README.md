# Spray Segmentation Backend

![](./output_masks.png)

Python backend for Spray hold segmentation using SAM2 point prompts, Detectron2 path filtering, and Detectron2 color-based hold filtering.

Client-facing API documentation is available in [API.md](API.md).

## Environment

No `.env` file or database configuration is required for this backend.

## Run

```bash
# Step 1: create a Python (>= 3.11) virtual env
# Step 2: enter into that venv
# Step 3: install SAM2 https://github.com/facebookresearch/sam2 as `sam/`
# Step 4: install Detectron2 if you want to use mode=path_filter

# Then proceed with the following commands:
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
