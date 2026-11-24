# SpatialDemo

Convert a set of photographs into a queryable 3D scene. Point a camera around a room, run the pipeline, and ask natural-language questions about the space — "How many chairs are there?", "What is near the door?" — while navigating a photorealistic Gaussian Splat in the browser.

## Demo

![SpatialDemo screenshot](docs/screenshot.png)

## Data and credits

The room in the demo is the `room` scene from the Mip-NeRF 360 dataset (Barron et al., Google Research). The photos are not mine and they are not in this repo. To run the demo on the same scene, download the dataset and copy the `room` photos into `data/input/room/`. Check the dataset's terms before you reuse it.

- **Dataset:** Mip-NeRF 360, scene `room` (311 photos). Download: https://storage.googleapis.com/gresearch/refraw360/360_v2.zip
- **Paper:** Barron, Mildenhall, Verbin, Srinivasan and Hedman, "Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields", CVPR 2022. https://arxiv.org/abs/2111.12077
- **Gaussian Splat training:** [graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Kerbl et al., 2023)
- **This repo:** the pipeline, the API, the web viewer and the natural-language queries are mine (Giovanni Bazie).

## How it works

```
Photos → SfM poses → Semantic detection → Gaussian Splat training → Semantic fusion → Web viewer + NL queries
```

| Step | Tool | Output |
|------|------|--------|
| 1. Preprocess | Python / PIL | Resized images, `manifest.json` |
| 2. Structure-from-Motion | COLMAP + pycolmap | Camera poses `cameras.json` |
| 2b. Semantic extraction | YOLO-World (yolov8x-worldv2) | Per-image detection JSON |
| 3. Gaussian Splat training | graphdeco-inria/gaussian-splatting (Colab T4) | `scene.ply` |
| 3b. Semantic fusion | Ray casting + DBSCAN | `spatial_index.json` |
| 4. API | FastAPI + Gemini 2.5 Flash | REST endpoints |
| 5. Web viewer | React + Vite + @mkkellogg/gaussian-splats-3d | Interactive browser UI |

## Stack

- **Python 3.10** — pipeline + API (conda env with PyTorch 2.5.1 + CUDA 12.4)
- **COLMAP 4.1** — Structure-from-Motion
- **YOLO-World** — open-vocabulary object detection
- **Gaussian Splatting** — photorealistic 3D scene representation
- **FastAPI** — REST backend serving the spatial index
- **Google Gemini 2.5 Flash** — natural-language spatial queries
- **React + Vite + Tailwind CSS v4** — web frontend

## Setup

### Prerequisites

- [COLMAP](https://colmap.github.io/) installed (Windows: `E:\PROGRAMS\COLMAP\bin\colmap.exe`)
- conda environment at `E:\conda-envs\spatialdemo` (Python 3.10, PyTorch 2.5.1+cu124)
- Google Gemini API key (free tier works)

### Install

```bash
# Python deps (in conda env)
pip install -r requirements.txt

# Web deps
cd web && npm install
```

### Configure

```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### Run the pipeline

```bash
# 1. Place images in data/input/room/
python -m pipeline.step1_preprocess

# 2. Estimate camera poses
python -m pipeline.step2_sfm

# 2b. Run semantic detection
python -m pipeline.step2b_semantic

# 3. Train Gaussian Splat (requires CUDA — use Colab if no GPU)
#    See scripts/train_splat_colab.ipynb
#    Place output scene.ply in data/output/

# 3b. Fuse semantics into 3D
python -m pipeline.step3b_fusion
```

### Start the app

```bash
# Terminal 1 — API
cd api && uvicorn main:app --reload

# Terminal 2 — Web
cd web && npm run dev
```

Open [http://localhost:5173](http://localhost:5173).

## Project structure

```
pipeline/           # Steps 1–3b
  step1_preprocess.py
  step2_sfm.py
  step2b_semantic.py
  step3b_fusion.py
  utils/
api/                # FastAPI backend
  routes/           # /scene, /objects, /ask
  services/         # spatial_index, llm_bridge
web/                # React frontend
  src/components/   # SplatViewer, QueryChat, ObjectMarkers, InfoPanel
scripts/
  train_splat_colab.ipynb   # Colab training notebook
data/
  input/room/       # Mip-NeRF 360 'room' photos (not committed)
  poses/            # COLMAP output + cameras.json
  semantic_2d/      # Per-image detections
  output/           # spatial_index.json, scene.ply (not committed)
```

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/scene/{id}/metadata` | Scene stats |
| GET | `/scene/{id}/splat` | Serve `.ply` file |
| GET | `/objects/{id}` | Object list with 3D positions |
| POST | `/ask` | Natural-language spatial query |
