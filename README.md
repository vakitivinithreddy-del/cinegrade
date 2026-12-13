# CineMatch — Query by Shot Specification

**A Content-Based Image Retrieval (CBIR) system that finds photos by *how they are shot*, not by *what is in them*.**

Classic CBIR offers five query types: by keyword, by example, by sketch, by colour layout and by concept layout. CineMatch adds a sixth: **query by shot specification**. You describe the *cinematographic look* you want:

> *"dark, moody close-up with a teal & orange grade and a blurred background"*

CineMatch returns photos with that look, whatever their subject: a street, a face, a forest. Photographers and directors of photography (DOPs) can use it to build mood boards and reference lookbooks without tagging every image by hand.

![CineMatch app](results/phase5_app_screenshot.jpg)

## What it understands

| Attribute | Labels | How it is measured |
|---|---|---|
| Colour grade | teal_orange, warm, cool_blue, desaturated, neutral | Split-toning analysis: hue and saturation of the shadows vs the highlights (Lab/HSV) |
| Lighting | low_key, high_key, normal, silhouette | Brightness histogram statistics; the person's brightness vs the background |
| Shot scale | close_up, medium, wide, no_person | Size of the largest person box from YOLOv8n |
| Depth of field | shallow, deep | Laplacian sharpness of the subject vs the background |
| Composition | rule_of_thirds, centered, symmetric, other | Subject position (person box or saliency peak) and mirror symmetry |
| Time of day | golden_hour, night, daytime | CLIP zero-shot |
| Mood | moody, cheerful, calm, dramatic | CLIP zero-shot |

Each attribute is stored both as a **label** and as the **numbers** behind it. The search uses the numbers to give partial credit, so near-misses still rank sensibly. Free text ("rainy street") can be added, and is matched with CLIP.

## Installation (Windows, macOS or Linux; CPU only, no GPU needed)

Requires **Python 3.10+**. Tested with Python 3.10.11, torch 2.14.1 (CPU), opencv-python 5.0.0, ultralytics 8.4.192, open_clip_torch 3.3.0 and streamlit 1.65.0.

```bash
python -m venv .venv
```
```bash
.venv\Scripts\python -m pip install -r requirements.txt
```

On macOS/Linux, use `.venv/bin/python` instead of `.venv\Scripts\python` in every command. The models (YOLOv8n ~6 MB, CLIP ViT-B/32 ~600 MB) download into `models/` automatically the first time they are needed.

## Quick start

**1. Download the photos.** This gets 1,500 photos from the Unsplash Lite dataset (half with people), 640 px wide, into `data/images/`:
```bash
.venv\Scripts\python download_dataset.py
```

**2. Build the search index.** This runs every extractor once and writes `data/index.csv` and `data/clip_embeddings.npy`. It took 6–19 minutes on a laptop CPU.
```bash
.venv\Scripts\python build_index.py
```

**3. Run the app.** Then open http://localhost:8501.
```bash
.venv\Scripts\python -m streamlit run app.py
```

You can also search from the command line:
```bash
.venv\Scripts\python search.py "golden hour silhouette" --grid results/my_query.jpg
```

Optional: check the extractors on 12 sample images and see their labels on thumbnails (`results/phase2_extractor_test.jpg`):
```bash
.venv\Scripts\python test_extractors.py
```

## Reproducing the evaluation

**1. Make the synthetic colour-graded test set:** 200 photos × 5 grades, saved in `data/graded/`.
```bash
.venv\Scripts\python make_graded_set.py
```

**2. Index the graded set:**
```bash
.venv\Scripts\python build_index.py --images data/graded --index data/graded_index.csv --embeddings data/graded_embeddings.npy
```

**3. Label images.** This writes `data/labels.csv`. The included labels are explained in `results/labelling_notes.md`.
```bash
.venv\Scripts\python -m streamlit run label_tool.py
```

**4. Run both experiments.** Tables, charts and example grids go to `results/`.
```bash
.venv\Scripts\python evaluate.py
```

The measured results and what they mean are in **[results/summary.md](results/summary.md)**. In short:

- **Colour grade (synthetic set, true answer known):** CineMatch mAP **0.749** vs colour histogram 0.463 vs CLIP text 0.328. P@10: 0.95 vs 0.67 vs 0.40.
- **20 multi-attribute queries (labelled set):** CineMatch P@10 **0.345** vs CLIP text 0.18 vs random 0.06.
- **Extractor accuracy:** shot scale 0.83, lighting 0.78, depth of field 0.74, composition 0.42 (the weakest part).
- ⚠️ **About the labels:** all 200 labels in `data/labels.csv` were made by an AI model (Claude) viewing the images, not by a human. See the summary for what this means.

## Project structure

```
cinematch/
  config.py            every path, threshold, prompt and setting, in one place
  requirements.txt
  download_dataset.py  Phase 1: get 1,500 Unsplash Lite photos
  extractors/          Phase 2: one file per attribute
    common.py          shared image loader (resizes to 640 px)
    color_grade.py  lighting.py  shot_scale.py
    depth_of_field.py  composition.py  mood.py
  test_extractors.py   labels next to thumbnails, for checking by eye
  build_index.py       Phase 3: run all extractors once -> index.csv + clip_embeddings.npy
  search.py            Phase 4: scoring, ranking, keyword parser, "why it matched"
  app.py               Phase 5: Streamlit search interface
  make_graded_set.py   Phase 6: synthetic colour-graded test set
  label_tool.py        Phase 6: page for labelling images by hand
  evaluate.py          Phase 6: metrics, baselines, charts
  MODULE_GUIDE.md      plain-language explanation of every module (for the report and viva)
  data/                images, graded/, labels.csv, index files (generated)
  models/              downloaded model weights (generated)
  results/             tables, charts, example grids, summary.md
```

To change how strict any attribute is, edit the numbers in `config.py` and run `build_index.py` again.

## Known limitations

- **Composition** is barely better than always guessing "other" (accuracy 0.420 vs 0.415).
- **Shot scale** uses only the person-box size, so a waist-up person in a tall photo can be called a close-up. Hands-only shots are not detected as people.
- **Depth of field:** a smooth area that is in focus (sky, plain wall) looks "blurry" to the Laplacian sharpness measure.
- **Colour grade** describes the colours in the photo, so colourful *content* (turquoise water next to orange sand) can look like a grade. Its labels are also stricter than its ranking (see summary).
- **Mood and time of day:** CLIP can mistake "dark" for "night".
- **Evaluation:** labels from a single AI annotator (no human labels), a few small classes (close_up: 4 images, symmetric: 7), and simple synthetic grades.

## Credits

- Photos: [Unsplash Lite dataset](https://unsplash.com/data). Photographer credits for every image are in `data/images_metadata.csv`.
- Person detection: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- CLIP: [OpenCLIP](https://github.com/mlfoundations/open_clip) ViT-B/32, LAION-2B weights.
- Saliency: Spectral Residual method (Hou & Zhang, CVPR 2007), implemented in numpy.
