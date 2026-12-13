"""
build_index.py - Phase 3: analyse every image ONCE and save the results.

Running six extractors (including two neural networks) takes ~0.1 s per image,
too slow to do at search time. So we do it once here and save:

  data/index.csv           one row per image: filename + every label
                           + every numeric score the extractors produced
  data/clip_embeddings.npy the 512-number CLIP vector of every image,
                           in EXACTLY the same row order as index.csv
                           (row 7 of the .npy belongs to row 7 of the .csv)

Images that can't be read are skipped (and listed at the end) instead of
crashing the whole run.

Run:  python build_index.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from extractors import extract_all

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def flatten(result):
    """
    Make one extractor result fit in a CSV row: the person box [x1, y1, x2, y2]
    becomes four columns (empty when there is no person).
    """
    row = dict(result)
    box = row.pop("person_box")
    for name, value in zip(["box_x1", "box_y1", "box_x2", "box_y2"], box or [None] * 4):
        row[name] = value
    return row


def build_index(images_dir, index_csv, embeddings_npy):
    """Run all extractors over every image in images_dir and save the index."""
    image_paths = sorted(p for p in Path(images_dir).iterdir()
                         if p.suffix.lower() in IMAGE_EXTENSIONS)
    print(f"Indexing {len(image_paths)} images from {images_dir}")

    rows, embeddings, failed = [], [], []
    for path in tqdm(image_paths, desc="indexing"):
        try:
            result = extract_all(path)
        except Exception as error:          # broken / unreadable image -> skip it
            failed.append((path.name, str(error)))
            continue
        embeddings.append(result.pop("clip_embedding"))
        rows.append({"filename": path.name, **flatten(result)})

    if failed:
        print(f"Skipped {len(failed)} image(s) that could not be processed:")
        for name, error in failed:
            print(f"  {name}: {error}")
    if not rows:
        raise SystemExit("No images could be processed - nothing saved.")

    index = pd.DataFrame(rows)
    index.to_csv(index_csv, index=False)
    embedding_matrix = np.stack(embeddings).astype(np.float32)
    np.save(embeddings_npy, embedding_matrix)

    print(f"\nSaved {len(index)} rows to {index_csv}")
    print(f"Saved embeddings {embedding_matrix.shape} to {embeddings_npy}")
    return index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default=config.IMAGES_DIR, help="folder of images")
    parser.add_argument("--index", default=config.INDEX_CSV, help="output CSV")
    parser.add_argument("--embeddings", default=config.EMBEDDINGS_NPY, help="output .npy")
    args = parser.parse_args()

    index = build_index(args.images, args.index, args.embeddings)

    print("\nHow often each label appears:")
    for column in ["color_grade", "lighting", "shot_scale", "depth_of_field",
                   "composition", "time_of_day", "mood"]:
        counts = index[column].value_counts()
        print(f"  {column:15s}", ", ".join(f"{k} {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
