"""
test_extractors.py - run all six extractors on a few images and save a grid
of thumbnails with their labels, so a human can check the labels make sense.

Each thumbnail shows:
  green box  = the largest person YOLO found (used for shot scale, DoF, ...)
  red dot    = the subject centre used for composition
  text below = the six labels and the key numbers behind them

Run:  python test_extractors.py            (12 images: 6 with people, 6 without)
      python test_extractors.py --num 150  (more images: also prints how
                                            often each label appears)
Output: results/phase2_extractor_test.jpg and results/phase2_extractor_test.csv
"""

import argparse

import cv2
import matplotlib
matplotlib.use("Agg")   # draw straight to a file, no window
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle
from tqdm import tqdm

import config
from extractors import extract_all
from extractors.common import load_image

LABEL_COLUMNS = ["color_grade", "lighting", "shot_scale", "depth_of_field",
                 "composition", "time_of_day", "mood"]
GRID_COLUMNS = 4
GRID_IMAGES = 12


def pick_images(num):
    """Half images whose caption mentions a person, half without (fixed seed)."""
    meta = pd.read_csv(config.IMAGES_METADATA_CSV)
    people = meta[meta.caption_mentions_person].sample(num // 2, random_state=config.RANDOM_SEED)
    others = meta[~meta.caption_mentions_person].sample(num - num // 2, random_state=config.RANDOM_SEED)
    # interleave people / other so the grid shows a mix
    names = [n for pair in zip(people.filename, others.filename) for n in pair]
    return [config.IMAGES_DIR / n for n in names]


def caption(row):
    """The text printed under each thumbnail."""
    return "\n".join([
        f"grade: {row['color_grade']}  (sat p90 {row['sat_p90']:.2f}, b* {row['mean_b']:.1f}, split {row['split_tone']:.1f})",
        f"light: {row['lighting']}  (mean L {row['mean_brightness']:.0f}, dark {row['pct_dark']:.0%})",
        f"scale: {row['shot_scale']}  (person area {row['person_area_ratio']:.0%})",
        f"DoF: {row['depth_of_field']}  (sharp ratio {row['sharpness_ratio']:.1f})",
        f"comp: {row['composition']}  (thirds {row['dist_to_thirds']:.2f}, ctr {row['dist_to_center']:.2f}, sym {row['symmetry']:.2f})",
        f"time: {row['time_of_day']} ({row['p_' + row['time_of_day']]:.0%})   mood: {row['mood']} ({row['p_' + row['mood']]:.0%})",
    ])


def draw_grid(rows, out_path):
    n_rows = (len(rows) + GRID_COLUMNS - 1) // GRID_COLUMNS
    fig, axes = plt.subplots(n_rows, GRID_COLUMNS, figsize=(5 * GRID_COLUMNS, 6.2 * n_rows))
    for ax in axes.flat:
        ax.axis("off")

    for ax, row in zip(axes.flat, rows):
        image = cv2.cvtColor(load_image(config.IMAGES_DIR / row["filename"]), cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        ax.imshow(image)
        if row["person_box"] is not None:
            x1, y1, x2, y2 = row["person_box"]
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="lime", lw=2))
        ax.plot(row["subject_x"] * width, row["subject_y"] * height, "o", color="red",
                markersize=9, markeredgecolor="white")
        ax.set_title(row["filename"], fontsize=9)
        ax.text(0, -0.03, caption(row), transform=ax.transAxes, fontsize=8,
                va="top", family="monospace")

    fig.tight_layout()
    fig.savefig(out_path, dpi=80)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num", type=int, default=GRID_IMAGES, help="how many images to test")
    args = parser.parse_args()

    rows = []
    for path in tqdm(pick_images(args.num), desc="extracting"):
        row = extract_all(path)
        row.pop("clip_embedding")   # 512 numbers - not useful to print
        row["filename"] = path.name
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / "phase2_extractor_test.csv", index=False)
    draw_grid(rows[:GRID_IMAGES], config.RESULTS_DIR / "phase2_extractor_test.jpg")

    pd.set_option("display.width", 200)
    print(table[["filename"] + LABEL_COLUMNS].head(GRID_IMAGES).to_string(index=False))
    print(f"\nHow often each label appears in these {len(table)} images:")
    for column in LABEL_COLUMNS:
        print(f"  {column:15s}", table[column].value_counts().to_dict())
    print("\nSaved results/phase2_extractor_test.jpg and results/phase2_extractor_test.csv")


if __name__ == "__main__":
    main()
