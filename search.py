"""
search.py - Phase 4: rank images by how well they match a SHOT SPECIFICATION.

A query is:
  attributes : the look you want, e.g. {"lighting": "low_key", "shot_scale": "close_up"}
               ("any" or a missing attribute = don't care)
  weights    : how important each attribute is, 0..1 (default 1 for each)
  text       : optional free text, e.g. "rainy street", matched with CLIP
  text_weight: importance of the free text (default 1)

How one image is scored:
  1. For every wanted attribute:
        attribute score = 0.6 x (1 if its label matches, else 0)
                        + 0.4 x strength
     "strength" (0..1) says how STRONGLY the image shows the wanted value,
     computed from the numbers saved in the index (e.g. for low_key: the
     darker the image, the stronger). So:
       - among images whose label matches, the strongest examples rank first
       - an image that just misses the label (e.g. quite dark but labelled
         "normal") still gets partial credit instead of zero.
  2. Free text: CLIP cosine similarity between the text and each image,
     rescaled so the best image in the collection gets 1 and the worst 0.
  3. Final score = weighted average of all of the above (0..1).

Also includes parse_query(), which turns typed text like
"dark moody close-up teal orange" into attribute values.

Run:  python search.py "dark moody close-up teal orange"
      python search.py "golden hour silhouette" --top 8 --grid results/my_query.jpg
"""

import argparse
import functools
import re

import numpy as np
import pandas as pd

import config

LABEL_COLUMNS = list(config.ATTRIBUTE_LABELS)   # color_grade, lighting, ...
_cache = {}                                     # index + embeddings, loaded once


def load_index():
    """Read index.csv and clip_embeddings.npy (only the first time)."""
    if not _cache:
        _cache["index"] = pd.read_csv(config.INDEX_CSV)
        _cache["embeddings"] = np.load(config.EMBEDDINGS_NPY)
    return _cache["index"], _cache["embeddings"]


# ---------------------------------------------------------------------------
# Strength: how strongly each image shows a wanted value (0..1)
# ---------------------------------------------------------------------------
def ramp(values, zero_at, full_at):
    """
    Straight line: 0 when value = zero_at, 1 when value = full_at, clipped to 0..1.
    Works for both directions (e.g. zero_at=50, full_at=15 means "darker is better").
    Missing values (NaN) get 0.
    """
    t = (np.asarray(values, dtype=float) - zero_at) / (full_at - zero_at)
    return np.nan_to_num(np.clip(t, 0, 1))


def hue_closeness(hues, hue_range):
    """1 if the hue is inside hue_range, falling to 0 at HUE_FALLOFF degrees outside it."""
    low, high = hue_range
    centre, half_width = (low + high) / 2, (high - low) / 2
    # angle distance to the centre, going the short way round the colour wheel
    distance = np.abs((np.asarray(hues, dtype=float) - centre + 180) % 360 - 180)
    return np.nan_to_num(np.clip(1 - (distance - half_width) / config.HUE_FALLOFF, 0, 1))


def strength(index, attribute, value):
    """Return one number per image (0..1): how strongly it shows attribute=value."""
    c = config
    col = index  # short name: col["mean_b"] is the mean_b column for all images

    if attribute == "color_grade":
        if value == "teal_orange":   # teal shadows + orange highlights + warmth split
            return (hue_closeness(col["shadow_hue"], c.TEAL_HUE_RANGE)
                    + hue_closeness(col["highlight_hue"], c.ORANGE_HUE_RANGE)
                    + ramp(col["split_tone"], 0, c.TEAL_ORANGE_FULL_SPLIT)) / 3
        if value == "warm":
            return ramp(col["mean_b"], 0, 2 * c.WARM_MIN_B)
        if value == "cool_blue":
            return ramp(col["mean_b"], 0, 3 * c.COOL_MAX_B)
        if value == "desaturated":
            return ramp(col["sat_p90"], 2 * c.DESATURATED_MAX_P90_SAT, 0)
        if value == "neutral":
            return ramp(col["mean_b"].abs(), c.WARM_MIN_B, 0)

    if attribute == "lighting":
        if value == "low_key":
            return ramp(col["mean_brightness"], c.MID_BRIGHTNESS_L, c.LOW_KEY_FULL_L)
        if value == "high_key":
            return ramp(col["mean_brightness"], c.MID_BRIGHTNESS_L, c.HIGH_KEY_FULL_L)
        if value == "normal":
            return ramp((col["mean_brightness"] - c.MID_BRIGHTNESS_L).abs(), 25, 0)
        if value == "silhouette":   # background much brighter than the person
            return ramp(col["background_brightness"] - col["subject_brightness"],
                        0, 2 * c.SILHOUETTE_MIN_DIFF_L)

    if attribute == "shot_scale":
        area = col["person_area_ratio"]
        has_person = (col["person_count"] > 0).to_numpy()
        if value == "close_up":
            return ramp(area, c.MEDIUM_MIN_RATIO, c.CLOSE_UP_FULL_RATIO)
        if value == "medium":       # strongest in the middle of the medium range
            middle = (c.MEDIUM_MIN_RATIO + c.CLOSE_UP_MIN_RATIO) / 2
            return np.minimum(ramp(area, 0, middle), ramp(area, 1, middle))
        if value == "wide":         # smaller person = wider shot
            return ramp(area, c.CLOSE_UP_MIN_RATIO, 0) * has_person
        if value == "no_person":
            return (~has_person).astype(float)

    if attribute == "depth_of_field":
        log_ratio = np.log10(col["sharpness_ratio"] + 1e-6)
        log_threshold = np.log10(c.SHALLOW_MIN_RATIO)
        if value == "shallow":
            return ramp(log_ratio, 0, 2 * log_threshold)
        if value == "deep":
            return ramp(log_ratio, 2 * log_threshold, 0)

    if attribute == "composition":
        if value == "rule_of_thirds":
            return ramp(col["dist_to_thirds"], 2 * c.THIRDS_MAX_DIST, 0)
        if value == "centered":
            return ramp(col["dist_to_center"], 2 * c.CENTERED_MAX_DIST, 0)
        if value == "symmetric":
            return ramp(col["symmetry"], c.SYMMETRY_MIN - 0.4, 1.0)
        if value == "other":        # far from both the centre and the thirds points
            nearest = np.minimum(col["dist_to_thirds"], col["dist_to_center"])
            return ramp(nearest, c.THIRDS_MAX_DIST, 2 * c.THIRDS_MAX_DIST)

    if attribute in ("time_of_day", "mood"):
        return col[f"p_{value}"].to_numpy()   # CLIP's probability for that class

    raise ValueError(f"Unknown attribute/value: {attribute}={value}")


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
def search(attributes, weights=None, text=None, text_weight=1.0,
           top_k=config.DEFAULT_TOP_K, index=None, embeddings=None):
    """
    Rank images for a query. Returns a table (top_k rows) with filename,
    score (0..1), the image's labels and a short "why it matched".
    index/embeddings can be given to search another collection (Phase 6).
    """
    if index is None:
        index, embeddings = load_index()
    weights = weights or {}

    total = np.zeros(len(index))
    weight_sum = 0.0
    parts = []   # (attribute, wanted value, score per image) - for the explanations

    for attribute, value in attributes.items():
        weight = weights.get(attribute, 1.0)
        if value in (None, "any") or weight <= 0:
            continue
        is_match = (index[attribute] == value).to_numpy()
        score = (config.LABEL_MATCH_SHARE * is_match
                 + (1 - config.LABEL_MATCH_SHARE) * strength(index, attribute, value))
        total += weight * score
        weight_sum += weight
        parts.append((attribute, value, score))

    if text and text.strip() and text_weight > 0:
        similarity = embeddings @ text_embedding(text)
        text_score = ramp(similarity, similarity.min(), similarity.max())
        total += text_weight * text_score
        weight_sum += text_weight
        parts.append(("text", text, text_score))

    if weight_sum == 0:
        raise ValueError("Nothing to search for: pick an attribute or type some text, "
                         "and keep at least one weight above 0.")

    final = total / weight_sum
    best = np.argsort(-final, kind="stable")[:top_k]   # highest scores first

    results = index.iloc[best][["filename"] + LABEL_COLUMNS].copy()
    results.insert(1, "score", final[best].round(3))
    results["why"] = [explain(index, i, parts) for i in best]
    return results.reset_index(drop=True)


@functools.lru_cache(maxsize=64)
def text_embedding(text):
    """CLIP vector of a sentence. Remembered, so moving a slider in the app
    doesn't make CLIP encode the same sentence again."""
    from extractors.mood import encode_text   # loads CLIP only when needed
    return encode_text([text])[0]


def explain(index, i, parts):
    """Short 'why it matched' text for image number i."""
    reasons = []
    for attribute, value, score in parts:
        if attribute == "text":
            reasons.append(f'text "{value}" {score[i]:.2f}')
        elif index[attribute].iat[i] == value:
            reasons.append(f"{value} (match {score[i]:.2f})")
        else:
            reasons.append(f"{index[attribute].iat[i]}, wanted {value} (partial {score[i]:.2f})")
    return "; ".join(reasons)


# ---------------------------------------------------------------------------
# Keyword parser: typed text -> attribute values
# ---------------------------------------------------------------------------
def parse_query(text):
    """
    Find known phrases (config.KEYWORDS) in the text.
    Returns (attributes dict, leftover text). The leftover words that are not
    keywords or filler (e.g. "street") can be used as a CLIP free-text query.

    Example: "dark moody close-up teal orange street"
      -> ({"lighting": "low_key", "mood": "moody", "shot_scale": "close_up",
           "color_grade": "teal_orange"}, "street")
    """
    remaining = text.lower()
    attributes = {}
    for phrase in sorted(config.KEYWORDS, key=len, reverse=True):   # longest first
        pattern = r"(?<![\w-])" + re.escape(phrase) + r"(?![\w-])"   # whole words only
        if re.search(pattern, remaining):
            attribute, value = config.KEYWORDS[phrase]
            attributes.setdefault(attribute, value)   # first match per attribute wins
            remaining = re.sub(pattern, " ", remaining)
    leftover = [w for w in re.findall(r"[a-z]+", remaining) if w not in config.STOPWORDS]
    return attributes, " ".join(leftover)


# ---------------------------------------------------------------------------
# Picture of the results (used here and in evaluate.py)
# ---------------------------------------------------------------------------
def save_result_grid(results, out_path, title, images_dir=config.IMAGES_DIR, columns=4):
    """Save a grid of the result thumbnails with rank, score and labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rows = (len(results) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(3.6 * columns, 3.9 * rows + 0.6))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, (rank, r) in zip(np.atleast_1d(axes).flat, results.iterrows()):
        ax.imshow(Image.open(images_dir / r["filename"]).convert("RGB"))
        ax.set_title(f"#{rank + 1}  score {r['score']:.2f}", fontsize=10)
        ax.text(0, -0.02, f"{r['color_grade']} | {r['lighting']} | {r['shot_scale']}\n"
                          f"{r['depth_of_field']} | {r['composition']}\n"
                          f"{r['time_of_day']} | {r['mood']}",
                transform=ax.transAxes, fontsize=8, va="top")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=80)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Search images by shot specification")
    parser.add_argument("query", help='e.g. "dark moody close-up teal orange"')
    parser.add_argument("--top", type=int, default=10, help="how many results")
    parser.add_argument("--grid", help="also save a picture of the results here")
    args = parser.parse_args()

    attributes, leftover = parse_query(args.query)
    print(f"Understood: {attributes}")
    print(f"Free text sent to CLIP: {leftover!r}" if leftover else "No free text left over")

    results = search(attributes, text=leftover or None, top_k=args.top)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200)
    print(results[["filename", "score"] + LABEL_COLUMNS].to_string())
    print("\nWhy the top 3 matched:")
    for _, r in results.head(3).iterrows():
        print(f"  {r['filename']}: {r['why']}")

    if args.grid:
        save_result_grid(results, args.grid, f'Query: "{args.query}"')
        print(f"\nSaved {args.grid}")


if __name__ == "__main__":
    main()
