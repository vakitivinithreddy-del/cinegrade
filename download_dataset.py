"""
download_dataset.py - Phase 1: get ~1500 photos from the Unsplash Lite dataset.

What it does, step by step:
  1. Downloads the Unsplash Lite zip (~320 MB). It contains TSV files that
     LIST 25,000 photos (URLs + metadata) - not the photos themselves.
  2. Extracts only photos.tsv000 (the list of photo URLs) and deletes the zip.
  3. Shuffles that list with a fixed random seed and picks NUM_IMAGES photos:
     PEOPLE_FRACTION of them are photos whose AI caption mentions a person
     (e.g. "a woman standing on a beach"), the rest are any other photos.
  4. Downloads each photo already resized to IMAGE_WIDTH px wide (Unsplash's
     image server resizes for us via the ?w=640 URL parameter) into data/images/.
  5. Saves data/images_metadata.csv (filename, photographer, Unsplash page)
     so we can credit the photographers.

Safe to run again: anything already downloaded is skipped.

Run:  python download_dataset.py
"""

import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

import config


def download_zip():
    """Step 1: download the Unsplash Lite zip file with a progress bar."""
    print(f"Downloading Unsplash Lite dataset from {config.UNSPLASH_LITE_URL}")
    response = requests.get(config.UNSPLASH_LITE_URL, stream=True, timeout=60)
    response.raise_for_status()
    total_bytes = int(response.headers.get("content-length", 0))

    with open(config.UNSPLASH_ZIP, "wb") as f, tqdm(
        total=total_bytes, unit="B", unit_scale=True, desc="zip"
    ) as bar:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
            bar.update(len(chunk))


def extract_photos_tsv():
    """Step 2: pull only photos.tsv000 out of the zip, then delete the zip."""
    with zipfile.ZipFile(config.UNSPLASH_ZIP) as zf:
        # The file may sit inside a sub-folder of the zip, so search by name.
        tsv_name = next(n for n in zf.namelist() if n.endswith("photos.tsv000"))
        with zf.open(tsv_name) as src, open(config.UNSPLASH_PHOTOS_TSV, "wb") as dst:
            dst.write(src.read())
    config.UNSPLASH_ZIP.unlink()  # we don't need the other 300 MB
    print(f"Extracted {config.UNSPLASH_PHOTOS_TSV}")


def download_one_photo(row):
    """
    Step 4 (for one photo): download it resized and check it opens.
    Returns True if the image is on disk and valid, False otherwise.
    """
    out_path = config.IMAGES_DIR / f"{row['photo_id']}.jpg"
    if out_path.exists():
        return True  # already downloaded on a previous run

    # Unsplash's image CDN resizes on the server: w = width, q = jpeg quality
    url = f"{row['photo_image_url']}?w={config.IMAGE_WIDTH}&q=80&fm=jpg&fit=max"
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        out_path.write_bytes(response.content)
        with Image.open(out_path) as img:
            img.verify()  # raises an error if the file is broken
        return True
    except Exception as error:
        print(f"  failed {row['photo_id']}: {error}")
        out_path.unlink(missing_ok=True)
        return False


def download_group(rows, how_many, pool, name):
    """
    Download photos from `rows` (in order) until `how_many` succeed.
    If some fail, the next photos in the list are used instead.
    Returns the rows that downloaded successfully.
    """
    kept = []        # rows that downloaded successfully
    next_index = 0   # position in the list
    while len(kept) < how_many and next_index < len(rows):
        batch = rows[next_index : next_index + how_many - len(kept)]
        next_index += len(batch)
        results = list(tqdm(pool.map(download_one_photo, batch),
                            total=len(batch), desc=name))
        kept += [row for row, ok in zip(batch, results) if ok]
    return kept


def main():
    config.UNSPLASH_DIR.mkdir(parents=True, exist_ok=True)
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # Steps 1 + 2 (skipped if we already have the TSV)
    if not config.UNSPLASH_PHOTOS_TSV.exists():
        if not config.UNSPLASH_ZIP.exists():
            download_zip()
        extract_photos_tsv()

    # Step 3: read the photo list and shuffle it with a fixed seed
    photos = pd.read_csv(config.UNSPLASH_PHOTOS_TSV, sep="\t")
    print(f"Photo list has {len(photos)} photos")
    photos = photos.sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)

    # Split into "people" photos and "other" photos using the AI caption.
    # \b means "whole word", so "man" matches "a man" but not "mantle".
    word_pattern = r"\b(?:" + "|".join(config.PEOPLE_CAPTION_WORDS) + r")\b"
    captions = photos["ai_description"].fillna("").str.lower()
    has_person = captions.str.contains(word_pattern)
    people_rows = photos[has_person].to_dict("records")
    other_rows = photos[~has_person].to_dict("records")
    num_people = round(config.NUM_IMAGES * config.PEOPLE_FRACTION)
    num_other = config.NUM_IMAGES - num_people
    print(f"Picking {num_people} people photos (of {len(people_rows)}) "
          f"and {num_other} other photos (of {len(other_rows)})")

    # Step 4: download both groups, 8 photos at a time in parallel
    with ThreadPoolExecutor(max_workers=config.DOWNLOAD_WORKERS) as pool:
        people_kept = download_group(people_rows, num_people, pool, "people photos")
        other_kept = download_group(other_rows, num_other, pool, "other photos")
    kept = people_kept + other_kept

    # Step 5: save who took each photo (for credit / attribution)
    metadata = pd.DataFrame({
        "filename": [f"{r['photo_id']}.jpg" for r in kept],
        "photographer": [f"{r['photographer_first_name']} {r['photographer_last_name']}".replace(" nan", "")
                         for r in kept],
        "unsplash_page": [r["photo_url"] for r in kept],
        "caption_mentions_person": [True] * len(people_kept) + [False] * len(other_kept),
        "ai_caption": [r["ai_description"] for r in kept],
    })
    metadata.to_csv(config.IMAGES_METADATA_CSV, index=False)

    print(f"\nDone. {len(kept)} images in {config.IMAGES_DIR}")
    print(f"Metadata saved to {config.IMAGES_METADATA_CSV}")


if __name__ == "__main__":
    main()
