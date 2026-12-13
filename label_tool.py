"""
label_tool.py - Phase 6: a page for a HUMAN to hand-label images.

The labels you give here are the "ground truth" used by evaluate.py to measure
how often CineMatch's extractors are right. So:
  - the page never shows CineMatch's own labels (so you're not influenced)
  - images come in a fixed random order, so the first ~200 you label are a
    fair random sample of the collection
  - the 150 images used to tune the thresholds (Phase 2) are left out
  - choose "unsure" when you really can't decide; those are not scored

Every "Save & next" writes data/labels.csv immediately, so you can stop at any
time and continue later from where you left off.

Run:  streamlit run label_tool.py
"""

from datetime import datetime

import pandas as pd
import streamlit as st

import config

# labelled_by = "human" for labels made in this tool (AI-made labels are marked differently)
LABEL_COLUMNS = ["filename"] + config.HAND_LABEL_ATTRIBUTES + ["labelled_at", "labelled_by"]

# What each label means - shown next to the buttons so labelling stays consistent
DEFINITIONS = {
    "lighting": {
        "low_key": "mostly dark; deep shadows fill much of the frame",
        "high_key": "bright overall; light tones, few or very soft shadows",
        "silhouette": "the subject is a dark shape against a much brighter background",
        "normal": "none of the above",
    },
    "shot_scale": {
        "close_up": "head and shoulders of a person, or tighter",
        "medium": "a person from about the waist (or knees) up",
        "wide": "a person's whole body, small in a larger scene",
        "no_person": "no person visible",
    },
    "depth_of_field": {
        "shallow": "subject sharp, background clearly blurred",
        "deep": "background about as sharp as the subject",
    },
    "composition": {
        "rule_of_thirds": "main subject near one of the 4 'thirds' crossing points",
        "centered": "main subject in the middle of the frame",
        "symmetric": "left and right halves mirror each other",
        "other": "none of the above",
    },
}
NAMES = {"lighting": "Lighting", "shot_scale": "Shot scale",
         "depth_of_field": "Depth of field", "composition": "Composition"}

st.set_page_config(page_title="CineMatch labelling", page_icon="🏷️", layout="wide")


@st.cache_data
def image_order():
    """All images except the tuning set, in a fixed random order."""
    tuning = set(pd.read_csv(config.TUNING_SET_CSV)["filename"])
    names = sorted(p.name for p in config.IMAGES_DIR.glob("*.jpg") if p.name not in tuning)
    return pd.Series(names).sample(frac=1, random_state=config.RANDOM_SEED).tolist()


def load_labels():
    if config.LABELS_CSV.exists():
        return pd.read_csv(config.LABELS_CSV)
    return pd.DataFrame(columns=LABEL_COLUMNS)


def save_label(filename, choices):
    """Write (or overwrite) the labels of one image in labels.csv."""
    labels = load_labels()
    labels = labels[labels["filename"] != filename]
    row = {"filename": filename, **choices,
           "labelled_at": datetime.now().isoformat(timespec="seconds"), "labelled_by": "human"}
    labels = pd.concat([labels, pd.DataFrame([row])], ignore_index=True)
    labels.to_csv(config.LABELS_CSV, index=False)


def go(step):
    """Button callback: move forward/back in the image order."""
    st.session_state["position"] = max(0, st.session_state["position"] + step)


def main():
    order = image_order()
    labels = load_labels()
    done = set(labels["filename"])

    # Start at the first image that has no labels yet
    if "position" not in st.session_state:
        st.session_state["position"] = next((i for i, f in enumerate(order) if f not in done), 0)
    position = min(st.session_state["position"], len(order) - 1)
    filename = order[position]
    existing = labels[labels["filename"] == filename]
    existing = existing.iloc[0].to_dict() if len(existing) else {}

    st.title("🏷️ CineMatch — hand labelling")
    st.progress(min(len(done) / config.LABEL_TARGET, 1.0),
                text=f"{len(done)} / {config.LABEL_TARGET} images labelled")

    left, right = st.columns([3, 2])
    with left:
        st.image(str(config.IMAGES_DIR / filename), width="stretch")
        st.caption(f"Image {position + 1} of {len(order)} · {filename}"
                   + (" · ✅ already labelled" if existing else ""))

    with right:
        choices = {}
        for attribute in config.HAND_LABEL_ATTRIBUTES:
            options = list(DEFINITIONS[attribute]) + ["unsure"]
            previous = existing.get(attribute)
            choices[attribute] = st.radio(
                NAMES[attribute], options,
                index=options.index(previous) if previous in options else None,
                format_func=lambda o: o.replace("_", " "),
                horizontal=True, key=f"{attribute}_{filename}")
            with st.expander(f"What do the {NAMES[attribute].lower()} labels mean?"):
                for label, meaning in DEFINITIONS[attribute].items():
                    st.markdown(f"- **{label.replace('_', ' ')}**: {meaning}")

        all_chosen = all(v is not None for v in choices.values())
        back, save = st.columns(2)
        back.button("◀ Previous", on_click=go, args=(-1,), disabled=position == 0, width="stretch")
        if save.button("Save & next ▶", type="primary", disabled=not all_chosen, width="stretch"):
            save_label(filename, choices)
            go(+1)
            st.rerun()
        if not all_chosen:
            st.caption("Choose one option for each of the four attributes to save.")

    if len(done) >= config.LABEL_TARGET:
        st.success(f"🎉 {len(done)} images labelled - enough for evaluation. "
                   "You can keep going for more, or stop here.")


main()
