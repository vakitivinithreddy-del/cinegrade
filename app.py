"""
app.py - Phase 5: the CineMatch search interface (Streamlit).

Sidebar  : describe the shot in words and/or pick a value + weight for each
           attribute, choose how many results to show.
Main area: grid of the best-matching images with their score, labels and
           "why it matched".

Streamlit re-runs this whole script every time you change a widget, so the
results update instantly. The slow parts (loading the index and CLIP) are
done once and cached.

Run:  streamlit run app.py      (then open the link it prints, usually http://localhost:8501)
"""

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import config
from search import load_index, parse_query, search, text_embedding

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")

ATTRIBUTE_NAMES = {
    "color_grade": "Colour grade", "lighting": "Lighting", "shot_scale": "Shot scale",
    "depth_of_field": "Depth of field", "composition": "Composition",
    "time_of_day": "Time of day", "mood": "Mood",
}
EXAMPLE_QUERIES = [
    "golden hour silhouette",
    "dark moody close-up teal orange",
    "symmetrical black and white",
    "bright airy shallow depth of field portrait",
]
GRID_COLUMNS = 4
THUMB_SIZE = 400   # every result is shown inside a 400 x 400 box


@st.cache_resource(show_spinner="Loading the image index and CLIP (first time only, ~15 s)...")
def warm_up():
    """Load the index and CLIP once, so the first search is already fast."""
    index, _ = load_index()
    text_embedding("a photo")   # forces CLIP to load now
    credits = pd.read_csv(config.IMAGES_METADATA_CSV).set_index("filename")["photographer"]
    return len(index), credits.to_dict()


@st.cache_data(max_entries=500, show_spinner=False)
def thumbnail(filename):
    """
    The WHOLE image (nothing cropped - composition matters!) centred in a fixed
    square, so tall and wide photos line up in the grid. The padding is
    transparent, so it blends with both light and dark themes.
    """
    image = Image.open(config.IMAGES_DIR / filename).convert("RGBA")
    return ImageOps.pad(image, (THUMB_SIZE, THUMB_SIZE), color=(0, 0, 0, 0))


def nice(label):
    """'low_key' -> 'low key' (for display)."""
    return label.replace("_", " ")


def use_example(text):
    """Button callback: put an example query in the text box, clear the dropdowns
    (but keep the number of results the user typed)."""
    top_k = st.session_state.get("top_k", config.DEFAULT_TOP_K)
    reset()
    st.session_state["text"] = text
    st.session_state["top_k"] = top_k


def reset():
    """Button callback: back to an empty query."""
    st.session_state["text"] = ""
    for attribute in config.ATTRIBUTE_LABELS:
        st.session_state[f"value_{attribute}"] = "any"
        st.session_state[f"weight_{attribute}"] = 1.0
    st.session_state["top_k"] = config.DEFAULT_TOP_K


def set_defaults():
    """
    Give every sidebar widget its starting value ONCE, in st.session_state.
    (The widgets themselves get no default, because Streamlit warns if a
    value comes both from the widget and from session_state, e.g. via Reset.)
    """
    if "text" not in st.session_state:
        reset()


def sidebar():
    """Draw the sidebar and return everything the user chose."""
    with st.sidebar:
        st.header("🎥 Shot specification")
        text = st.text_input("Describe the shot", key="text",
                             placeholder="e.g. dark moody close-up teal orange")
        use_keywords = st.toggle(
            "Understand keywords in my text", value=True,
            help="Words like 'dark', 'close-up', 'teal orange' set the attributes below. "
                 "Other words (e.g. 'street') are matched by CLIP as free text.")
        text_weight = st.slider("Weight of free text", 0.0, 1.0, 1.0, 0.1)

        st.subheader("Attributes")
        st.caption("Pick a value and how much it matters (0 = ignore, 1 = very important).")
        chosen, weights = {}, {}
        for attribute, labels in config.ATTRIBUTE_LABELS.items():
            value = st.selectbox(ATTRIBUTE_NAMES[attribute], ["any"] + labels,
                                 format_func=nice, key=f"value_{attribute}")
            weights[attribute] = st.slider(
                f"{ATTRIBUTE_NAMES[attribute]} weight", 0.0, 1.0, step=0.1,
                key=f"weight_{attribute}", disabled=(value == "any"),
                label_visibility="collapsed")
            chosen[attribute] = value

        top_k = st.number_input(f"Number of results (1 – {config.MAX_TOP_K})",
                                min_value=1, max_value=config.MAX_TOP_K, step=1, key="top_k",
                                help=f"Type a number between 1 and {config.MAX_TOP_K}.")
        st.button("Reset query", on_click=reset, width="stretch")
    return text, use_keywords, text_weight, chosen, weights, top_k


def build_query(text, use_keywords, chosen):
    """
    Combine the typed text and the dropdowns into one query.
    A dropdown that is set always wins over a keyword found in the text.
    """
    attributes = {a: v for a, v in chosen.items() if v != "any"}
    free_text = text.strip()
    if use_keywords and free_text:
        parsed, free_text = parse_query(free_text)
        for attribute, value in parsed.items():
            attributes.setdefault(attribute, value)
    return attributes, free_text


def show_query_summary(attributes, weights, free_text, text_weight):
    """One line saying what the system is searching for."""
    parts = [f"**{ATTRIBUTE_NAMES[a]}** = {nice(v)}"
             + (f" (weight {weights[a]:.1f})" if weights[a] != 1.0 else "")
             for a, v in attributes.items()]
    if free_text:
        parts.append(f'**free text** "{free_text}"'
                     + (f" (weight {text_weight:.1f})" if text_weight != 1.0 else ""))
    st.markdown("Searching for: " + "  ·  ".join(parts))


def show_results(results, attributes, credits):
    """Grid of result images with score, labels and explanation."""
    for start in range(0, len(results), GRID_COLUMNS):
        columns = st.columns(GRID_COLUMNS)
        for column, (rank, row) in zip(columns, results.iloc[start:start + GRID_COLUMNS].iterrows()):
            with column:
                st.image(thumbnail(row["filename"]), width="stretch")
                st.markdown(f"**#{rank + 1}** · score **{row['score']:.2f}**")
                # every label; the ones the query asked for get ✅ (match) or ❌ (miss)
                labels = []
                for attribute in config.ATTRIBUTE_LABELS:
                    label = nice(row[attribute])
                    if attribute in attributes:
                        mark = "✅" if row[attribute] == attributes[attribute] else "❌"
                        labels.append(f"{mark} **{label}**")
                    else:
                        labels.append(label)
                st.caption(" · ".join(labels))
                with st.expander("Why it matched"):
                    for reason in row["why"].split("; "):
                        st.write("•", reason.replace("_", " "))
                    st.caption(f"Photo: {credits.get(row['filename'], 'unknown')} / Unsplash")


def main():
    n_images, credits = warm_up()
    set_defaults()

    st.title("🎬 CineMatch — Query by Shot Specification")
    st.caption(f"Find photos by **how they are shot** (colour grade, lighting, shot scale, "
               f"depth of field, composition, time of day, mood), not by what is in them. "
               f"Searching {n_images} images.")

    st.write("Try an example:")
    for column, example in zip(st.columns(len(EXAMPLE_QUERIES)), EXAMPLE_QUERIES):
        column.button(example, on_click=use_example, args=(example,), width="stretch")

    text, use_keywords, text_weight, chosen, weights, top_k = sidebar()
    attributes, free_text = build_query(text, use_keywords, chosen)

    if not attributes and not free_text:
        st.info("👈 Describe a shot in the sidebar, pick some attributes, or click an example above.")
        return

    show_query_summary(attributes, weights, free_text, text_weight)
    try:
        results = search(attributes, weights=weights, text=free_text or None,
                         text_weight=text_weight, top_k=top_k)
    except ValueError as error:   # e.g. every weight set to 0
        st.warning(str(error))
        return
    st.divider()
    show_results(results, attributes, credits)

    with st.expander("How is the score calculated?"):
        st.markdown(
            f"- Each attribute you ask for gives a score from 0 to 1: "
            f"**{config.LABEL_MATCH_SHARE:.1f}** if the image's label matches, plus up to "
            f"**{1 - config.LABEL_MATCH_SHARE:.1f}** for how *strongly* it shows that look "
            f"(e.g. how dark for 'low key'). Near-misses still get partial credit.\n"
            f"- Free text is compared with each image by CLIP and rescaled to 0..1.\n"
            f"- The final score is the weighted average of these, so it is always between 0 and 1.")


main()
