"""
evaluate.py - Phase 6: measure how well CineMatch works, against baselines.

Metrics (for a ranked list of results):
  Precision@10 = how many of the top 10 results are correct, divided by 10.
  AP (average precision) = average of the precision measured at every rank
       where a correct image appears. 1.0 = all correct images ranked first.
       mAP = mean AP over several queries.

EXPERIMENT A - colour grade (synthetic graded set, 1000 images, truth known)
  Query "find <grade>" with three methods:
    CineMatch        : attribute query color_grade=<label>
    Colour histogram : query by example - an HSV colour histogram of a
                       reference image, ranked by chi-square distance.
                       Every image of the grade is used as the reference once
                       and the results are averaged.
    CLIP text only   : a sentence such as "a teal and orange color graded photo"
  Correct = any image with the same grade (on any content).
  Also: confusion matrix of CineMatch's colour-grade labels.

EXPERIMENT B - lighting / shot scale / depth of field / composition
  Ground truth = data/labels.csv (see results/labelling_notes.md for who made it).
  1. Accuracy of each extractor (+ balanced accuracy, majority-class baseline,
     confusion matrix). "unsure" labels are skipped.
  2. 20 multi-attribute queries (e.g. low_key + shallow), picked at random from
     all combinations that have >= 5 correct images. Search only inside the 200
     labelled images. CineMatch vs CLIP text only (+ expected random order).

All outputs go to results/ (CSV tables, PNG charts, JPG example grids).

Run:  python evaluate.py
"""

import itertools

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import config
from extractors.common import load_image
from search import search, text_embedding

K = config.EVAL_K
OUT = config.RESULTS_DIR
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"    # text and grid colours for charts
GOOD, BAD = "#0ca30c", "#d03b3b"                       # correct / wrong borders in grids


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def precision_at_k(is_relevant, k=K):
    """is_relevant: True/False for every result, in ranked order."""
    return float(np.mean(is_relevant[:k]))


def average_precision(is_relevant):
    """Mean of the precision at each rank where a relevant image appears."""
    is_relevant = np.asarray(is_relevant, dtype=bool)
    if not is_relevant.any():
        return 0.0
    hits_so_far = np.cumsum(is_relevant)
    ranks = np.arange(1, len(is_relevant) + 1)
    return float((hits_so_far[is_relevant] / ranks[is_relevant]).mean())


def score(method, query, ranked_filenames, relevant):
    is_relevant = [f in relevant for f in ranked_filenames]
    return {"method": method, "query": query,
            f"P@{K}": precision_at_k(is_relevant), "AP": average_precision(is_relevant)}


# ---------------------------------------------------------------------------
# The three ranking methods
# ---------------------------------------------------------------------------
def cinematch_ranking(attributes, index, embeddings):
    return search(attributes, top_k=len(index), index=index, embeddings=embeddings)["filename"].tolist()


def clip_text_ranking(sentence, index, embeddings):
    similarity = embeddings @ text_embedding(sentence)
    return index["filename"].iloc[np.argsort(-similarity, kind="stable")].tolist()


def hsv_histogram(image_path):
    """Normalised 3-D HSV colour histogram (16 x 4 x 4 = 256 numbers, summing to 1)."""
    hsv = cv2.cvtColor(load_image(image_path), cv2.COLOR_BGR2HSV)
    h_bins, s_bins, v_bins = config.HIST_BINS
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [h_bins, s_bins, v_bins],
                        [0, 180, 0, 256, 0, 256]).flatten()
    return hist / hist.sum()


def chi_square_distances(query_hist, all_hists):
    """Chi-square distance sum((a - b)^2 / (a + b)) from one histogram to all others."""
    return ((all_hists - query_hist) ** 2 / (all_hists + query_hist + 1e-10)).sum(axis=1)


# ---------------------------------------------------------------------------
# Charts and pictures
# ---------------------------------------------------------------------------
def style_axes(ax):
    """Recessive grid and axes: light horizontal grid, no box."""
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)


def grouped_bars(table, methods, metric, title, out_path, ylabel):
    """Bar chart: one group per row of `table`, one bar per method."""
    groups = table.index.tolist()
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(1.4 * len(groups) + 2, 4.2))
    for i, method in enumerate(methods):
        x = np.arange(len(groups)) + (i - (len(methods) - 1) / 2) * width
        ax.bar(x, table[method], width * 0.92, color=config.METHOD_COLORS[method], label=method)
    # label only the last group (the mean) with its values
    for i, method in enumerate(methods):
        x = len(groups) - 1 + (i - (len(methods) - 1) / 2) * width
        ax.text(x, table[method].iloc[-1] + 0.02, f"{table[method].iloc[-1]:.2f}",
                ha="center", fontsize=8, color=INK)
    ax.set_xticks(np.arange(len(groups)), [g.replace("_", " ") for g in groups], color=INK)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, ncol=len(methods), loc="upper left", bbox_to_anchor=(0, -0.12))
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def confusion_heatmap(confusion, ax, title):
    """Counts in a grid: rows = true label, columns = CineMatch's label (one-hue blue)."""
    ax.imshow(confusion.values, cmap="Blues")
    for (r, c), value in np.ndenumerate(confusion.values):
        ax.text(c, r, str(value), ha="center", va="center", fontsize=9,
                color="white" if value > confusion.values.max() * 0.6 else INK)
    ax.set_xticks(range(confusion.shape[1]), [c.replace("_", " ") for c in confusion.columns],
                  rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(confusion.shape[0]), [r.replace("_", " ") for r in confusion.index], fontsize=8)
    ax.set_xlabel("CineMatch label", color=MUTED)
    ax.set_ylabel("true label", color=MUTED)
    ax.set_title(title, loc="left", fontsize=11, color=INK)


def comparison_grid(rankings, relevant, images_dir, title, out_path, n=8):
    """One row per method: its top-n images, green border = correct, red = wrong."""
    fig, axes = plt.subplots(len(rankings), n, figsize=(2.1 * n, 2.4 * len(rankings) + 0.7))
    for row, (method, ranked) in enumerate(rankings.items()):
        for col in range(n):
            ax = axes[row, col]
            image = Image.open(images_dir / ranked[col]).convert("RGB")
            image.thumbnail((300, 300))
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            correct = ranked[col] in relevant
            for spine in ax.spines.values():
                spine.set_edgecolor(GOOD if correct else BAD)
                spine.set_linewidth(4)
            ax.set_title(f"#{col + 1} " + ("✓ correct" if correct else "✗ wrong"), fontsize=8,
                         color=INK)
        axes[row, 0].set_ylabel(method, fontsize=11, color=INK)
    fig.suptitle(title, fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Experiment A
# ---------------------------------------------------------------------------
def experiment_a():
    print("\n=== Experiment A: colour grade on the synthetic graded set ===")
    truth = pd.read_csv(config.GRADED_GROUND_TRUTH_CSV)
    index = pd.read_csv(config.GRADED_INDEX_CSV)
    embeddings = np.load(config.GRADED_EMBEDDINGS_NPY)
    grade_of = dict(zip(truth["filename"], truth["grade"]))
    names = index["filename"].tolist()
    grades = list(config.GRADE_TO_LABEL)

    rows, examples = [], {}
    for grade, label in config.GRADE_TO_LABEL.items():
        relevant = {f for f, g in grade_of.items() if g == grade}
        ranked = cinematch_ranking({"color_grade": label}, index, embeddings)
        rows.append(score("CineMatch", grade, ranked, relevant))
        examples.setdefault(grade, {})["CineMatch"] = ranked
        ranked = clip_text_ranking(config.GRADE_TEXT_PROMPTS[grade], index, embeddings)
        rows.append(score("CLIP text only", grade, ranked, relevant))
        examples[grade]["CLIP text only"] = ranked

    # Colour histogram baseline: every graded image is used once as the reference
    histograms = np.stack([hsv_histogram(config.GRADED_DIR / n) for n in tqdm(names, desc="histograms")])
    for grade in grades:
        p10, ap = [], []
        for q in [i for i, n in enumerate(names) if grade_of[n] == grade]:
            distances = chi_square_distances(histograms[q], histograms)
            distances[q] = np.inf                         # never return the query itself
            order = np.argsort(distances, kind="stable")[:-1]
            is_relevant = [grade_of[names[j]] == grade for j in order]
            p10.append(precision_at_k(is_relevant))
            ap.append(average_precision(is_relevant))
            if grade not in examples or "Colour histogram" not in examples[grade]:
                examples[grade]["Colour histogram"] = [names[j] for j in order]  # first reference
        rows.append({"method": "Colour histogram", "query": grade,
                     f"P@{K}": float(np.mean(p10)), "AP": float(np.mean(ap))})

    results = pd.DataFrame(rows)
    results.to_csv(OUT / "expA_results.csv", index=False)

    methods = ["CineMatch", "Colour histogram", "CLIP text only"]
    summaries = {}
    for metric in [f"P@{K}", "AP"]:
        table = results.pivot(index="query", columns="method", values=metric).loc[grades, methods]
        table.loc["mean (4 grades, no neutral)"] = table.drop("neutral").mean()
        table.loc["mean (all 5)"] = table.loc[grades].mean()
        summaries[metric] = table
    summary = pd.concat(summaries, axis=1).round(3)
    summary.to_csv(OUT / "expA_summary.csv")
    print(summary.to_string())

    plot = summaries["AP"].drop("mean (all 5)").rename(index={"mean (4 grades, no neutral)": "mean (no neutral)"})
    grouped_bars(plot, methods, "AP", "Experiment A - finding images by colour grade (mAP, higher is better)",
                 OUT / "expA_map.png", "average precision")
    plot = summaries[f"P@{K}"].drop("mean (all 5)").rename(index={"mean (4 grades, no neutral)": "mean (no neutral)"})
    grouped_bars(plot, methods, f"P@{K}", f"Experiment A - precision of the top {K} results",
                 OUT / "expA_p10.png", f"precision@{K}")

    # How often CineMatch's colour-grade label equals the applied grade
    predicted = index.set_index("filename")["color_grade"]
    expected = truth.set_index("filename")["expected_label"]
    labels = list(config.GRADE_TO_LABEL.values())
    confusion = pd.crosstab(expected, predicted.loc[expected.index]).reindex(
        index=labels, columns=config.COLOR_GRADE_LABELS, fill_value=0)
    confusion.to_csv(OUT / "expA_confusion.csv")
    accuracy = float((predicted.loc[expected.index] == expected).mean())
    print(f"\nCineMatch colour-grade label accuracy on the graded set: {accuracy:.3f} "
          f"(4 graded looks only: "
          f"{(predicted.loc[expected.index] == expected)[expected != 'neutral'].mean():.3f})")
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    confusion_heatmap(confusion, ax, f"Colour grade labels (accuracy {accuracy:.2f})")
    fig.tight_layout()
    fig.savefig(OUT / "expA_confusion.png", dpi=150)
    plt.close(fig)

    gt_tealorange = {f for f, g in grade_of.items() if g == "teal_orange"}
    comparison_grid({m: examples["teal_orange"][m] for m in methods}, gt_tealorange, config.GRADED_DIR,
                    'Experiment A - query "teal & orange grade": top 8 per method '
                    "(histogram row uses one reference image)", OUT / "expA_example_teal_orange.jpg")
    return summary, accuracy


# ---------------------------------------------------------------------------
# Experiment B
# ---------------------------------------------------------------------------
def pick_queries(truth):
    """All 2- and 3-attribute combinations with >= EXPB_MIN_RELEVANT correct images; 20 at random."""
    candidates = []
    for size in (2, 3):
        for attributes in itertools.combinations(config.HAND_LABEL_ATTRIBUTES, size):
            for values in itertools.product(*(config.QUERY_VALUES[a] for a in attributes)):
                query = dict(zip(attributes, values))
                matches = np.all([truth[a] == v for a, v in query.items()], axis=0)
                if matches.sum() >= config.EXPB_MIN_RELEVANT:
                    candidates.append(query)
    rng = np.random.default_rng(config.RANDOM_SEED)
    chosen = rng.choice(len(candidates), size=min(config.EXPB_NUM_QUERIES, len(candidates)), replace=False)
    print(f"{len(candidates)} possible queries have >= {config.EXPB_MIN_RELEVANT} correct images; "
          f"testing {len(chosen)} picked at random")
    return [candidates[i] for i in sorted(chosen)]


def query_name(query):
    return " + ".join(v.replace("_", " ") for v in query.values())


def experiment_b():
    print("\n=== Experiment B: labelled set (lighting, shot scale, depth of field, composition) ===")
    labels = pd.read_csv(config.LABELS_CSV)
    print(f"Ground truth: {len(labels)} images, labelled_by = {labels['labelled_by'].value_counts().to_dict()}")
    index = pd.read_csv(config.INDEX_CSV)
    embeddings = np.load(config.EMBEDDINGS_NPY)
    row_of = {f: i for i, f in enumerate(index["filename"])}
    rows = [row_of[f] for f in labels["filename"]]
    sub_index = index.iloc[rows].reset_index(drop=True)      # same order as labels
    sub_embeddings = embeddings[rows]
    truth = labels.reset_index(drop=True)

    # --- 1. accuracy of each extractor ---
    accuracy_rows = []
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))
    for ax, attribute in zip(axes, config.HAND_LABEL_ATTRIBUTES):
        keep = truth[attribute] != "unsure"
        true, pred = truth.loc[keep, attribute], sub_index.loc[keep, attribute]
        classes = config.ATTRIBUTE_LABELS[attribute]
        confusion = pd.crosstab(true, pred).reindex(index=classes, columns=classes, fill_value=0)
        confusion.to_csv(OUT / f"expB_confusion_{attribute}.csv")
        recalls = [(pred[true == c] == c).mean() for c in classes if (true == c).any()]
        majority = true.value_counts()
        accuracy_rows.append({
            "attribute": attribute, "images_scored": int(keep.sum()),
            "accuracy": float((true == pred).mean()),
            "balanced_accuracy": float(np.mean(recalls)),
            "majority_baseline": float(majority.iloc[0] / keep.sum()),
            "majority_class": majority.index[0]})
        confusion_heatmap(confusion, ax, f"{attribute.replace('_', ' ')} "
                                         f"(accuracy {accuracy_rows[-1]['accuracy']:.2f})")
    fig.tight_layout()
    fig.savefig(OUT / "expB_confusion.png", dpi=130)
    plt.close(fig)
    accuracy = pd.DataFrame(accuracy_rows).round(3)
    accuracy.to_csv(OUT / "expB_accuracy.csv", index=False)
    print(accuracy.to_string(index=False))

    # --- 2. multi-attribute queries ---
    query_rows, examples = [], []
    for query in pick_queries(truth):
        usable = np.all([truth[a] != "unsure" for a in query], axis=0)   # relevance can be judged
        pool_index = sub_index[usable].reset_index(drop=True)
        pool_embeddings = sub_embeddings[usable]
        pool_truth = truth[usable].reset_index(drop=True)
        relevant = set(pool_truth.loc[np.all([pool_truth[a] == v for a, v in query.items()], axis=0),
                                      "filename"])
        sentence = "a photo with " + ", ".join(config.CLIP_QUERY_PHRASES[a][v] for a, v in query.items())
        name = query_name(query)
        cm = cinematch_ranking(query, pool_index, pool_embeddings)
        clip = clip_text_ranking(sentence, pool_index, pool_embeddings)
        base = {"query": name, "relevant": len(relevant), "pool": len(pool_index)}
        query_rows.append({**base, **score("CineMatch", name, cm, relevant)})
        query_rows.append({**base, **score("CLIP text only", name, clip, relevant)})
        chance = len(relevant) / len(pool_index)     # expected P@10 and AP of a random order
        query_rows.append({**base, "method": "Random order", f"P@{K}": chance, "AP": chance})
        examples.append((name, {"CineMatch": cm, "CLIP text only": clip}, relevant, sentence))

    queries = pd.DataFrame(query_rows)
    queries.to_csv(OUT / "expB_queries.csv", index=False)
    methods = ["CineMatch", "CLIP text only", "Random order"]
    summary = queries.groupby("method")[[f"P@{K}", "AP"]].mean().loc[methods].round(3)
    summary.to_csv(OUT / "expB_query_summary.csv")
    print("\nMean over the queries:\n" + summary.to_string())
    wins = (queries[queries.method == "CineMatch"][f"P@{K}"].values
            > queries[queries.method == "CLIP text only"][f"P@{K}"].values).sum()
    ties = (queries[queries.method == "CineMatch"][f"P@{K}"].values
            == queries[queries.method == "CLIP text only"][f"P@{K}"].values).sum()
    print(f"CineMatch P@{K} higher than CLIP on {wins} queries, equal on {ties}, "
          f"lower on {len(queries) // 3 - wins - ties}")

    # chart: P@10 per query (horizontal grouped bars) + mean
    table = queries.pivot(index="query", columns="method", values=f"P@{K}")[methods]
    table = table.loc[queries["query"].drop_duplicates()]
    table.loc["MEAN over queries"] = table.mean()
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(table) + 1.5))
    height = 0.8 / len(methods)
    for i, method in enumerate(methods):
        y = np.arange(len(table)) + (i - 1) * height
        ax.barh(y, table[method], height * 0.9, color=config.METHOD_COLORS[method], label=method)
    for i, method in enumerate(methods):
        ax.text(table[method].iloc[-1] + 0.01, len(table) - 1 + (i - 1) * height,
                f"{table[method].iloc[-1]:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(np.arange(len(table)), table.index, fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel(f"precision@{K}", color=MUTED)
    ax.set_title(f"Experiment B - multi-attribute queries (P@{K}, higher is better)", loc="left", color=INK)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.06 * 20 / len(table)))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    fig.tight_layout()
    fig.savefig(OUT / "expB_query_p10.png", dpi=150)
    plt.close(fig)

    # example grids for the first two queries
    for number, (name, rankings, relevant, sentence) in enumerate(examples[:2], start=1):
        comparison_grid(rankings, relevant, config.IMAGES_DIR,
                        f'Experiment B - query "{name}" (CLIP sentence: "{sentence}")',
                        OUT / f"expB_example_{number}.jpg")
    return accuracy, summary


def main():
    summary_a, grade_accuracy = experiment_a()
    accuracy_b, summary_b = experiment_b()
    print("\nAll tables, charts and example grids saved in results/")


if __name__ == "__main__":
    main()
