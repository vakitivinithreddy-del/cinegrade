# CineMatch — measured results

Every number here comes from running `python evaluate.py` (output CSVs in this folder). Nothing is estimated.

**Metrics.** For each query the system ranks the images.
- **P@10** = the fraction of the top 10 results that are correct.
- **AP (average precision)** = the average of the precision measured at every rank where a correct image appears. It is 1.0 when every correct image comes before every wrong one. **mAP** = mean AP over several queries.

---

## Experiment A — finding images by colour grade

**Setup.**
- 200 photos with a neutral look (excluding the 150 photos used to tune thresholds) were each given 5 colour grades with simple pixel maths (`make_graded_set.py`), making 1,000 images. The applied grade is the ground truth.
- A result is correct when it has the queried grade, whatever its content.
- Three methods were compared:
  - **CineMatch:** attribute query `color_grade = <grade>`.
  - **Colour histogram:** query by example. HSV histogram (16×4×4 bins) with chi-square distance; every image of the grade was used once as the example (200 queries per grade) and the results averaged.
  - **CLIP text only:** a sentence such as *"a teal and orange color graded photo"*.

**Precision@10**

| grade | CineMatch | Colour histogram | CLIP text only |
|---|---|---|---|
| teal_orange | **1.000** | 0.710 | 0.400 |
| warm_vintage | **0.800** | 0.619 | **0.800** |
| cool_blue | **1.000** | 0.637 | 0.200 |
| bleach_bypass | **1.000** | 0.704 | 0.200 |
| neutral | **0.500** | 0.291 | 0.400 |
| mean (4 grades, no neutral) | **0.950** | 0.668 | 0.400 |
| mean (all 5) | **0.860** | 0.592 | 0.400 |

**Average precision**

| grade | CineMatch | Colour histogram | CLIP text only |
|---|---|---|---|
| teal_orange | **0.698** | 0.519 | 0.276 |
| warm_vintage | **0.704** | 0.418 | 0.468 |
| cool_blue | **0.738** | 0.445 | 0.225 |
| bleach_bypass | **0.858** | 0.470 | 0.343 |
| neutral | **0.333** | 0.247 | 0.222 |
| mean (4 grades, no neutral) | **0.749** | 0.463 | 0.328 |
| mean (all 5) | **0.666** | 0.420 | 0.307 |

Charts: [expA_map.png](expA_map.png), [expA_p10.png](expA_p10.png). Example: [expA_example_teal_orange.jpg](expA_example_teal_orange.jpg).

**What it means**
- **CineMatch ranks graded images best for every grade.** For the four real grades, 95% of its top-10 results are correct, compared with 67% for the colour histogram and 40% for CLIP text.
- **The histogram baseline confuses content with look.** In the example grid it mostly returns *the same photo in a different grade*: two versions of one photo share most of their colours. This is exactly the problem a shot-specification query is meant to solve.
- **CLIP text understands "warm vintage" (P@10 0.80) but not the other grades** (0.20–0.40). General image–text models aren't trained to read colour grading.

**Honest caveats**
- **Labels are much stricter than the ranking.** CineMatch's colour-grade *label* matched the applied grade on only 56.5% of images (45.6% for the four real grades; confusion matrix in [expA_confusion.png](expA_confusion.png)). Most misses were labelled `neutral` (113 of 200 teal-orange images, for example). Search still works because it ranks by the underlying numbers (split-tone, warmth, saturation), not only by the label. The thresholds were tuned on real photos and were deliberately **not** re-tuned on this test set.
- **The neutral class is easy for CineMatch's labels by design:** the source photos were chosen because CineMatch called them neutral, so all 200 untouched originals are labelled `neutral`. That's why the tables also report the mean *without* neutral. Even so, neutral retrieval is weak (AP 0.333), because many lightly graded images are also labelled neutral.
- **The synthetic grades are simple colour transforms,** not professional grades.

---

## Experiment B — lighting, shot scale, depth of field, composition

**Ground truth.** `data/labels.csv`: the first 200 photos in a fixed random order, excluding the 150 tuning photos. **All 200 were labelled by an AI model (Claude), which looked at each photo without seeing CineMatch's output.** (The author first labelled 3, and these were replaced by the AI's labels so that all 200 come from one labeller; the AI had seen those 3 human labels before relabelling them.) These are not human hand labels; rules and definitions are in [labelling_notes.md](labelling_notes.md). Labels marked `unsure` are left out.

### B1. Extractor accuracy

| attribute | images scored | accuracy | balanced accuracy | always guessing the commonest label |
|---|---|---|---|---|
| shot_scale | 182 | **0.830** | 0.640 | 0.555 (no_person) |
| lighting | 200 | **0.780** | 0.618 | 0.635 (normal) |
| depth_of_field | 187 | **0.743** | 0.702 | 0.695 (deep) |
| composition | 200 | **0.420** | 0.346 | 0.415 (other) |

*Balanced accuracy* averages the accuracy of each class, so rare classes count equally. Confusion matrices: [expB_confusion.png](expB_confusion.png).

**What it means**
- **Shot scale is the strongest extractor:** all 101 no-person photos are correct, and 35 of 55 wide shots. Its main error is wide shots of tiny distant people that YOLO missed (14 called no_person).
- **Lighting is good for low key** (31 of 35) but often calls high-key photos "normal" (12 of 27). Silhouettes are mostly missed (2 of 11), because the silhouette rule needs a detected person while many silhouettes are of trees or tiny figures.
- **Depth of field is only slightly above guessing "deep"** (0.743 vs 0.695). The Laplacian sharpness measure confuses smooth-but-sharp areas with blur.
- **Composition is the weakest** (0.420 vs 0.415 for always "other"). One subject point from a person box or a saliency peak is not a reliable stand-in for where a person would say the subject is.

### B2. Twenty multi-attribute queries

**Setup.**
- All 2- and 3-attribute combinations with at least 5 correct images: 51 combinations, of which 20 were picked at random (seed 42).
- Only the labelled photos were searched (173–187 per query, depending on `unsure` labels).
- **CLIP text only** used one sentence built from the query, such as *"a photo with bright high-key lighting, deep focus with everything sharp"*.
- **Random order** is the expected score of a random ranking (= correct images ÷ pool size).

| query | correct images | pool | CineMatch P@10 | CLIP text P@10 | random |
|---|---|---|---|---|---|
| high key + wide | 7 | 182 | **0.300** | 0.100 | 0.038 |
| high key + no person | 13 | 182 | **0.800** | 0.300 | 0.071 |
| low key + deep | 23 | 187 | **0.600** | 0.300 | 0.123 |
| high key + deep | 11 | 187 | **0.500** | 0.100 | 0.059 |
| medium + shallow | 11 | 173 | **0.400** | 0.300 | 0.064 |
| medium + centered | 12 | 182 | 0.400 | 0.400 | 0.066 |
| wide + centered | 20 | 182 | **0.600** | 0.300 | 0.110 |
| no person + rule of thirds | 19 | 182 | **0.100** | 0.000 | 0.104 |
| shallow + rule of thirds | 18 | 187 | 0.100 | **0.200** | 0.096 |
| deep + symmetric | 6 | 187 | 0.100 | **0.300** | 0.032 |
| low key + wide + deep | 10 | 173 | **0.800** | 0.200 | 0.058 |
| low key + no person + shallow | 6 | 173 | 0.300 | **0.500** | 0.035 |
| low key + no person + deep | 11 | 173 | **0.500** | 0.100 | 0.064 |
| high key + wide + deep | 6 | 173 | **0.300** | 0.100 | 0.035 |
| high key + no person + shallow | 5 | 173 | **0.400** | 0.100 | 0.029 |
| low key + deep + rule of thirds | 7 | 187 | **0.300** | 0.100 | 0.037 |
| low key + deep + centered | 7 | 187 | **0.200** | 0.100 | 0.037 |
| high key + deep + centered | 5 | 187 | 0.100 | 0.100 | 0.027 |
| no person + deep + rule of thirds | 9 | 173 | 0.000 | 0.000 | 0.052 |
| no person + deep + centered | 7 | 173 | **0.100** | 0.000 | 0.040 |

| method | mean P@10 | mean AP |
|---|---|---|
| CineMatch | **0.345** | **0.398** |
| CLIP text only | 0.180 | 0.216 |
| Random order | 0.059 | 0.059 |

| | CineMatch P@10 | CLIP P@10 | CineMatch AP | CLIP AP |
|---|---|---|---|---|
| 10 queries **without** composition | **0.490** | 0.210 | **0.566** | 0.263 |
| 10 queries **with** composition | **0.200** | 0.150 | **0.229** | 0.169 |

Chart: [expB_query_p10.png](expB_query_p10.png). Examples: [expB_example_1.jpg](expB_example_1.jpg), [expB_example_2.jpg](expB_example_2.jpg).

**What it means**
- **CineMatch roughly doubles CLIP-only search** (P@10 0.345 vs 0.18) and is about 6× better than random. It wins 14 of the 20 queries, ties 3 and loses 3.
- **The gain comes from the reliable extractors.** On queries about lighting, shot scale and depth of field, CineMatch reaches P@10 0.49 vs 0.21 for CLIP. Once composition is part of the query, both methods are weak (0.20 vs 0.15).
- **CLIP wins 3 queries:** *deep + symmetric*, *shallow + rule of thirds* and *low key + no person + shallow*. Two of these involve composition, the weakest CineMatch extractor.

---

## Overall conclusion

Query by shot specification works. Describing *how* a photo is shot with explicit, measurable attributes finds the right look much better than a whole-image colour histogram or a plain CLIP text query, especially for colour grade and lighting. The extractors are simple, explainable and run on a laptop CPU. Measured on the author's laptop: about 0.12 s per image once the models are loaded; 6 min 23 s to index all 1,500 photos (19 min on a busier run); 2 ms per search, or about 0.2 s with free text.

**Main weaknesses to improve:**
1. **Composition:** find the subject better, e.g. with an object detector for all classes or a learned saliency model.
2. **Depth of field:** a blur measure that can tell smooth surfaces from defocus.
3. **Colour-grade labels:** recalibrate the label thresholds on a separate graded validation set.
4. **Evaluation:** independent human labels (all 200 current labels come from one AI labeller), and a measured human–AI agreement figure on a re-labelled subset.
