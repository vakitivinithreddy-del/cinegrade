# CineMatch — module guide (for the report and viva)

Each section explains one file in plain language: **what it does, how it works, and why it was built that way.**

## The big picture

```
 download_dataset.py ──► data/images/ (1,500 photos)
                              │
                 build_index.py runs the 6 extractors ONCE per photo   ← "offline" step (slow)
                              │
              data/index.csv  +  data/clip_embeddings.npy
                              │
   app.py (sidebar query) ──► search.py scores every photo ──► ranked grid   ← "online" step (milliseconds)
```

This is the standard CBIR split. **Feature extraction** is slow, so it runs once, offline. **Matching** compares stored numbers only, so a search over 1,500 photos takes 2 ms.

---

## config.py — the settings file
- **Holds every number that controls the system:** brightness cut-offs, hue ranges, person-size ratios, CLIP prompts, keyword list, evaluation settings, chart colours.
- **Why:** to tune the system you change one file, and you can show the examiner exactly where every threshold lives.
- **Colour scales it uses:**
  - L (lightness): 0 = black, 100 = white.
  - b\*: negative = blue, positive = yellow/orange.
  - a\*: negative = green, positive = red.
  - Hue: degrees on the colour wheel (30 = orange, 180 = cyan, 240 = blue).

## download_dataset.py — getting the photos
- Downloads the Unsplash Lite list of 25,000 photo URLs. It shuffles the list with a fixed seed (42), so the selection is the same every time.
- Downloads 1,500 photos, already resized to 640 px by Unsplash's server.
- **Half the photos show people**, chosen from Unsplash's AI captions. Unsplash is mostly landscapes, and shot scale, depth of field and composition need people to be meaningful.
- Broken downloads are replaced by the next photo in the list. Photographer credits are saved in `data/images_metadata.csv`.

## extractors/ — one file per shot attribute
Every extractor has one function, `extract(image_path)`, which returns a **label** (e.g. `low_key`) plus the **numbers** behind it. The numbers allow partial credit in search.

### common.py
Loads an image and resizes it to 640 px wide, so every extractor sees the same pixels and sharpness values are comparable between photos.

### color_grade.py — colour grade (split-toning)
1. **Split the pixels by lightness:** shadows have L < 35, highlights L > 65.
2. **Average hue of each group.** Hue is an angle (359° and 1° are both red), so the hues are averaged as arrows on the colour wheel, weighted by saturation, rather than as plain numbers.
3. **Pick the label:**
   - **desaturated:** even the most colourful 10% of pixels are dull (90th-percentile saturation < 0.22). An *average* was tried first, but it called a red flower on a white wall "desaturated".
   - **teal_orange:** shadows teal *and* highlights orange.
   - **warm** or **cool_blue:** from the overall b\* (a\* must not be green, because leaves are yellow-green and have high b\* too).
   - **neutral:** none of the above.

### lighting.py — lighting style
- **Statistics of lightness:** mean brightness, % dark pixels, % bright pixels, contrast (standard deviation).
- **low_key** = dark mean and many dark pixels. **high_key** = bright mean and almost no dark pixels.
- **silhouette** = the person box is dark *and* the background is at least 30 L brighter. It needs the person box from shot_scale, so it is skipped when there's no person.

### shot_scale.py — how big is the person
- **YOLOv8n** (a small pre-trained detector, 6 MB) finds people with confidence ≥ 0.40.
- **Ratio** = area of the biggest person box ÷ image area. ≥ 0.55 → close_up, ≥ 0.10 → medium, otherwise wide. No box → no_person.
- **The box is passed on** to lighting, depth of field and composition, so YOLO runs only once per image.

### depth_of_field.py — is the background blurred
- **The Laplacian filter** responds to fine edges. Its *variance* in a region measures how sharp that region is.
- **Subject region** = person box (or the centre 50% when there's no person, or the person is tiny). **Background** = the rest.
- **subject ÷ background ≥ 3 → shallow**, otherwise deep.
- **Known weakness:** a smooth area that is in focus (clear sky) also has low variance, so it looks "blurry".

### composition.py — where is the subject
- **Subject point:**
  - With a person: the centre of the person box.
  - Without: the peak of a **Spectral Residual saliency map** (Hou & Zhang 2007). This takes the image's frequency spectrum, removes its "average" part, and transforms back; what remains is what stands out. It's written in numpy because OpenCV's own version needs an extra package.
  - **Edge fix:** the FFT treats the image like a repeating tile, so the frame edges look falsely salient. A 4-pixel border is cleared before smoothing (when cleared after, 27% of peaks still sat at the edge; before, 3%).
- **Distances:** subject to the centre and to the 4 rule-of-thirds points, in fractions of the frame.
- **Symmetry:** correlation of the image with its mirror image, after removing each row's average. Otherwise every sky-over-ground landscape would look symmetric.

### mood.py — time of day and mood (CLIP zero-shot)
- **CLIP** maps images and sentences into the same 512-number space, where matching pairs end up close.
- **Zero-shot:** no training. The image is compared with prompts such as "a photo taken at night", and the closest class wins (a softmax over cosine similarities). Several prompts per class are averaged.
- **The image embedding is saved too.** It powers free-text search and the CLIP-only baseline.

### extractors/\_\_init\_\_.py
`extract_all()` runs the six in order: shot_scale first, because three others reuse its person box.

## test_extractors.py — checking by eye
Runs every extractor on 12 sample photos (or more) and draws them with their labels, the person box (green) and the subject point (red). The thresholds were tuned this way on 150 photos, and **those 150 were later excluded from every test set**.

## build_index.py — the index
- Runs `extract_all()` on every photo with a progress bar. Broken files are skipped and listed.
- Saves **index.csv** (one row per photo: filename, 7 labels, 39 numbers and 2 short notes saying where the subject came from) and **clip_embeddings.npy** (1,500 × 512), in the same row order. The order was checked by recomputing embeddings: cosine similarity 1.0000.

## search.py — scoring and ranking
- **Score of one attribute for one photo (0–1):**
  `0.6 × (label matches?) + 0.4 × strength`.
  *Strength* says how strongly the photo shows the wanted value: for low_key, darker = stronger; for close_up, bigger person = stronger; for mood, CLIP's probability. Two effects: (1) among matching photos the strongest come first, and (2) near-misses still get partial credit instead of zero.
- **Free text:** CLIP similarity between the sentence and each photo, rescaled so the best photo = 1 and the worst = 0.
- **Final score** = weighted average of all parts, using the user's weights (0–1).
- **Keyword parser** turns "dark moody close-up teal orange" into attribute values. Longest phrases are matched first, and leftover words such as "street" go to CLIP.
- **"Why it matched":** a short note for every result, e.g. *"low key (match 0.98); medium, wanted close up (partial 0.02)"*.

## app.py — the Streamlit interface
- **Sidebar:** text box, one dropdown + weight slider per attribute, a box where you type the number of results (1–50, set by `MAX_TOP_K` in config.py), and Reset. **Main area:** example buttons, a summary of the query, and the result grid with ✅/❌ per requested attribute and a "why it matched" panel.
- **Caching:** the index and CLIP load once (cached), so the page responds instantly after the first load. Photos are shown whole (never cropped, because composition matters) inside equal squares so the grid lines up.

## make_graded_set.py — synthetic test set with known answers
- Takes 200 neutral-looking photos and applies 5 grades, all simple pixel maths:
  - **teal_orange:** add teal to dark pixels and orange to bright ones, then an S-curve for contrast.
  - **warm_vintage:** warm shift + faded blacks.
  - **cool_blue:** blue shift.
  - **bleach_bypass:** 25% of the colour + strong contrast.
  - **neutral:** untouched.
- **Why:** the grade applied *is* the right answer, so precision can be measured exactly, and the same content appears in every grade.

## label_tool.py — labelling page
- **One photo at a time** with buttons for lighting, shot scale, depth of field and composition, with definitions next to each. "unsure" is allowed.
- **Never shows CineMatch's own labels**, so the labeller isn't influenced.
- **Fixed random order**, so the first 200 are a fair sample, and the tuning photos are excluded. Saves after every click, records who labelled (`labelled_by`), and can go back or resume.

## evaluate.py — measuring
- **Precision@10:** share of correct photos in the top 10. **AP:** rewards ranking *all* correct photos early. **mAP:** mean AP.
- **Experiment A (colour grade):** CineMatch vs an HSV colour histogram with chi-square distance (query by example) vs a CLIP sentence. Also a confusion matrix of the colour labels.
- **Experiment B (labelled photos):** accuracy, balanced accuracy and a majority-class baseline per extractor, with confusion matrices. Then 20 random multi-attribute queries, CineMatch vs CLIP sentence vs the expected random order.
- **Saves** CSV tables, PNG charts and example grids (green = correct, red = wrong).

---

## Likely viva questions

**How is this a new query type, and not just "query by keyword"?**
A keyword query asks *what* is in the image (a "dog"). A shot specification asks *how* it was photographed (grade, light, framing, focus, placement, mood), whatever the content. The Experiment A grids show the difference: CineMatch returns teal-orange images of a sun, a flower and a fireplace. The colour histogram, which relies on overall colour like query by example or colour layout, returns the same photo in other grades.

**Why not just use CLIP for everything?**
CLIP was trained on internet captions, and captions rarely describe colour grading or depth of field. Measured: CLIP-text mAP for colour grade was 0.328 vs CineMatch 0.749, and P@10 on multi-attribute queries was 0.18 vs 0.345. CineMatch still uses CLIP where it's good: mood, time of day and free text.

**What does AP measure that P@10 doesn't?**
P@10 looks only at the first page of results. AP looks at the whole ranking and is high only when *all* correct images come near the top.

**How did you avoid fooling yourself?**
1. Thresholds were tuned on 150 photos that never appear in a test set.
2. The labeller never saw the system's labels.
3. Thresholds were not re-tuned after seeing test results.
4. Baselines (histogram, CLIP, random order) are reported next to every number.
5. Weak results are reported too (composition, colour-grade labels).

**Who made the ground-truth labels?**
All 200 by an AI model (Claude), viewing each photo without seeing CineMatch's output and following written rules (`results/labelling_notes.md`). They are consistent, but they are not human labels. That is a limitation, and the next step is human re-labelling of a subset to measure agreement.

**What is the weakest part and why?**
Composition (accuracy 0.420 vs 0.415 for always guessing "other"). It reduces each photo to one subject point, and when there's no person that point comes from a saliency peak, which often isn't what a person would call the subject.

**Why does the teal-orange search work when its label is often wrong?**
Search ranks by the numbers behind the label (shadow hue, highlight hue, split-tone), not only by the label. Images that miss the strict label rule but are strongly teal-orange still rank near the top: P@10 = 1.0 and AP = 0.70.
