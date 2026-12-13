# How data/labels.csv was made

- **Images:** the first 200 photos in `label_tool.py`'s fixed random order (seed 42). The 150 tuning photos from Phase 2 are excluded.
- **Who labelled:** all 200 photos by an AI model, Claude (claude-opus-5-5), which looked at each photo (`labelled_by = AI (...)`). These are **not human hand labels**, and any report must say so. The student first labelled the first 3 photos in `label_tool.py`; at the student's request these were relabelled by the AI so all 200 come from one labeller. The AI had seen those 3 human labels before relabelling them.
- **Blind to the system:** while labelling, the labeller never saw CineMatch's predicted labels or scores.
- **Viewing:** photos were shown 6 per sheet, about 440 px on the longest side, with faint rule-of-thirds guide lines drawn on top.

## Definitions used (same as label_tool.py)

| Attribute | Label | Meaning |
|---|---|---|
| lighting | low_key | mostly dark; deep shadows fill much of the frame |
| | high_key | bright overall; light tones, few or very soft shadows |
| | silhouette | the subject is a dark shape against a much brighter background (any subject, not only people) |
| | normal | none of the above |
| shot_scale | close_up | head and shoulders of a person, or tighter |
| | medium | a person from about the waist (or knees) up |
| | wide | a person's whole body visible in the scene |
| | no_person | no person visible |
| depth_of_field | shallow | subject sharp, background clearly blurred |
| | deep | background about as sharp as the subject |
| composition | rule_of_thirds | main subject near one of the 4 thirds crossing points, or clearly placed on a third line close to one |
| | centered | main subject in the middle of the frame |
| | symmetric | left and right halves roughly mirror each other |
| | other | none of the above (e.g. patterns, textures, diagonal layouts) |

## Extra rules for cases the definitions don't cover

1. **Only hands, legs, feet or a headless torso visible:** shot_scale = `unsure`, because none of the labels describes an insert shot of a body part.
2. **Plain, featureless background** (seamless wall, black backdrop, empty sky): depth_of_field = `unsure`, because blur can't be judged without detail.
3. **Several people:** shot_scale follows the most prominent person. A crowd with no main person = `unsure`.
4. **Whole body visible:** shot_scale = `wide`, even when the person is fairly large in the frame.

`unsure` labels are left out of accuracy calculations.

## Resulting label counts (200 images)

| Attribute | Counts |
|---|---|
| lighting | normal 127, low_key 35, high_key 27, silhouette 11 |
| shot_scale | no_person 101, wide 55, medium 22, unsure 18, close_up 4 |
| depth_of_field | deep 130, shallow 57, unsure 13 |
| composition | other 83, centered 66, rule_of_thirds 44, symmetric 7 |

Some classes are small (close_up 4, symmetric 7), so per-class accuracy for them rests on very few examples.
