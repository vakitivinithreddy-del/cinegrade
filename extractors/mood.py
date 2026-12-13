"""
mood.py - time of day and mood, using CLIP "zero-shot" classification.

CLIP is a model trained on 2 billion (image, caption) pairs from the internet.
It turns an image into a list of 512 numbers (an "embedding") and a sentence
into 512 numbers too, so that matching images and sentences end up close.

Zero-shot = no training on our side. We just write sentences (prompts) like
"a photo taken at night" and check which sentence the image is closest to.

Steps:
  1. Turn the image into a CLIP embedding (and save it - it's reused later for
     free-text search and for the CLIP-only baseline).
  2. For every class (e.g. "night") we have a few prompts in config.py; their
     text embeddings are averaged into one "class embedding".
  3. Cosine similarity between image and each class embedding -> softmax ->
     a probability per class. The most probable class is the label.
"""

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image

import config
from extractors.common import load_image

_clip = {}   # model, preprocessing, tokenizer and class embeddings - loaded once


def load_clip():
    """Load CLIP the first time it's needed (takes a few seconds)."""
    if not _clip:
        model, _, preprocess = open_clip.create_model_and_transforms(
            config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED,
            cache_dir=str(config.MODELS_DIR))
        model.eval()
        _clip["model"] = model
        _clip["preprocess"] = preprocess
        _clip["tokenizer"] = open_clip.get_tokenizer(config.CLIP_MODEL)
        _clip["time_of_day"] = class_embeddings(config.TIME_OF_DAY_PROMPTS)
        _clip["mood"] = class_embeddings(config.MOOD_PROMPTS)
    return _clip


def encode_text(texts):
    """List of sentences -> array (n, 512) of unit-length CLIP text embeddings."""
    clip = load_clip()
    with torch.no_grad():
        features = clip["model"].encode_text(clip["tokenizer"](texts))
    features = features / features.norm(dim=-1, keepdim=True)
    return features.numpy()


def class_embeddings(prompts_per_class):
    """{class: [prompts]} -> (class names, array with one averaged embedding per class)."""
    names = list(prompts_per_class)
    rows = []
    for name in names:
        mean = encode_text(prompts_per_class[name]).mean(axis=0)
        rows.append(mean / np.linalg.norm(mean))
    return names, np.stack(rows)


def encode_image(image_bgr):
    """BGR numpy image -> unit-length CLIP image embedding (512 numbers)."""
    clip = load_clip()
    pil_image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        features = clip["model"].encode_image(clip["preprocess"](pil_image).unsqueeze(0))
    features = features / features.norm(dim=-1, keepdim=True)
    return features[0].numpy()


def classify(embedding, attribute):
    """Return (best class, {class: probability}) for 'time_of_day' or 'mood'."""
    names, class_matrix = load_clip()[attribute]
    similarities = class_matrix @ embedding           # cosine similarity per class
    logits = 100.0 * similarities                     # CLIP's usual temperature
    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()                       # softmax
    return names[int(probs.argmax())], dict(zip(names, probs.tolist()))


def extract(image_path):
    embedding = encode_image(load_image(image_path))
    time_label, time_probs = classify(embedding, "time_of_day")
    mood_label, mood_probs = classify(embedding, "mood")

    result = {"time_of_day": time_label, "mood": mood_label}
    result.update({f"p_{name}": p for name, p in time_probs.items()})
    result.update({f"p_{name}": p for name, p in mood_probs.items()})
    result["clip_embedding"] = embedding   # 512 numbers, saved separately by build_index.py
    return result
