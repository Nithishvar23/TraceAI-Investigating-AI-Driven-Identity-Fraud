"""
build_reverse_prompt_index.py

Run this once to generate reverse_prompt_index.pkl for:
- text
- image
- audio
- video

Make sure:
- app.py is in the same directory or on PYTHONPATH
- Your model weights are available at the paths used in app.py
- You populate the example lists (text_items, image_items, etc.) with your real data
"""

import os
import numpy as np
import joblib
import torch

# 🔁 Import from your app so we reuse the same models / preprocessors
from app import (
    models,
    TextPreprocessor,
    preprocess_image,
    preprocess_audio,
    preprocess_video,
    AdvancedImageClassifier,
    SimpleCNN,
)

# ---------------------- CONFIG ---------------------- #
OUTPUT_PATH = r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\reverse_prompt_index.pkl"

# 👇 Replace these with however you store your prompts + file paths.
# These are just examples to show the structure.

text_items = [
    {
        "id": "text_1",
        "prompt": "Write a professional email requesting a project status update.",
    },
    {
        "id": "text_2",
        "prompt": "Describe a futuristic cyberpunk city at night.",
    },
]

image_items = [
    {
        "id": "img_1",
        "prompt": "A photorealistic portrait of an old man with a beard.",
        "path": r"C:\path\to\image1.png",
    },
    {
        "id": "img_2",
        "prompt": "Cartoon style cat astronaut floating in space.",
        "path": r"C:\path\to\image2.jpg",
    },
]

audio_items = [
    {
        "id": "audio_1",
        "prompt": "Male voice reading a banking OTP message.",
        "path": r"C:\path\to\audio1.wav",
    },
    {
        "id": "audio_2",
        "prompt": "Female voice leaving a voicemail about a missed delivery.",
        "path": r"C:\path\to\audio2.wav",
    },
]

video_items = [
    {
        "id": "video_1",
        "prompt": "AI-generated news anchor reading a breaking news alert.",
        "path": r"C:\path\to\video1.mp4",
    },
    {
        "id": "video_2",
        "prompt": "Real phone recording of a person walking through a park.",
        "path": r"C:\path\to\video2.mp4",
    },
]


# ---------------------- FEATURE HELPERS ---------------------- #

def extract_text_feature(prompt_text: str):
    """
    Use SAME pipeline as analyze_text_enhanced:
    - clean with TextPreprocessor
    - vectorize with models['text_vectorizer']
    Return: 1D numpy array
    """
    if models["text"] is None or models["text_vectorizer"] is None:
        raise RuntimeError("Text model/vectorizer not loaded in app.models")

    pre = TextPreprocessor()
    cleaned = pre.clean_text(prompt_text)
    vec = models["text_vectorizer"].transform([cleaned]).toarray()[0]  # (D,)
    return vec.astype(np.float32)


def extract_image_feature(image_path: str):
    """
    Use SAME logic as extract_image_features_tensor in app.py.
    Return: 1D numpy array
    """
    if models["image"] is None:
        raise RuntimeError("Image model not loaded in app.models")

    input_tensor = preprocess_image(image_path)
    if input_tensor is None:
        raise RuntimeError(f"Failed to preprocess image: {image_path}")

    model = models["image"]

    with torch.no_grad():
        if isinstance(model, AdvancedImageClassifier):
            feats = model.extract_features(input_tensor)  # (1, F)
            feats = feats.squeeze(0).cpu().numpy()
        elif isinstance(model, SimpleCNN):
            conv = model.conv_layers(input_tensor)        # (B, 128, 1, 1)
            feats = torch.flatten(conv, 1)               # (B, 128)
            feats = feats.squeeze(0).cpu().numpy()
        else:
            # Fallback: logits as features
            logits = model(input_tensor)
            if logits.dim() > 1:
                feats = logits.squeeze(0).cpu().numpy()
            else:
                feats = logits.cpu().numpy()

    return feats.astype(np.float32)


def extract_audio_feature(audio_path: str):
    """
    Use SAME pipeline as analyze_audio:
    - preprocess_audio -> spectrogram (1, 192, 300, 1)
    We use the preprocessed tensor itself as feature and flatten.
    """
    from app import preprocess_audio  # safer explicit import

    feat, meta = preprocess_audio(audio_path)
    if feat is None:
        raise RuntimeError(f"Failed to preprocess audio: {audio_path} ({meta.get('error')})")

    vec = feat.astype(np.float32).flatten()  # shape (1*192*300*1,) = (57600,)
    return vec


def extract_video_feature(video_path: str):
    """
    Use SAME pipeline as analyze_video:
    - preprocess_video -> (1, T, 3, 224, 224)
    - models['video'].extract_features -> (1, F)
    - flatten -> (F,)
    """
    if models["video"] is None:
        raise RuntimeError("Video model not loaded in app.models")

    frames_tensor, meta = preprocess_video(video_path)
    if frames_tensor is None:
        raise RuntimeError(f"Failed to preprocess video: {video_path} ({meta.get('error')})")

    with torch.no_grad():
        feats_tensor = models["video"].extract_features(frames_tensor)  # (1, F)
        feats = feats_tensor.squeeze(0).cpu().numpy()

    return feats.astype(np.float32)


# ---------------------- BUILD INDEX ---------------------- #

def build_text_entries():
    entries = []
    for item in text_items:
        try:
            feats = extract_text_feature(item["prompt"])
        except Exception as e:
            print(f"[TEXT] Skipping {item['id']}: {e}")
            continue

        entries.append({
            "id": item["id"],
            "prompt": item["prompt"],
            "features": feats,
            "meta": {
                "type": "text",
            },
        })
    return entries


def build_image_entries():
    entries = []
    for item in image_items:
        path = item["path"]
        if not os.path.exists(path):
            print(f"[IMAGE] File not found, skipping {item['id']}: {path}")
            continue

        try:
            feats = extract_image_feature(path)
        except Exception as e:
            print(f"[IMAGE] Skipping {item['id']}: {e}")
            continue

        entries.append({
            "id": item["id"],
            "prompt": item["prompt"],
            "features": feats,
            "meta": {
                "type": "image",
                "path": path,
            },
        })
    return entries


def build_audio_entries():
    entries = []
    for item in audio_items:
        path = item["path"]
        if not os.path.exists(path):
            print(f"[AUDIO] File not found, skipping {item['id']}: {path}")
            continue

        try:
            feats = extract_audio_feature(path)
        except Exception as e:
            print(f"[AUDIO] Skipping {item['id']}: {e}")
            continue

        entries.append({
            "id": item["id"],
            "prompt": item["prompt"],
            "features": feats,
            "meta": {
                "type": "audio",
                "path": path,
            },
        })
    return entries


def build_video_entries():
    entries = []
    for item in video_items:
        path = item["path"]
        if not os.path.exists(path):
            print(f"[VIDEO] File not found, skipping {item['id']}: {path}")
            continue

        try:
            feats = extract_video_feature(path)
        except Exception as e:
            print(f"[VIDEO] Skipping {item['id']}: {e}")
            continue

        entries.append({
            "id": item["id"],
            "prompt": item["prompt"],
            "features": feats,
            "meta": {
                "type": "video",
                "path": path,
            },
        })
    return entries


def main():
    index = {
        "text": build_text_entries(),
        "image": build_image_entries(),
        "audio": build_audio_entries(),
        "video": build_video_entries(),
    }

    # Basic stats
    for k in index:
        print(f"{k}: {len(index[k])} entries")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    joblib.dump(index, OUTPUT_PATH)
    print(f"\n✅ Saved reverse prompt index to:\n  {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
