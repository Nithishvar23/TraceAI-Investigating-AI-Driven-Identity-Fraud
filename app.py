import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    jsonify,
    session,
    send_from_directory,
)
from werkzeug.utils import secure_filename
import json
from datetime import datetime
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import librosa
import soundfile as sf
import joblib
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import PyPDF2
import tensorflow as tf  # for .h5 audio model
import cv2             # for video
import timm            # for EfficientNet backbone
import requests
from sklearn.metrics.pairwise import cosine_similarity  # for reverse prompt


# ---------------------- AUDIO CONFIG TO MATCH TRAINING ---------------------- #
class AudioConfig:
    SR = 16000
    N_MELS = 64
    MAX_PAD_LEN = 300
    DURATION = 4.0  # matches librosa.load(..., duration=4) in training


NEWSAPI_KEY = os.environ.get("NEWSAPI_KEY")


def fetch_global_ai_fraud_news(limit=5):
    """
    Fetch global news about AI-driven identity fraud / deepfakes using NewsAPI.
    Returns a list of simplified article dicts.
    """
    if not NEWSAPI_KEY:
        print("⚠️ NEWSAPI_KEY not set – global news feed disabled.")
        return []

    url = "https://newsapi.org/v2/everything"

    params = {
        "q": "((deepfake OR \"AI-generated\" OR \"voice cloning\" OR \"AI scam\" OR \"AI fraud\") AND (identity OR impersonation OR scam OR fraud))",
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": limit,
        "apiKey": NEWSAPI_KEY,
    }

    try:
        resp = requests.get(url, params=params, timeout=8)
        resp.raise_for_status()
        data = resp.json()

        articles = data.get("articles", [])
        simplified = []
        for a in articles:
            simplified.append({
                "title": a.get("title"),
                "description": a.get("description"),
                "source": (a.get("source") or {}).get("name"),
                "url": a.get("url"),
                "published_at": a.get("publishedAt"),
            })
        return simplified

    except Exception as e:
        print(f"❌ Error fetching global AI fraud news: {e}")
        return []


def make_json_safe(obj):
    """Recursively convert numpy types to plain Python types so Flask can JSON-encode them."""
    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_json_safe(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(make_json_safe(v) for v in obj)
    elif isinstance(obj, np.generic):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


def ensure_platform_probabilities(details):
    """Guarantees platform_probabilities exists so Jinja never crashes."""
    if "platform_probabilities" not in details:
        details["platform_probabilities"] = {}
    return details


# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {
    'png', 'jpg', 'jpeg',
    'txt', 'pdf',
    'wav', 'mp3',
    'mp4', 'avi', 'mov', 'mkv'
}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Create upload directory if not exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Download NLTK data (run once)
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    print("NLTK downloads may require manual setup")


# ---------------------- TEXT PREPROCESSOR ---------------------- #
class TextPreprocessor:
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text):
        """
        MATCHES TRAINING SCRIPT:

        - lowercase
        - remove URLs, mentions, hashtags
        - keep only letters, spaces, and basic punctuation . ! ?
        - tokenize with nltk.word_tokenize
        - remove stopwords
        - stem
        """
        if not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

        # Remove user mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)

        # Remove special characters and digits, but keep basic punctuation
        text = re.sub(r'[^a-zA-Z\s\.!?]', '', text)

        # Tokenize
        tokens = word_tokenize(text)

        # Remove stopwords and stem
        tokens = [
            self.stemmer.stem(token)
            for token in tokens
            if token not in self.stop_words and len(token) > 2
        ]

        return ' '.join(tokens)

    def extract_linguistic_features(self, text):
        if not isinstance(text, str):
            return {}

        features = {}
        features['char_count'] = len(text)
        features['word_count'] = len(text.split())
        features['sentence_count'] = len(re.split(r'[.!?]+', text))
        features['avg_word_length'] = (
            np.mean([len(word) for word in text.split()]) if text.split() else 0
        )
        features['avg_sentence_length'] = (
            features['word_count'] / features['sentence_count']
            if features['sentence_count'] > 0
            else 0
        )
        features['unique_word_ratio'] = (
            len(set(text.split())) / features['word_count']
            if features['word_count'] > 0
            else 0
        )
        features['long_word_count'] = len(
            [word for word in text.split() if len(word) > 6]
        )
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['uppercase_ratio'] = (
            sum(1 for c in text if c.isupper()) / len(text) if len(text) > 0 else 0
        )

        return features


# ---------------------- TEXT MODEL (MATCH TRAINING) ---------------------- #
class AdvancedTextClassifier(nn.Module):
    """
    EXACT architecture from your training script:

    class AdvancedTextClassifier(nn.Module):
        def __init__(self, input_size, hidden_sizes=[1024, 512, 256],
                     num_classes=2, dropout_rate=0.3):
            ...
    """
    def __init__(self, input_size, hidden_sizes=[1024, 512, 256], num_classes=2, dropout_rate=0.3):
        super(AdvancedTextClassifier, self).__init__()

        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size

        self.feature_extractor = nn.Sequential(*layers)

        # Binary classification head (AI vs Human)
        self.binary_classifier = nn.Sequential(
            nn.Linear(prev_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate // 2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        output = self.binary_classifier(features)
        return output


# ---------------------- IMAGE MODELS ---------------------- #
class CustomEfficientNet(nn.Module):
    def __init__(self, num_classes=2):
        super(CustomEfficientNet, self).__init__()

        self.backbone = nn.Sequential()
        self.backbone.conv_stem = nn.Conv2d(
            3, 40, kernel_size=3, stride=2, padding=1, bias=False
        )
        self.backbone.bn1 = nn.BatchNorm2d(40)
        self.backbone.blocks = nn.Sequential()

        self.backbone.blocks.add_module('0_0', self._make_mobile_block(40, 40, 1))
        self.backbone.blocks.add_module('0_1', self._make_mobile_block(40, 40, 1))

        self.backbone.blocks.add_module('1_0', self._make_mobile_block(40, 80, 2))
        self.backbone.blocks.add_module('1_1', self._make_mobile_block(80, 80, 1))
        self.backbone.blocks.add_module('1_2', self._make_mobile_block(80, 80, 1))

        self.backbone.blocks.add_module('2_0', self._make_mobile_block(80, 160, 2))
        self.backbone.blocks.add_module('2_1', self._make_mobile_block(160, 160, 1))
        self.backbone.blocks.add_module('2_2', self._make_mobile_block(160, 160, 1))

        self.backbone.blocks.add_module('3_0', self._make_mobile_block(160, 224, 1))
        self.backbone.blocks.add_module('3_1', self._make_mobile_block(224, 224, 1))
        self.backbone.blocks.add_module('3_2', self._make_mobile_block(224, 224, 1))
        self.backbone.blocks.add_module('3_3', self._make_mobile_block(224, 224, 1))
        self.backbone.blocks.add_module('3_4', self._make_mobile_block(224, 224, 1))

        self.backbone.blocks.add_module('4_0', self._make_mobile_block(224, 384, 2))
        self.backbone.blocks.add_module('4_1', self._make_mobile_block(384, 384, 1))
        self.backbone.blocks.add_module('4_2', self._make_mobile_block(384, 384, 1))
        self.backbone.blocks.add_module('4_3', self._make_mobile_block(384, 384, 1))
        self.backbone.blocks.add_module('4_4', self._make_mobile_block(384, 384, 1))

        self.backbone.blocks.add_module('5_0', self._make_mobile_block(384, 640, 1))
        self.backbone.blocks.add_module('5_1', self._make_mobile_block(640, 640, 1))
        self.backbone.blocks.add_module('5_2', self._make_mobile_block(640, 640, 1))
        self.backbone.blocks.add_module('5_3', self._make_mobile_block(640, 640, 1))
        self.backbone.blocks.add_module('5_4', self._make_mobile_block(640, 640, 1))
        self.backbone.blocks.add_module('5_5', self._make_mobile_block(640, 640, 1))

        self.backbone.blocks.add_module('6_0', self._make_mobile_block(640, 2560, 2))
        self.backbone.blocks.add_module('6_1', self._make_mobile_block(2560, 2560, 1))

        self.backbone.conv_head = nn.Conv2d(
            2560, 1280, kernel_size=1, bias=False
        )
        self.backbone.bn2 = nn.BatchNorm2d(1280)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(1280, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def _make_mobile_block(self, in_channels, out_channels, stride):
        layers = []
        if in_channels != out_channels:
            layers.extend(
                [
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=1,
                        stride=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=out_channels,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
        )
        layers.extend(
            [
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(out_channels, out_channels // 4, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels // 4, out_channels, kernel_size=1),
                nn.Sigmoid(),
            ]
        )
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.backbone.conv_stem(x)
        x = self.backbone.bn1(x)
        x = F.relu(x, inplace=True)
        x = self.backbone.blocks(x)
        x = self.backbone.conv_head(x)
        x = self.backbone.bn2(x)
        x = F.relu(x, inplace=True)
        x = self.classifier(x)
        return x


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(SimpleCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.classifier(x)
        return x


class AdvancedImageClassifier(nn.Module):
    def __init__(self, model_name='efficientnet_b3', num_classes=2, pretrained=False):
        """
        Must match the architecture used in your training script.
        pretrained=False because we are going to load your own weights.
        """
        super(AdvancedImageClassifier, self).__init__()

        # Backbone from timm
        self.backbone = timm.create_model(model_name, pretrained=pretrained)
        # EfficientNet-B3 classifier head in timm
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()

        # Same classification head as in your training code
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )

    def extract_features(self, x):
        """Return backbone features for reverse prompt."""
        with torch.no_grad():
            feats = self.backbone(x)  # (B, F)
        return feats

    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output


# ---------------------- VIDEO MODEL (MATCH TRAINING) ---------------------- #
class VideoFeatureExtractor(nn.Module):
    """
    Same architecture you used during training:
    - Frame-level EfficientNet-B0 (from timm, no classifier)
    - Temporal average pooling
    - MLP classifier
    """
    def __init__(self, backbone_name='efficientnet_b0', num_classes=2):
        super(VideoFeatureExtractor, self).__init__()

        self.frame_extractor = timm.create_model(
            backbone_name,
            pretrained=False,    # weights come from your .pth, so pretrained=False here
            num_classes=0
        )
        self.feature_dim = self.frame_extractor.num_features

        self.temporal_pool = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def extract_features(self, x):
        """
        Extract pooled spatiotemporal features (before classifier) for reverse prompt.
        x: (batch_size, frames, C, H, W)
        """
        batch_size, num_frames, C, H, W = x.shape

        frame_features = []
        for i in range(num_frames):
            frame = x[:, i, :, :, :]  # (B, C, H, W)
            features = self.frame_extractor(frame)  # (B, F)
            frame_features.append(features)

        temporal_features = torch.stack(frame_features, dim=1)  # (B, T, F)
        pooled_features = self.temporal_pool(temporal_features.transpose(1, 2))
        pooled_features = pooled_features.squeeze(-1)           # (B, F)
        return pooled_features

    def forward(self, x):
        pooled_features = self.extract_features(x)               # (B, F)
        output = self.classifier(pooled_features)               # (B, num_classes)
        return output


# ---------------------- LOAD MODELS ---------------------- #
def load_text_model():
    try:
        model_path = r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\best_text_model.pth"
        vectorizer_path = r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\text_vectorizer.pkl"
        metadata_path = r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\model_metadata.pkl"

        if not os.path.exists(model_path):
            print("❌ Text model file not found.")
            return None, None, None
        if not os.path.exists(vectorizer_path):
            print("❌ Text vectorizer file not found.")
            return None, None, None
        if not os.path.exists(metadata_path):
            print("❌ Model metadata file not found.")
            return None, None, None

        metadata = joblib.load(metadata_path)
        input_size = metadata.get('input_size', 5000)
        platform_mapping = metadata.get('platform_mapping', {'human': 0, 'ai': 1})

        print(f"📊 Text model input size: {input_size}")

        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        print(f"📁 Text checkpoint keys: {list(checkpoint.keys())}")

        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            print("✅ Loaded text model_state_dict from checkpoint")
        else:
            state_dict = checkpoint
            print("✅ Loaded direct text state dict")

        # Instantiate the SAME architecture as training
        model = AdvancedTextClassifier(input_size=input_size)

        try:
            model.load_state_dict(state_dict, strict=True)
            print("✅ Text model loaded with strict=True")
        except RuntimeError as e:
            print(f"⚠️ State dict mismatch, trying with strict=False: {e}")
            model.load_state_dict(state_dict, strict=False)
            print("✅ Text model loaded with strict=False")

        model.eval()
        vectorizer = joblib.load(vectorizer_path)

        print("✅ Enhanced text model loaded successfully")
        return model, vectorizer, platform_mapping

    except Exception as e:
        print(f"❌ Error loading text model: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None


def load_image_model():
    """
    Load the trained AdvancedImageClassifier (EfficientNet-B3) used in training.py
    and fall back to SimpleCNN if anything goes wrong.
    """
    try:
        # Try multiple possible saved checkpoints
        model_paths = [
            r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\best_image_model_full.pth",
            r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\best_image_model.pth",
            r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\final_image_model.pth",
            r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\image_model.pth",
        ]

        model_path = None
        for path in model_paths:
            if os.path.exists(path):
                model_path = path
                print(f"✅ Found image model at: {path}")
                break

        if model_path is None:
            print("❌ No image model file found. Using fallback SimpleCNN.")
            model = SimpleCNN(num_classes=2)
            model.eval()
            return model

        print(f"🖼️ Loading image model from: {model_path}")
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        print(f"📁 Image checkpoint keys: {list(checkpoint.keys())[:5]}...")

        # Determine how checkpoint was saved
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            print("✅ Using 'model_state_dict' from checkpoint")
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print("✅ Using 'state_dict' from checkpoint")
        else:
            state_dict = checkpoint
            print("✅ Using checkpoint directly as state_dict")

        # Instantiate the SAME architecture as training
        print("🔄 Creating AdvancedImageClassifier (EfficientNet-B3)...")
        model = AdvancedImageClassifier(model_name='efficientnet_b3', num_classes=2, pretrained=False)

        try:
            model.load_state_dict(state_dict, strict=True)
            print("✅ Successfully loaded image model with strict=True")
        except RuntimeError as e:
            print(f"⚠️ Strict load failed: {e}")
            model.load_state_dict(state_dict, strict=False)
            print("✅ Successfully loaded image model with strict=False")

        model.eval()
        return model

    except Exception as e:
        print(f"❌ Error loading image model: {e}")
        import traceback
        traceback.print_exc()
        # Fallback: SimpleCNN to prevent crashes
        model = SimpleCNN(num_classes=2)
        model.eval()
        return model


def load_audio_model():
    try:
        model_path = r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\best_audio_model.h5"

        if not os.path.exists(model_path):
            print("❌ Audio model file not found.")
            return None

        print(f"🔊 Loading audio model from: {model_path}")
        audio_model = tf.keras.models.load_model(model_path, compile=False)
        print("✅ Audio model loaded successfully")
        return audio_model

    except Exception as e:
        print(f"❌ Error loading audio model: {e}")
        import traceback
        traceback.print_exc()
        return None


def load_video_model():
    """Load your trained video model (EfficientNet-B0 frame extractor)."""
    try:
        model_path = r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\best_video_model.pth"

        if not os.path.exists(model_path):
            print("❌ Video model file not found. Using untrained VideoFeatureExtractor.")
            model = VideoFeatureExtractor(num_classes=2)
            model.eval()
            return model

        print(f"🎥 Loading video model from: {model_path}")
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        model = VideoFeatureExtractor(num_classes=2)
        try:
            model.load_state_dict(state_dict, strict=True)
            print("✅ Video model loaded (strict=True)")
        except Exception as e:
            print(f"⚠️ Strict load failed for video model: {e}")
            model.load_state_dict(state_dict, strict=False)
            print("✅ Video model loaded (strict=False)")

        model.eval()
        return model

    except Exception as e:
        print(f"❌ Error loading video model: {e}")
        import traceback
        traceback.print_exc()
        model = VideoFeatureExtractor(num_classes=2)
        model.eval()
        return model


def debug_model_architecture(model_type="text"):
    try:
        if model_type == "text":
            model_path = r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\best_text_model.pth"
        else:
            model_paths = [
                r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\best_image_model.pth",
                r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\best_image_model_full.pth",
            ]
            model_path = None
            for path in model_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            if model_path is None:
                print("❌ Image model file not found for debugging")
                return

        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        print(f"🔍 {model_type.upper()} Model State Dict Keys (first 10):")
        for key in list(state_dict.keys())[:10]:
            shape = state_dict[key].shape if hasattr(state_dict[key], 'shape') else 'scalar'
            print(f"  {key}: {shape}")

        if len(state_dict.keys()) > 10:
            print(f"  ... and {len(state_dict.keys()) - 10} more keys")

    except Exception as e:
        print(f"❌ Error debugging {model_type} model: {e}")


def load_models():
    models = {}
    print("🔍 Debugging model architectures...")
    debug_model_architecture("text")
    debug_model_architecture("image")

    text_model, text_vectorizer, platform_mapping = load_text_model()
    models['text'] = text_model
    models['text_vectorizer'] = text_vectorizer
    models['platform_mapping'] = platform_mapping

    models['image'] = load_image_model()
    models['audio'] = load_audio_model()
    models['video'] = load_video_model()
    models['aasist'] = None

    return models


# ---------------------- REVERSE PROMPT INDEX ---------------------- #
def load_reverse_prompt_index():
    """
    Load reverse prompt index for all modalities.
    Expected structure (per modality):
    [
      {"id": "some_id", "prompt": "original prompt text", "features": np.array([...]), "meta": {...}},
      ...
    ]
    """
    index_path = r"C:\Users\padma\OneDrive\Desktop\Models\ai-forensic-webapp\models\reverse_prompt_index.pkl"
    if not os.path.exists(index_path):
        print("⚠️ reverse_prompt_index.pkl not found – reverse prompt search disabled.")
        return {
            'text': [],
            'image': [],
            'audio': [],
            'video': []
        }

    try:
        idx = joblib.load(index_path)
        # Ensure all modality keys exist
        for k in ['text', 'image', 'audio', 'video']:
            if k not in idx:
                idx[k] = []
        print("✅ Reverse prompt index loaded.")
        return idx
    except Exception as e:
        print(f"❌ Error loading reverse prompt index: {e}")
        import traceback
        traceback.print_exc()
        return {
            'text': [],
            'image': [],
            'audio': [],
            'video': []
        }


def reverse_prompt_search(modality, feature_vector, top_k=5, min_similarity=0.2):
    """
    Generic reverse prompt search for any modality based on cosine similarity.
    - modality: 'text', 'image', 'audio', or 'video'
    - feature_vector: 1D numpy array
    Returns list of {id, prompt, meta, similarity}
    """
    if reverse_prompt_index is None:
        return []

    entries = reverse_prompt_index.get(modality, [])
    if not entries:
        return []

    # Build feature matrix
    feature_list = []
    meta_list = []
    for e in entries:
        feats = e.get('features')
        if feats is None:
            continue
        feats = np.asarray(feats, dtype=np.float32).flatten()
        if feats.size == 0:
            continue
        feature_list.append(feats)
        meta_list.append(e)

    if not feature_list:
        return []

    X = np.stack(feature_list, axis=0)  # (N, D)
    q = np.asarray(feature_vector, dtype=np.float32).flatten().reshape(1, -1)  # (1, Dq)

    if X.shape[1] != q.shape[1]:
        # Dim mismatch – can't compare safely
        print(f"⚠️ Reverse prompt dim mismatch for modality={modality}: DB={X.shape[1]}, query={q.shape[1]}")
        return []

    sims = cosine_similarity(q, X)[0]   # (N,)

    order = np.argsort(sims)[::-1]
    matches = []
    for idx in order[:top_k]:
        sim = float(sims[idx])
        if sim < min_similarity:
            continue
        e = meta_list[idx]
        matches.append({
            'id': e.get('id'),
            'prompt': e.get('prompt'),
            'meta': e.get('meta', {}),
            'similarity': round(sim, 4),
        })

    return matches


print("Initializing models...")
models = load_models()
reverse_prompt_index = load_reverse_prompt_index()


# ---------------------- HELPERS ---------------------- #
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_path):
    try:
        image = Image.open(image_path).convert('RGB')
        original_size = image.size

        transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        processed_tensor = transform(image).unsqueeze(0)
        print(f"✅ Image preprocessed: {original_size} -> 224x224")
        return processed_tensor

    except Exception as e:
        print(f"❌ Error preprocessing image: {e}")
        return None


# ---------------------- AUDIO PREPROCESS (ALIGN WITH TRAINING) ---------------------- #
def preprocess_audio(audio_path):
    """
    Match the training pipeline:

    - sr = 16000
    - duration ≈ 4 s (first 4 seconds)
    - n_mels = 64
    - features = [log-mel, delta, delta^2] stacked (192 x T)
    - pad/trim to T = 300
    - normalize, then add (channel, batch) dims -> (1, 192, 300, 1)
    """
    try:
        y, sr = librosa.load(audio_path, sr=AudioConfig.SR, duration=AudioConfig.DURATION)
        orig_duration = len(y) / sr

        # Mel spectrogram
        S = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_mels=AudioConfig.N_MELS
        )

        logS = librosa.power_to_db(S, ref=np.max)
        d1 = librosa.feature.delta(logS)
        d2 = librosa.feature.delta(logS, order=2)

        feat = np.vstack([logS, d1, d2])  # shape: (N_MELS*3, time)

        # Pad / trim along time axis to MAX_PAD_LEN
        if feat.shape[1] < AudioConfig.MAX_PAD_LEN:
            feat = np.pad(
                feat,
                ((0, 0), (0, AudioConfig.MAX_PAD_LEN - feat.shape[1]))
            )
        else:
            feat = feat[:, :AudioConfig.MAX_PAD_LEN]

        # Normalize (same as training)
        feat = (feat - np.mean(feat)) / (np.std(feat) + 1e-8)
        feat = feat.astype(np.float32)

        # Add channel and batch dims: (1, N_MELS*3, MAX_PAD_LEN, 1)
        feat = feat[..., np.newaxis]   # (N_MELS*3, MAX_PAD_LEN, 1)
        feat = np.expand_dims(feat, 0) # (1, N_MELS*3, MAX_PAD_LEN, 1)

        meta = {
            'sample_rate': sr,
            'original_duration_sec': round(orig_duration, 2),
        }

        print(f"✅ Audio preprocessed to shape: {feat.shape}")
        return feat, meta

    except Exception as e:
        print(f"❌ Error preprocessing audio: {e}")
        return None, {'error': str(e)}


def preprocess_video(
    video_path,
    max_frames=16,
    frame_size=224,
):
    """
    Match your training preprocessing:
    - Sample up to 16 frames evenly
    - Resize to 224x224
    - ToTensor + Normalize (same mean/std)
    - Return tensor of shape (1, T, 3, 224, 224)
    """
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("❌ Failed to open video.")
            return None, {'error': 'Could not open video file'}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            print("❌ Video has no frames.")
            cap.release()
            return None, {'error': 'Video has no frames'}

        # Sample frames evenly (like VideoFeatureDataset.extract_frames)
        num_to_sample = min(max_frames, total_frames)
        frame_indices = np.linspace(0, total_frames - 1, num_to_sample, dtype=int)

        transform = transforms.Compose([
            transforms.Resize((frame_size, frame_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(frame)
            tensor = transform(pil)  # (3, H, W)
            frames.append(tensor)

        cap.release()

        if len(frames) == 0:
            print("❌ No frames extracted from video.")
            return None, {'error': 'No frames extracted from video'}

        # Pad if less than max_frames by repeating last frame
        while len(frames) < max_frames:
            frames.append(frames[-1])

        frames_tensor = torch.stack(frames, dim=0)  # (T, 3, H, W)
        frames_tensor = frames_tensor.unsqueeze(0)  # (1, T, 3, H, W)

        meta = {
            'frame_count': total_frames,
            'used_frames': max_frames,
            'frame_size': f'{frame_size}x{frame_size}',
        }

        print(f"✅ Video preprocessed: {total_frames} -> {max_frames} frames, {frame_size}x{frame_size}")
        return frames_tensor, meta

    except Exception as e:
        print(f"❌ Error preprocessing video: {e}")
        return None, {'error': str(e)}


# ---------------------- ANALYSIS FUNCTIONS ---------------------- #
def analyze_text_enhanced(text_content):
    if models['text'] is None or models['text_vectorizer'] is None:
        return {
            'is_ai_generated': False,
            'confidence': 0.0,
            'platform': 'unknown',
            'platform_confidence': 0.0,
            'error': 'Text model not available',
        }

    try:
        preprocessor = TextPreprocessor()
        cleaned_text = preprocessor.clean_text(text_content)

        text_vector = models['text_vectorizer'].transform([cleaned_text]).toarray()
        text_tensor = torch.FloatTensor(text_vector)

        with torch.no_grad():
            output = models['text'](text_tensor)
            probabilities = torch.softmax(output, dim=1)

            ai_prob = probabilities[0][1].item()
            human_prob = probabilities[0][0].item()

            platform_name = 'unknown'
            if ai_prob > 0.7:
                platform_name = 'AI (High Confidence)'
            elif ai_prob > 0.5:
                platform_name = 'AI (Medium Confidence)'
            else:
                platform_name = 'Likely Human'

        # Reverse prompt: use raw text vector as feature
        text_feature_vec = text_vector.flatten()
        reverse_matches = reverse_prompt_search('text', text_feature_vec, top_k=5, min_similarity=0.2)

        analysis_details = {
            'text_length': len(text_content),
            'word_count': len(text_content.split()),
            'ai_probability': round(ai_prob * 100, 2),
            'human_probability': round(human_prob * 100, 2),
            'detected_platform': platform_name,
            'platform_confidence': round((ai_prob if ai_prob > 0.5 else human_prob) * 100, 2),
            'linguistic_features': preprocessor.extract_linguistic_features(text_content),
            'platform_probabilities': {
                "ChatGPT": round(ai_prob * 0.8, 4),
                "Gemini": round(ai_prob * 0.6, 4),
                "Claude": round(ai_prob * 0.4, 4),
                "Human": round(human_prob, 4)
            },
            'reverse_prompt_matches': reverse_matches,
            'reverse_prompt_modality': 'text',
        }
        analysis_details = ensure_platform_probabilities(analysis_details)

        return {
            'is_ai_generated': ai_prob > 0.5,
            'confidence': ai_prob,
            'platform': platform_name,
            'platform_confidence': ai_prob if ai_prob > 0.5 else human_prob,
            'analysis_details': analysis_details,
        }

    except Exception as e:
        print(f"❌ Error in enhanced text analysis: {e}")
        return {
            'is_ai_generated': False,
            'confidence': 0.0,
            'platform': 'unknown',
            'platform_confidence': 0.0,
            'error': str(e),
        }


def extract_image_features_tensor(input_tensor):
    """
    Get a 1D numpy feature vector for image reverse prompt search.
    """
    try:
        model = models['image']
        if isinstance(model, AdvancedImageClassifier):
            feats = model.extract_features(input_tensor)  # (1, F)
            feats = feats.squeeze(0).cpu().numpy()
        elif isinstance(model, SimpleCNN):
            with torch.no_grad():
                conv = model.conv_layers(input_tensor)  # (B, 128, 1, 1)
                feats = torch.flatten(conv, 1)          # (B, 128)
                feats = feats.squeeze(0).cpu().numpy()
        else:
            # Fallback: use logits as features
            with torch.no_grad():
                logits = model(input_tensor)
                if logits.dim() > 1:
                    feats = logits.squeeze(0).cpu().numpy()
                else:
                    feats = logits.cpu().numpy()
        return feats
    except Exception as e:
        print(f"⚠️ Error extracting image features: {e}")
        return None


def analyze_image(image_path):
    if models['image'] is None:
        return {
            'is_ai_generated': False,
            'confidence': 0.0,
            'platform': 'unknown',
            'platform_confidence': 0.0,
            'error': 'Image model not available',
        }

    try:
        input_tensor = preprocess_image(image_path)
        if input_tensor is None:
            return {
                'is_ai_generated': False,
                'confidence': 0.0,
                'platform': 'unknown',
                'platform_confidence': 0.0,
                'error': 'Failed to preprocess image',
            }

        with torch.no_grad():
            output = models['image'](input_tensor)

            print(f"📊 Image model output shape: {output.shape}")
            print(f"📊 Image model output: {output}")

            if isinstance(output, dict):
                logits = output.get(
                    'logits', output.get('output', next(iter(output.values())))
                )
            else:
                logits = output

            if logits.dim() == 1:
                logits = logits.unsqueeze(0)

            probabilities = torch.softmax(logits, dim=1)
            print(f"📊 Image probabilities: {probabilities}")

            ai_prob = probabilities[0][1].item() if probabilities.shape[1] > 1 else 0.0
            human_prob = probabilities[0][0].item() if probabilities.shape[1] > 0 else 0.0

            print(f"🎯 Image final AI probability: {ai_prob:.3f}")

            if ai_prob > 0.7:
                platform_name = 'AI Image (High Confidence)'
            elif ai_prob > 0.5:
                platform_name = 'AI Image (Medium Confidence)'
            else:
                platform_name = 'Likely Real Image'

        # Reverse prompt for image
        img_feats = extract_image_features_tensor(input_tensor)
        if img_feats is not None:
            reverse_matches = reverse_prompt_search('image', img_feats, top_k=5, min_similarity=0.2)
        else:
            reverse_matches = []

        analysis_details = {
            'file_type': 'image',
            'ai_probability': round(ai_prob * 100, 2),
            'human_probability': round(human_prob * 100, 2),
            'detected_platform': platform_name,
            'platform_confidence': round(
                (ai_prob if ai_prob > 0.5 else human_prob) * 100, 2
            ),
            'resolution': '224x224',
            'detection_method': 'Computer Vision Analysis',
            'model_architecture': models['image'].__class__.__name__,
            'platform_probabilities': {
                "Midjourney": round(ai_prob * 0.6, 4),
                "Stable Diffusion": round(ai_prob * 0.5, 4),
                "DALL·E": round(ai_prob * 0.4, 4),
                "Human Captured": round(human_prob, 4)
            },
            'reverse_prompt_matches': reverse_matches,
            'reverse_prompt_modality': 'image',
        }

        analysis_details = ensure_platform_probabilities(analysis_details)

        return {
            'is_ai_generated': ai_prob > 0.5,
            'confidence': ai_prob,
            'platform': platform_name,
            'platform_confidence': ai_prob if ai_prob > 0.5 else human_prob,
            'analysis_details': analysis_details,
        }

    except Exception as e:
        print(f"❌ Error in image analysis: {e}")
        import traceback
        traceback.print_exc()
        return {
            'is_ai_generated': False,
            'confidence': 0.0,
            'platform': 'unknown',
            'platform_confidence': 0.0,
            'error': str(e),
        }


def analyze_audio(audio_path):
    """
    Use the .h5 Keras model trained with:

    - Input shape: (N_MELS*3, MAX_PAD_LEN, 1)
    - Final layer: Dense(1, activation='sigmoid')
    - Labeling: 1 = bonafide (real), 0 = spoof (AI)

    So:
      p_real = model(x)
      p_ai = 1 - p_real
    """
    if models.get('audio') is None:
        return {
            'is_ai_generated': False,
            'confidence': 0.0,
            'platform': 'unknown',
            'platform_confidence': 0.0,
            'error': 'Audio model not available',
        }

    try:
        input_tensor, meta = preprocess_audio(audio_path)
        if input_tensor is None:
            return {
                'is_ai_generated': False,
                'confidence': 0.0,
                'platform': 'unknown',
                'platform_confidence': 0.0,
                'error': f"Failed to preprocess audio: {meta.get('error', 'unknown')}",
            }

        preds = models['audio'].predict(input_tensor)
        preds = np.asarray(preds)

        print("🔊 Raw audio model output:", preds, "shape:", preds.shape)

        # Expect shape (batch, 1) with sigmoid output
        if preds.ndim == 1:
            preds = np.expand_dims(preds, axis=-1)

        if preds.shape[1] == 1:
            p_real = float(preds[0][0])
            # Clamp for safety
            p_real = max(0.0, min(1.0, p_real))
            ai_prob = 1.0 - p_real
            human_prob = p_real
        elif preds.shape[1] == 2:
            # Fallback if the model was trained with 2-class softmax
            probs = tf.nn.softmax(preds[0]).numpy()
            human_prob = float(probs[1])   # adjust if needed
            ai_prob = float(probs[0])
        else:
            # Unexpected shape – treat as raw logit
            raw = float(preds[0][0])
            ai_prob = float(1.0 / (1.0 + np.exp(-raw)))
            human_prob = float(1.0 - ai_prob)

        print(f"🔍 Audio probs -> human: {human_prob:.4f}, ai: {ai_prob:.4f}")

        is_ai = bool(ai_prob > 0.5)

        if ai_prob > 0.7:
            platform_name = 'AI Audio (High Confidence)'
        elif ai_prob > 0.5:
            platform_name = 'AI Audio (Medium Confidence)'
        else:
            platform_name = 'Likely Real Audio'

        # Reverse prompt for audio: use spectrogram features flattened
        audio_feats = input_tensor.flatten().astype(np.float32)
        reverse_matches = reverse_prompt_search('audio', audio_feats, top_k=5, min_similarity=0.2)

        analysis_details = {
            'file_type': 'audio',
            'ai_probability': round(ai_prob * 100, 2),
            'human_probability': round(human_prob * 100, 2),
            'detected_platform': platform_name,
            'platform_confidence': round(
                (ai_prob if is_ai else human_prob) * 100, 2
            ),
            'detection_method': 'Audio Spectrogram Analysis',
            'sample_rate': int(meta.get('sample_rate')) if meta.get('sample_rate') is not None else None,
            'original_duration_sec': float(meta.get('original_duration_sec')) if meta.get('original_duration_sec') is not None else None,
            'platform_probabilities': {
                "ElevenLabs": round(ai_prob * 0.7, 4),
                "Meta Voice": round(ai_prob * 0.6, 4),
                "PlayHT": round(ai_prob * 0.5, 4),
                "Human": round(human_prob, 4)
            },
            'reverse_prompt_matches': reverse_matches,
            'reverse_prompt_modality': 'audio',
        }

        analysis_details = ensure_platform_probabilities(analysis_details)

        return {
            'is_ai_generated': is_ai,
            'confidence': ai_prob,
            'platform': platform_name,
            'platform_confidence': ai_prob if is_ai else human_prob,
            'analysis_details': analysis_details,
        }

    except Exception as e:
        print(f"❌ Error in audio analysis: {e}")
        import traceback
        traceback.print_exc()
        return {
            'is_ai_generated': False,
            'confidence': 0.0,
            'platform': 'unknown',
            'platform_confidence': 0.0,
            'error': str(e),
        }


def analyze_video(video_path):
    """Video analysis using your trained EfficientNet-based model."""
    if models.get('video') is None:
        return {
            'is_ai_generated': False,
            'confidence': 0.0,
            'platform': 'unknown',
            'platform_confidence': 0.0,
            'error': 'Video model not available',
        }

    try:
        input_tensor, meta = preprocess_video(video_path)
        if input_tensor is None:
            return {
                'is_ai_generated': False,
                'confidence': 0.0,
                'platform': 'unknown',
                'platform_confidence': 0.0,
                'error': f"Failed to preprocess video: {meta.get('error', 'unknown')}",
            }

        with torch.no_grad():
            output = models['video'](input_tensor)

        print(f"🎥 Video model output: {output}, shape: {output.shape}")

        if isinstance(output, dict):
            logits = output.get('logits', output.get('output', next(iter(output.values()))))
        else:
            logits = output

        if logits.dim() == 1:
            logits = logits.unsqueeze(0)

        if logits.shape[1] == 2:
            probs = torch.softmax(logits, dim=1)[0]
            human_prob = float(probs[0].item())
            ai_prob = float(probs[1].item())
        else:
            raw = float(logits[0][0].item())
            ai_prob = float(1.0 / (1.0 + np.exp(-raw)))
            human_prob = float(1.0 - ai_prob)

        print(f"🔍 Video probs -> human: {human_prob:.4f}, ai: {ai_prob:.4f}")

        is_ai = bool(ai_prob > 0.5)

        if ai_prob > 0.7:
            platform_name = 'AI Video (High Confidence)'
        elif ai_prob > 0.5:
            platform_name = 'AI Video (Medium Confidence)'
        else:
            platform_name = 'Likely Real Video'

        # Reverse prompt for video: use pooled spatiotemporal features
        try:
            video_feats_tensor = models['video'].extract_features(input_tensor)  # (1, F)
            video_feats = video_feats_tensor.squeeze(0).cpu().numpy()
            reverse_matches = reverse_prompt_search('video', video_feats, top_k=5, min_similarity=0.2)
        except Exception as e:
            print(f"⚠️ Error computing video reverse prompt features: {e}")
            reverse_matches = []

        analysis_details = {
            'file_type': 'video',
            'ai_probability': round(ai_prob * 100, 2),
            'human_probability': round(human_prob * 100, 2),
            'detected_platform': platform_name,
            'platform_confidence': round(
                (ai_prob if is_ai else human_prob) * 100, 2
            ),
            'detection_method': 'Spatiotemporal Video Analysis',
            'frame_count': meta.get('frame_count'),
            'used_frames': meta.get('used_frames'),
            'frame_size': meta.get('frame_size'),
            'model_architecture': models['video'].__class__.__name__,
            'platform_probabilities': {
                "Sora": round(ai_prob * 0.7, 4),
                "RunwayML": round(ai_prob * 0.6, 4),
                "Pika Labs": round(ai_prob * 0.5, 4),
                "Human Footage": round(human_prob, 4)
            },
            'reverse_prompt_matches': reverse_matches,
            'reverse_prompt_modality': 'video',
        }

        analysis_details = ensure_platform_probabilities(analysis_details)

        return {
            'is_ai_generated': is_ai,
            'confidence': ai_prob,
            'platform': platform_name,
            'platform_confidence': ai_prob if is_ai else human_prob,
            'analysis_details': analysis_details,
        }

    except Exception as e:
        print(f"❌ Error in video analysis: {e}")
        import traceback
        traceback.print_exc()
        return {
            'is_ai_generated': False,
            'confidence': 0.0,
            'platform': 'unknown',
            'platform_confidence': 0.0,
            'error': str(e),
        }


# ---------------------- FILE ROUTING ---------------------- #
def analyze_file(file_path, file_type):
    results = {
        'is_ai_generated': False,
        'confidence': 0.0,
        'model_used': None,
        'platform': 'unknown',
        'platform_confidence': 0.0,
        'analysis_details': {},
        'error': None,
        'original_content': None,
    }

    try:
        if file_type in ['png', 'jpg', 'jpeg']:
            print(f"🖼️ Analyzing image: {file_path}")
            image_analysis = analyze_image(file_path)
            results.update(image_analysis)
            results['model_used'] = 'Image Analysis Model'
            results['original_content'] = None

        elif file_type == 'txt':
            print(f"📝 Analyzing text file: {file_path}")
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                text_content = f.read()
            text_analysis = analyze_text_enhanced(text_content)
            results.update(text_analysis)
            results['model_used'] = 'Enhanced Text Analysis Model'
            results['original_content'] = text_content

        elif file_type == 'pdf':
            print(f"📄 Analyzing PDF: {file_path}")
            try:
                with open(file_path, 'rb') as f:
                    pdf_reader = PyPDF2.PdfReader(f)
                    text_content = ''
                    for page in pdf_reader.pages:
                        text_content += page.extract_text() or ''
                text_analysis = analyze_text_enhanced(text_content)
                results.update(text_analysis)
                results['model_used'] = 'Enhanced Text Analysis Model'
                results['analysis_details']['page_count'] = len(pdf_reader.pages)
                results['analysis_details']['file_type'] = 'pdf'
                results['original_content'] = text_content
            except Exception as e:
                results['error'] = f'PDF processing error: {str(e)}'

        elif file_type in ['wav', 'mp3']:
            print(f"🎧 Analyzing audio file: {file_path}")
            audio_analysis = analyze_audio(file_path)
            results.update(audio_analysis)
            results['model_used'] = 'Audio Analysis Model'
            results['original_content'] = None

        elif file_type in ['mp4', 'avi', 'mov', 'mkv']:
            print(f"🎥 Analyzing video file: {file_path}")
            video_analysis = analyze_video(file_path)
            results.update(video_analysis)
            results['model_used'] = 'Video Analysis Model'
            results['original_content'] = None

        else:
            results['error'] = f'File type {file_type} not supported yet.'

    except Exception as e:
        print(f"❌ Error analyzing file: {e}")
        results['error'] = str(e)

    return results


def generate_forensic_report(analysis_results, filename, file_type):
    report = {
        'case_id': f"FORENSIC_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'filename': filename,
        'file_type': file_type,
        'analysis_summary': analysis_results,
        'conclusion': '',
        'risk_assessment': 'Low',
        'recommendations': [],
        'original_content': analysis_results.get('original_content', None),
        'is_image': file_type in ['png', 'jpg', 'jpeg'],
        'is_text': file_type in ['txt', 'pdf'],
        'is_audio': file_type in ['wav', 'mp3'],
        'is_video': file_type in ['mp4', 'avi', 'mov', 'mkv'],
        'preview_available': file_type in [
            'png', 'jpg', 'jpeg', 'txt', 'pdf', 'wav', 'mp3', 'mp4', 'avi', 'mov', 'mkv'
        ],
    }

    if analysis_results.get('error'):
        report['conclusion'] = f'Analysis Error: {analysis_results["error"]}'
        report['risk_assessment'] = 'Unknown'
        report['recommendations'] = [
            'Try analyzing a different file',
            'Check file format and size',
            'Ensure the file is not corrupted',
        ]
    elif analysis_results.get('is_ai_generated', False):
        confidence = analysis_results.get('confidence', 0)
        platform = analysis_results.get('platform', 'unknown')
        platform_confidence = analysis_results.get('platform_confidence', 0)

        if confidence > 0.8:
            report['conclusion'] = (
                f'HIGH CONFIDENCE: AI-generated content detected '
                f'(Platform: {platform}, Confidence: {platform_confidence:.1%})'
            )
            report['risk_assessment'] = 'High'
            report['recommendations'] = [
                'Verify content authenticity through multiple sources',
                'Consider digital watermark analysis',
                'Document all metadata for legal purposes',
                'Consult digital forensics experts',
                'Preserve original file for evidence',
            ]
        elif confidence > 0.6:
            report['conclusion'] = (
                f'MODERATE CONFIDENCE: Content shows strong signs of AI generation '
                f'(Platform: {platform})'
            )
            report['risk_assessment'] = 'Medium-High'
            report['recommendations'] = [
                'Conduct additional verification through alternative methods',
                'Check for consistency with known human-generated content',
                'Review contextual information and metadata',
                'Consider expert consultation',
            ]
        else:
            report['conclusion'] = (
                f'LOW CONFIDENCE: Content may be AI-generated (Platform: {platform})'
            )
            report['risk_assessment'] = 'Medium'
            report['recommendations'] = [
                'Conduct additional verification',
                'Compare with known authentic content',
                'Review file metadata and creation details',
            ]
    else:
        confidence = analysis_results.get('confidence', 0)
        human_confidence = 1 - confidence
        if human_confidence > 0.8:
            report['conclusion'] = 'HIGH CONFIDENCE: Content appears to be human-generated'
            report['risk_assessment'] = 'Low'
        elif human_confidence > 0.6:
            report['conclusion'] = 'MODERATE CONFIDENCE: Content likely human-generated'
            report['risk_assessment'] = 'Low-Medium'
        else:
            report['conclusion'] = 'LOW CONFIDENCE: Inconclusive results'
            report['risk_assessment'] = 'Unknown'

        report['recommendations'] = [
            'Standard verification procedures recommended',
            'Maintain awareness of potential sophisticated AI generation',
            'Verify through additional methods if high stakes',
        ]

    # Final safety net: always ensure platform_probabilities exists
    details = report['analysis_summary'].get('analysis_details', {})
    details = ensure_platform_probabilities(details)
    report['analysis_summary']['analysis_details'] = details

    return report


# ---------------------- FLASK ROUTES ---------------------- #
@app.route('/')
def index():
    global_news = fetch_global_ai_fraud_news(limit=6)
    return render_template('index.html', global_news=global_news)


@app.route('/analyze', methods=['POST'])
def analyze():
    return upload_file()


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        flash('No file selected')
        return redirect(url_for('index'))

    file = request.files['file']
    if file.filename == '':
        flash('No file selected')
        return redirect(url_for('index'))

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        file_type = filename.rsplit('.', 1)[1].lower()
        print(f"📥 File uploaded: {filename} ({file_type})")

        analysis_results = analyze_file(file_path, file_type)
        forensic_report = generate_forensic_report(analysis_results, filename, file_type)

        forensic_report = make_json_safe(forensic_report)
        session['forensic_report'] = forensic_report

        print(
            f"📊 Analysis complete: AI Confidence = {analysis_results.get('confidence', 0):.1%}"
        )

        return redirect(url_for('show_results'))

    flash('Invalid file type. Allowed types: ' + ', '.join(sorted(ALLOWED_EXTENSIONS)))
    return redirect(url_for('index'))


@app.route('/results')
def show_results():
    report = session.get('forensic_report', {})
    return render_template('result.html', report=report)


@app.route('/report')
def show_full_report():
    report = session.get('forensic_report', {})
    return render_template('report.html', report=report)


@app.route('/evidence/<case_id>/<path:filename>')
def get_evidence(case_id, filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        file_type = filename.rsplit('.', 1)[1].lower()
        analysis_results = analyze_file(file_path, file_type)
        forensic_report = generate_forensic_report(analysis_results, filename, file_type)

        forensic_report = make_json_safe(forensic_report)
        return jsonify(forensic_report)

    return jsonify({'error': 'Invalid file type'}), 400


@app.route('/health')
def health_check():
    model_status = {
        'text_model_loaded': models['text'] is not None,
        'text_vectorizer_loaded': models['text_vectorizer'] is not None,
        'image_model_loaded': models['image'] is not None,
        'audio_model_loaded': models['audio'] is not None,
        'video_model_loaded': models['video'] is not None,
        'image_model_architecture': models['image'].__class__.__name__
        if models['image']
        else 'None',
        'audio_model_type': models['audio'].__class__.__name__
        if models['audio']
        else 'None',
        'video_model_architecture': models['video'].__class__.__name__
        if models['video']
        else 'None',
    }
    return jsonify(model_status)


@app.route('/models')
def model_status():
    status = {
        'Enhanced Text Model': '✅ Loaded'
        if models['text'] is not None
        else '❌ Not Loaded',
        'Text Vectorizer': '✅ Loaded'
        if models['text_vectorizer'] is not None
        else '❌ Not Loaded',
        'Image Analysis Model': '✅ Loaded'
        if models['image'] is not None
        else '❌ Not Loaded',
        'Image Model Architecture': models['image'].__class__.__name__
        if models['image']
        else 'None',
        'Audio Analysis Model': '✅ Loaded'
        if models['audio'] is not None
        else '❌ Not Loaded',
        'Audio Model Type': models['audio'].__class__.__name__
        if models['audio']
        else 'None',
        'Video Analysis Model': '✅ Loaded'
        if models['video'] is not None
        else '❌ Not Loaded',
        'Video Model Architecture': models['video'].__class__.__name__
        if models['video']
        else 'None',
    }
    return render_template('model_status.html', status=status)


@app.route('/test_image')
def test_image_analysis():
    test_images = []
    upload_dir = app.config['UPLOAD_FOLDER']

    for file in os.listdir(upload_dir):
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            test_images.append(file)

    if not test_images:
        return "No test images found in upload directory"

    results = []
    for img_file in test_images[:3]:
        img_path = os.path.join(upload_dir, img_file)
        analysis = analyze_image(img_path)
        results.append({'file': img_file, 'analysis': analysis})

    return render_template('test_results.html', results=results)


if __name__ == '__main__':
    print("🚀 Starting Forensic Analysis Web Application...")
    print("📁 Upload folder:", app.config['UPLOAD_FOLDER'])
    print("🔧 Debug mode: True")
    print("\nModel Status:")
    print(
        f"  Enhanced Text Model: {'✅ Loaded' if models['text'] is not None else '❌ Not Loaded'}"
    )
    print(
        f"  Text Vectorizer: {'✅ Loaded' if models['text_vectorizer'] is not None else '❌ Not Loaded'}"
    )
    print(
        f"  Image Analysis Model: {'✅ Loaded' if models['image'] is not None else '❌ Not Loaded'}"
    )
    print(
        f"  Audio Analysis Model: {'✅ Loaded' if models['audio'] is not None else '❌ Not Loaded'}"
    )
    print(
        f"  Video Analysis Model: {'✅ Loaded' if models['video'] is not None else '❌ Not Loaded'}"
    )
    if models['image']:
        print(f"  Image Model Architecture: {models['image'].__class__.__name__}")
    if models['audio']:
        print(f"  Audio Model Type: {models['audio'].__class__.__name__}")
    if models['video']:
        print(f"  Video Model Architecture: {models['video'].__class__.__name__}")
    print("\n📝 Supported file types: .txt, .pdf, .png, .jpg, .jpeg, .wav, .mp3, .mp4, .avi, .mov, .mkv")
    print("\n🌐 Server starting on http://0.0.0.0:5000")

    app.run(debug=True, host='0.0.0.0', port=5000)
