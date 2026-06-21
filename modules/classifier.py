"""
ONNX disease classifier — primary diagnosis path.

Runs a fine-tuned MobileNetV2 head exported as ONNX to classify crop disease
from a photo. Faster and more accurate than the vision LLM fallback (PhotoModule).

Model files live in models/<crop>.onnx (+ models/<crop>.onnx.data for weight shard).
If the model file is absent, classify() returns available=False and main.py
falls back to PhotoModule.

Label order: alphabetical sort of training folder names (ImageFolder convention).
See CROP_LABELS below — must stay in sync with train/fine_tune.py LABELS dict.
"""

import io
from pathlib import Path

import numpy as np

from .base import BaseModule, ModuleContext

# Labels must match ImageFolder sorted folder order (alphabetical) used during training.
# Folder name in combined_7class dataset → display label shown to farmers:
#   Alternaria        → Alternaria Fruit Spot
#   Anthracnose       → Anthracnose          (includes Colletotrichum spp from Halabja dataset)
#   Bacterial_Blight  → Bacterial Blight
#   Cercospora        → Cercospora Fruit Spot
#   Ectomyelois       → Fruit Borer
#   Healthy           → Healthy              (Kaggle + Halabja merged)
#   Sunburn           → Sunburn
CROP_LABELS: dict[str, list[str]] = {
    "pomegranate": [
        "Alternaria Fruit Spot",
        "Anthracnose",
        "Bacterial Blight",
        "Cercospora Fruit Spot",
        "Fruit Borer",
        "Healthy",
        "Sunburn",
    ],
}

# ImageNet normalisation constants — must match the transforms used in fine_tune.py.
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Uncertainty gates: either condition alone triggers an "unrecognised disease" warning.
# Healthy known diseases score conf ≈ 0.97–1.00; 0.65 is a conservative safety floor.
# Normalised entropy > 0.50 means probability mass is too spread to trust the top class.
_CONF_THRESHOLD    = 0.65
_ENTROPY_THRESHOLD = 0.50   # fraction of maximum possible entropy (0 = certain, 1 = uniform)


def _softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax — subtract max before exp to avoid overflow."""
    e = np.exp(x - x.max())
    return e / e.sum()


def _norm_entropy(probs: np.ndarray) -> float:
    """
    Normalised Shannon entropy of a probability vector, in [0, 1].
    0 = all probability on one class (certain).
    1 = uniform distribution across all classes (maximally uncertain).
    Used alongside confidence to detect out-of-distribution inputs.
    """
    n   = len(probs)
    eps = 1e-9
    H   = -float(np.sum(probs * np.log(probs + eps)))
    return H / np.log(n)


class ClassifierModule(BaseModule):
    """
    Runs a fine-tuned ONNX model (MobileNetV2 head) to classify crop disease from a photo.
    Sessions are lazy-loaded per crop and cached for the server lifetime.
    Falls back gracefully (available=False) if the model file is missing.
    """
    name = "classifier"

    def __init__(self, model_dir: str = "models"):
        self._model_dir = Path(model_dir)
        self._sessions: dict[str, object] = {}   # crop name → onnxruntime.InferenceSession

    def _load(self, crop: str):
        """
        Lazy-load and cache the ONNX InferenceSession for a crop.
        Returns None (without raising) if the model file doesn't exist yet.
        """
        if crop in self._sessions:
            return self._sessions[crop]

        model_path = self._model_dir / f"{crop}.onnx"
        if not model_path.exists():
            return None

        try:
            import onnxruntime as ort
            session = ort.InferenceSession(
                str(model_path),
                providers=["CPUExecutionProvider"],
            )
            self._sessions[crop] = session
            return session
        except Exception:
            return None

    def _preprocess(self, image_bytes: bytes) -> np.ndarray:
        """
        Decode image bytes → resize to 224×224 → normalise with ImageNet stats
        → return a (1, 3, 224, 224) float32 array ready for ONNX inference.
        """
        from PIL import Image
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((224, 224))
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = (arr - _MEAN) / _STD
        return arr.transpose(2, 0, 1)[np.newaxis]   # HWC → CHW → add batch dim

    async def classify(self, image_bytes: bytes, crop: str) -> ModuleContext:
        """
        Run ONNX inference on the image and return a ModuleContext with the top
        prediction, confidence, normalised entropy, and top-3 alternatives.

        Uncertain flag is set when conf < _CONF_THRESHOLD OR entropy > _ENTROPY_THRESHOLD.
        The inference prompt uses this flag to avoid giving a confident recommendation
        on out-of-distribution inputs.
        """
        session = self._load(crop)
        if session is None:
            return ModuleContext(
                module_name=self.name,
                available=False,
                summary=f"Classifier: no trained model for '{crop}' yet — run train/fine_tune.py",
                detail={"model_missing": True},
            )

        try:
            arr     = self._preprocess(image_bytes)
            inp     = session.get_inputs()[0].name
            logits  = session.run(None, {inp: arr})[0][0]
            probs   = _softmax(logits)
            top_idx = int(probs.argmax())
            labels  = CROP_LABELS.get(crop, [f"Class {i}" for i in range(len(probs))])
            label   = labels[top_idx] if top_idx < len(labels) else f"Class {top_idx}"
            conf    = float(probs[top_idx])

            top3 = sorted(
                [(labels[i] if i < len(labels) else f"Class {i}", float(probs[i]))
                 for i in range(len(probs))],
                key=lambda x: -x[1],
            )[:3]

            entropy   = _norm_entropy(probs)
            uncertain = conf < _CONF_THRESHOLD or entropy > _ENTROPY_THRESHOLD

            if uncertain:
                summary = (
                    f"Classifier: unrecognised condition — closest match '{label}' "
                    f"({conf:.0%} confidence, entropy {entropy:.2f}). "
                    f"May be a disease outside the model's training. "
                    f"Advise farmer to consult a local agricultural expert."
                )
            else:
                summary = f"Classifier: {label} ({conf:.0%} confidence)"

            return ModuleContext(
                module_name=self.name,
                available=True,
                summary=summary,
                detail={
                    "condition":  label,
                    "confidence": conf,
                    "entropy":    round(entropy, 3),
                    "uncertain":  uncertain,
                    "top3":       top3,
                },
            )
        except Exception as e:
            return ModuleContext(
                module_name=self.name, available=False,
                summary=f"Classifier error: {e}",
            )

    async def get_context(self, crop: str, location: str, date: str) -> ModuleContext:
        """Satisfies the BaseModule contract — real entry point is classify(image_bytes, crop)."""
        return ModuleContext(
            module_name=self.name, available=False,
            summary="Classifier: no image provided",
        )
