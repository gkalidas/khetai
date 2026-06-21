"""
Photo analysis module — fallback vision LLM when no ONNX model is available.

Used only when ClassifierModule cannot find a trained .onnx model for the crop.
Sends the image to a LLaVA-style vision model via Ollama and returns a free-text
diagnosis which is then passed to inference.run() as part of the context block.

When the ONNX classifier IS available, this module is skipped entirely.
"""

import httpx
from config import OLLAMA_URL, VISION_MODEL, VISION_TIMEOUT
from .base import BaseModule, ModuleContext


class PhotoModule(BaseModule):
    """
    Vision LLM-based crop diagnosis — fallback when no trained ONNX classifier exists.
    Uses a LLaVA-style model (configurable via VISION_MODEL env var).
    """
    name = "photo"

    async def analyze(self, image_b64: str, crop: str) -> ModuleContext:
        """
        Send a base64-encoded image to the vision LLM and return its free-text diagnosis
        wrapped in a ModuleContext. The raw text goes directly into the inference prompt.
        Raises httpx exceptions on network/model failure.
        """
        prompt = (
            f"You are an expert agricultural scientist specializing in {crop} cultivation.\n"
            f"Analyze this photo of a {crop} plant or fruit carefully.\n\n"
            "Identify:\n"
            "1. The specific disease, condition, or health status visible\n"
            "2. Severity: healthy / mild / moderate / severe\n"
            "3. Affected parts: leaf / fruit / stem / root / whole plant\n"
            "4. Confidence: high / medium / low\n"
            "5. Key visual symptoms you can see\n\n"
            "Be specific and concise. If the plant looks healthy, say so clearly."
        )
        payload = {
            "model":  VISION_MODEL,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=VISION_TIMEOUT) as client:
            r = await client.post(f"{OLLAMA_URL}/api/generate", json=payload)
            r.raise_for_status()
            diagnosis = r.json()["response"].strip()

        return ModuleContext(
            module_name=self.name,
            available=True,
            summary=f"Visual diagnosis: {diagnosis}",
            detail={"raw_diagnosis": diagnosis},
        )

    async def get_context(self, crop: str, location: str, date: str) -> ModuleContext:
        """Satisfies the BaseModule contract — real entry point is analyze(image_b64, crop)."""
        return ModuleContext(
            module_name=self.name,
            available=False,
            summary="No image provided",
        )
