"""
ONNX Model Export and High-Performance Inference Runner.
Exports PyTorch EfficientNet-B0 and DeBERTa-v3 models into optimized ONNX graph format
for deployment with ONNXRuntime (Python and C++).
"""

import os
import sys
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import torch

logger = logging.getLogger(__name__)

EXPORT_DIR = Path(__file__).resolve().parent.parent / "exported_models"


def export_image_model_to_onnx(
    model: torch.nn.Module,
    output_path: Optional[str] = None,
    opset_version: int = 17,
    batch_size: int = 1
) -> str:
    """
    Exports EfficientNet-B0 PyTorch model to ONNX with dynamic batch size.
    Input: [batch_size, 3, 224, 224]
    Output: [batch_size, 2] (logits for [Real, AI-Generated])
    """
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = str(EXPORT_DIR / "efficientnet_b0_deepfake.onnx")

    model.eval()
    dummy_input = torch.randn(batch_size, 3, 224, 224, requires_grad=False)

    dynamic_axes = {
        "input_images": {0: "batch_size"},
        "logits": {0: "batch_size"}
    }

    logger.info(f"Exporting EfficientNet-B0 to ONNX: {output_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input_images"],
        output_names=["logits"],
        dynamic_axes=dynamic_axes
    )
    logger.info(f"Successfully exported image model to {output_path}")
    return output_path


def export_text_model_to_onnx(
    model: torch.nn.Module,
    output_path: Optional[str] = None,
    opset_version: int = 17,
    max_seq_len: int = 128
) -> str:
    """
    Exports DeBERTa text model to ONNX with dynamic batch size.
    Input: input_ids [batch_size, seq_len], attention_mask [batch_size, seq_len]
    Output: logits [batch_size, 2]
    """
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = str(EXPORT_DIR / "deberta_deepfake_text.onnx")

    model.eval()
    dummy_input_ids = torch.randint(0, 1000, (1, max_seq_len), dtype=torch.long)
    dummy_attention_mask = torch.ones((1, max_seq_len), dtype=torch.long)

    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size"}
    }

    try:
        torch.onnx.export(
            model,
            (dummy_input_ids, dummy_attention_mask),
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes
        )
        logger.info(f"Successfully exported text model to {output_path}")
        return output_path
    except Exception as e:
        logger.warning(f"Could not export text model directly: {e}")
        return ""


class ONNXImageInferenceEngine:
    """
    Blazing fast ONNXRuntime image inference engine with CPU/CUDA/CoreML execution providers.
    """

    def __init__(self, onnx_model_path: str):
        self.onnx_model_path = onnx_model_path
        self.session = None

        try:
            import onnxruntime as ort
            providers = ["CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
            available = [p for p in providers if p in ort.get_available_providers()]
            self.session = ort.InferenceSession(onnx_model_path, providers=available)
            logger.info(f"ONNXRuntime initialized with providers: {available}")
        except Exception as e:
            logger.warning(f"ONNXRuntime session creation failed ({e}).")

    def predict(self, np_preprocessed_image: Any) -> Dict[str, float]:
        """Runs forward inference on a normalized [1, 3, 224, 224] numpy array."""
        if self.session is None:
            raise RuntimeError("ONNX session not initialized.")

        input_name = self.session.get_inputs()[0].name
        raw_outputs = self.session.run(None, {input_name: np_preprocessed_image.astype("float32")})
        logits = raw_outputs[0][0]

        # Softmax
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)

        return {
            "real_probability": float(probs[0]),
            "fake_probability": float(probs[1])
        }
