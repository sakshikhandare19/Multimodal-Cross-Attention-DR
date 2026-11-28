"""
Model loading and prediction for the app. PyTorch is imported inside the functions so the rest of
the app (and its tests) can be used without it.
"""
import os

import numpy as np

MODELS = ["image_only", "simple_fusion", "cross_attention", "clinical_only"]
MODEL_LABELS = {
    "image_only": "Image only",
    "simple_fusion": "Image + clinical (simple fusion)",
    "cross_attention": "Image + clinical (cross-attention)",
    "clinical_only": "Clinical only",
}
GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
IMAGE_SIZE = 224


def available_models(outputs_dir="outputs"):
    return [m for m in MODELS if os.path.exists(os.path.join(outputs_dir, f"{m}_best.pt"))]


def pick_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_models(names, clinical_dim, outputs_dir="outputs"):
    """Returns ({name: model in eval mode}, device)."""
    import torch
    from models import get_model

    device = pick_device()
    loaded = {}
    for name in names:
        model = get_model(name, clinical_dim, 5).to(device)
        state = torch.load(os.path.join(outputs_dir, f"{name}_best.pt"), map_location=device)
        model.load_state_dict(state)
        model.eval()
        loaded[name] = model
    return loaded, device


def prepare_image(image_bytes):
    """Same steps as training (dataset.py): RGB, resize to 224x224, scale to 0-1, channels first."""
    import cv2
    import torch

    decoded = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("That file could not be read as an image. Please upload a JPG or PNG fundus photo.")
    rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0)


def predict(models, device, image_tensor, clinical_vector):
    """{model name: array of 5 probabilities (grades 0-4)}"""
    import torch

    clin = torch.from_numpy(np.asarray(clinical_vector, dtype=np.float32)).unsqueeze(0).to(device)
    img = image_tensor.to(device)
    probs = {}
    with torch.no_grad():
        for name, model in models.items():
            out = model(img, clin)
            probs[name] = torch.softmax(out, dim=1)[0].cpu().numpy()
    return probs
