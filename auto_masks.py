import argparse
import hashlib
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image

from train import capture_poses, foreground_points, load_training_image, registered_capture


MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL = "birefnet-lite"
MODELS = {
    "birefnet-lite": {
        "path": MODELS_DIR / "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        "sha256": "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
        "size": 1024,
        "sigmoid": True,
        "label": "BiRefNet-lite",
    },
    "u2net": {
        "path": MODELS_DIR / "u2net.onnx",
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
        "sha256": "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491",
        "size": 320,
        "sigmoid": False,
        "label": "U²-Net",
    },
}
CHANNEL_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
CHANNEL_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def valid_model(path: Path, expected_sha256: str | None) -> bool:
    if not path.is_file() or path.stat().st_size < 1024 * 1024:
        return False
    if expected_sha256 is None:
        return True
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest() == expected_sha256


def ensure_model(model_name: str = DEFAULT_MODEL) -> Path:
    spec = MODELS[model_name]
    model_path: Path = spec["path"]
    if valid_model(model_path, spec["sha256"]):
        return model_path
    print(f"首次使用，正在下載本機去背模型（{spec['label']}）。", flush=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=model_path.parent, suffix=".download", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with urlopen(spec["url"], timeout=120) as response, staging.open("wb") as destination:
            shutil.copyfileobj(response, destination)
        if not valid_model(staging, spec["sha256"]):
            raise ValueError("去背模型下載檔驗證失敗，請重新嘗試。")
        staging.replace(model_path)
    finally:
        staging.unlink(missing_ok=True)
    return model_path


def subject_mask(session, pixels: np.ndarray, anchor: np.ndarray, model_name: str = DEFAULT_MODEL) -> np.ndarray:
    spec = MODELS[model_name]
    height, width = pixels.shape[:2]
    size = spec["size"]
    image = Image.fromarray(pixels).resize((size, size), Image.Resampling.LANCZOS)
    tensor = np.array(image, dtype=np.float32)
    if spec["sigmoid"]:
        tensor /= 255.0
    else:
        tensor /= max(float(tensor.max()), 1.0)
    tensor = np.ascontiguousarray(((tensor - CHANNEL_MEAN) / CHANNEL_STD).transpose(2, 0, 1)[None])
    raw = session.run(None, {session.get_inputs()[0].name: tensor})[0][0, 0]
    if spec["sigmoid"]:
        score = 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
    else:
        spread = float(np.ptp(raw))
        if not np.isfinite(spread) or spread < 1e-6:
            raise ValueError("去背模型未找到清楚的前景。")
        score = (raw - raw.min()) / spread
    score = cv2.resize(score.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)

    count, labels, stats, _ = cv2.connectedComponentsWithStats((score >= 0.5).astype(np.uint8))
    candidates = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= height * width * 0.002) + 1
    if not len(candidates):
        raise ValueError("找不到足夠大的物體輪廓。")
    if len(candidates) == 1:
        return labels == candidates[0]

    y, x = np.indices((height, width))
    distance = (x - anchor[0]) ** 2 + (y - anchor[1]) ** 2
    nearest = np.full(count, np.inf)
    np.minimum.at(nearest, labels.ravel(), distance.ravel())
    return labels == candidates[np.argmin(nearest[candidates])]


def trim_inconsistent_masks(xyz: np.ndarray, views: list) -> list:
    masks = [mask for _, _, mask in views]
    support = xyz[foreground_points(xyz, views)]
    if len(support) < 24:
        return masks

    # Estimate how far the silhouette extends beyond the shared 3D features.
    bounds, margins = [], []
    for pose, intrinsics, mask in views:
        camera = support @ pose[:3, :3].T + pose[:3, 3]
        projected = camera[camera[:, 2] > 0.01] @ intrinsics.T
        if len(projected) < 24:
            return masks
        low, high = np.percentile(projected[:, :2] / projected[:, 2, None], [2, 98], axis=0)
        extent = (high - low).clip(min=1)
        x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
        margins.append(np.stack((low - [x, y], [x + width, y + height] - high)) / extent)
        bounds.append((low, high, extent))

    padding = np.maximum(np.median(margins, axis=0), 0) + 0.12
    result = []
    for mask, (low, high, extent) in zip(masks, bounds):
        left, top = np.floor(low - padding[0] * extent).astype(int).clip(min=0)
        right, bottom = np.ceil(high + padding[1] * extent).astype(int).clip(min=0)
        cropped = np.zeros_like(mask)
        cropped[top:bottom, left:right] = mask[top:bottom, left:right]
        area_ratio = cropped.sum() / mask.sum()
        result.append(cropped if 0.35 <= area_ratio < 0.96 else mask)
    return result


def make_masks(capture: Path, output: Path, model_name: str = DEFAULT_MODEL) -> None:
    import os
    import torch
    import onnxruntime as ort

    if hasattr(os, "add_dll_directory"):
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            os.add_dll_directory(str(torch_lib))
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass

    model, photographs = registered_capture(capture)
    rotations, origins, center = capture_poses(photographs)
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(os.cpu_count() or 4, 8)
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    session = ort.InferenceSession(str(ensure_model(model_name)), sess_options=options, providers=providers)
    active_provider = session.get_providers()[0] if session.get_providers() else "CPUExecutionProvider"
    print(f"使用 {MODELS[model_name]['label']} 去背（{active_provider}）。", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    views = []
    for index, (image, rotation, origin) in enumerate(zip(photographs, rotations, origins), start=1):
        pixels, intrinsics = load_training_image(capture / "images" / image.name, model.cameras[image.camera_id])
        height, width = pixels.shape[:2]
        projected = intrinsics @ (rotation @ (center - origin))
        anchor = projected[:2] / projected[2] if projected[2] > 0 else np.array([width / 2, height / 2])
        anchor = np.clip(anchor, [0, 0], [width - 1, height - 1])
        try:
            mask = subject_mask(session, pixels, anchor, model_name=model_name)
        except ValueError as error:
            raise ValueError(f"第 {index} 張影格去背失敗。{error}") from error
        pose = np.column_stack((rotation, -rotation @ origin))
        views.append((pose, intrinsics, mask))
        if index == 1 or index % 5 == 0 or index == len(photographs):
            print(f"{index}/{len(photographs)} 張影格已去背", flush=True)

    print("正在比對各視角的前景輪廓。", flush=True)
    xyz = np.stack([point.xyz for point in model.points3D.values()])
    for image, mask in zip(photographs, trim_inconsistent_masks(xyz, views)):
        path = output / Path(image.name).with_suffix(".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255).save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="對已定位的影格做本機自動前景分割。")
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=tuple(MODELS), help="前景分割模型（預設 birefnet-lite）。")
    args = parser.parse_args()
    try:
        make_masks(args.capture, args.out, model_name=args.model)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"{error}\n")
