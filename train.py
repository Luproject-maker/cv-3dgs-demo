import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import pycolmap
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F

from prepare import colmap_directory


def registered_capture(capture: Path) -> tuple:
    with colmap_directory(capture):
        model = pycolmap.Reconstruction("sparse/0")
    photographs = sorted(
        (model.images[i] for i in model.reg_image_ids()), key=lambda image: image.name,
    )
    if len(photographs) < 8 or model.num_points3D() < 4:
        raise ValueError("COLMAP 的已定位影格或稀疏點不足。")
    return model, photographs


def capture_poses(photographs: list) -> tuple:
    poses = [image.cam_from_world().matrix() for image in photographs]
    rotations = np.stack([pose[:, :3] for pose in poses])
    origins = np.stack([image.projection_center() for image in photographs])
    directions = rotations[:, 2, :]
    # Fit the point closest to the training cameras' optical axes.
    projectors = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    center = np.linalg.lstsq(
        projectors.reshape(-1, 3), (projectors @ origins[:, :, None]).ravel(), rcond=None,
    )[0]
    return rotations, origins, center


def load_training_image(path: Path, camera) -> tuple[np.ndarray, np.ndarray]:
    if camera.model_name != "SIMPLE_RADIAL":
        raise ValueError("請使用 prepare.py 產生的 SIMPLE_RADIAL 資料集。")
    with Image.open(path) as source:
        rgb = source.convert("RGB")
    width, height = rgb.size
    rgb.thumbnail((960, 960), Image.Resampling.LANCZOS)
    intrinsics = camera.calibration_matrix().copy()
    intrinsics[0] *= rgb.width / width
    intrinsics[1] *= rgb.height / height
    distortion = np.array([camera.params[3], 0, 0, 0, 0])
    pixels = cv2.undistort(np.asarray(rgb), intrinsics, distortion)
    return pixels, intrinsics.astype(np.float32)


def load_capture(capture: Path, masks: Path | None = None) -> tuple:
    model, photographs = registered_capture(capture)
    rotations, origins, center = capture_poses(photographs)
    radius = np.median(np.linalg.norm(origins - center, axis=1))
    if not np.isfinite(radius) or radius < 1e-8:
        raise ValueError("無法從相機位置取得有效的場景尺度。")
    origins = (origins - center) / radius
    up = np.mean(-rotations[:, 1, :], axis=0)
    if np.linalg.norm(up) < 0.1:
        up = -rotations[0, 1, :]
    view = {"position": origins[0].tolist(), "up": (up / np.linalg.norm(up)).tolist()}

    frames = []
    cameras = []
    for image, rotation, origin in zip(photographs, rotations, origins):
        camera = model.cameras[image.camera_id]
        pixels, intrinsics = load_training_image(capture / "images" / image.name, camera)
        height, width = pixels.shape[:2]
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = -rotation @ origin
        xyzw = Rotation.from_matrix(rotation.T).as_quat()
        cameras.append({
            "position": [round(float(v), 5) for v in origin],
            "wxyz": [round(float(v), 5) for v in (xyzw[3], xyzw[0], xyzw[1], xyzw[2])],
            "fov": round(float(2.0 * math.atan(height / (2.0 * float(intrinsics[1, 1])))), 5),
            "aspect": round(float(width / height), 5),
        })
        frame = (torch.from_numpy(pixels), matrix, intrinsics)
        if masks is not None:
            mask_path = masks / Path(image.name).with_suffix(".png")
            with Image.open(mask_path) as source:
                if source.size != (width, height):
                    raise ValueError(f"遮罩 {mask_path.name} 的尺寸必須是 {width} × {height}。")
                mask = np.array(source.convert("L")) >= 128
            if not mask.any():
                raise ValueError(f"遮罩 {mask_path.name} 沒有前景像素。")
            frame = (*frame, torch.from_numpy(mask))
        frames.append(frame)

    view["cameras"] = cameras
    points = list(model.points3D.values())
    xyz = (np.stack([point.xyz for point in points]) - center) / radius
    rgb = np.stack([point.color for point in points]) / 255.0
    return frames, xyz, rgb, view


_SSIM_WINDOW_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}


def ssim_map(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    # Expects (1, H, W, 3) float tensors in [0, 1]; returns per-pixel SSIM map of shape (1, H, W, 3).
    x = img1.permute(0, 3, 1, 2)
    y = img2.permute(0, 3, 1, 2)
    channels = x.shape[1]
    key = (str(x.device), channels, window_size)
    window = _SSIM_WINDOW_CACHE.get(key)
    if window is None:
        coords = torch.arange(window_size, dtype=torch.float32, device=x.device) - window_size // 2
        gauss = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
        gauss = gauss / gauss.sum()
        kernel = (gauss[:, None] * gauss[None, :])[None, None].expand(channels, 1, window_size, window_size).contiguous()
        window = kernel
        _SSIM_WINDOW_CACHE[key] = window
    pad = window_size // 2
    mu1 = F.conv2d(x, window, padding=pad, groups=channels)
    mu2 = F.conv2d(y, window, padding=pad, groups=channels)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(x * x, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(y * y, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(x * y, window, padding=pad, groups=channels) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return (num / den.clamp_min(1e-8)).permute(0, 2, 3, 1)


@torch.inference_mode()
def evaluate_views(params: torch.nn.ParameterDict, eval_frames: list, sh_degree: int) -> dict:
    from gsplat import rasterization

    colors = torch.cat([params["sh0"], params["shN"]], dim=1) if "shN" in params else params["sh0"]
    psnrs, ssims, maes, ious = [], [], [], []
    white = torch.ones((1, 1, 1, 3), device="cuda", dtype=torch.float32)
    for pixels, pose, intrinsics, *mask in eval_frames:
        target = pixels.to(device="cuda", dtype=torch.float32).unsqueeze(0) / 255.0
        predicted, alpha, _ = rasterization(
            means=params["means"], quats=params["quats"], scales=params["scales"].exp(),
            opacities=params["opacities"].sigmoid(), colors=colors,
            viewmats=pose, Ks=intrinsics,
            width=target.shape[2], height=target.shape[1], packed=True, sh_degree=sh_degree,
        )
        if mask:
            fg = mask[0].to(device="cuda", dtype=torch.float32)[None, ..., None]
            comp_pred = (predicted + (1.0 - alpha) * white).clamp(0.0, 1.0)
            comp_true = target * fg + white * (1.0 - fg)
            fg_bool = mask[0].to(device="cuda")
            diff = comp_pred[0][fg_bool] - target[0][fg_bool]
            mse = (diff ** 2).mean().clamp_min(1e-10).item()
            psnrs.append(-10.0 * math.log10(mse))
            maes.append(diff.abs().mean().item())
            ssims.append(ssim_map(comp_pred, comp_true).mean().item())
            vis = alpha[0, ..., 0] >= 0.5
            union = (vis | fg_bool).sum().clamp_min(1).item()
            ious.append((vis & fg_bool).sum().item() / union)
        else:
            pred_c = predicted.clamp(0.0, 1.0)
            mse = ((pred_c - target) ** 2).mean().clamp_min(1e-10).item()
            psnrs.append(-10.0 * math.log10(mse))
            maes.append((pred_c - target).abs().mean().item())
            ssims.append(ssim_map(pred_c, target).mean().item())

    metrics = {
        "eval_views": len(eval_frames),
        "psnr": round(float(np.mean(psnrs)), 3),
        "ssim": round(float(np.mean(ssims)), 4),
        "mae": round(float(np.mean(maes)), 5),
    }
    if ious:
        metrics["silhouette_iou"] = round(float(np.mean(ious)), 4)
    return metrics


def foreground_points(xyz: np.ndarray, views) -> np.ndarray:
    visible = np.zeros(len(xyz), dtype=np.int32)
    inside = np.zeros_like(visible)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    for pose, intrinsics, mask in views:
        height, width = mask.shape
        silhouette = cv2.dilate(mask.astype(np.uint8), kernel)
        camera = xyz @ pose[:3, :3].T + pose[:3, 3]
        indices = np.flatnonzero(camera[:, 2] > 0.01)
        projected = camera[indices] @ intrinsics.T
        x, y = np.rint(projected[:, :2] / projected[:, 2, None]).astype(np.int64).T
        in_image = (0 <= x) & (x < width) & (0 <= y) & (y < height)
        observed = indices[in_image]
        visible[observed] += 1
        inside[observed] += silhouette[y[in_image], x[in_image]]
    return (inside >= 4) & (inside >= 0.75 * visible)


def train(
    capture: Path, output: Path, steps: int, masks: Path | None = None, *,
    sh_degree: int = 2, eval_every: int = 0,
) -> None:
    if not torch.cuda.is_available():
        raise ValueError("gsplat 訓練需要 CUDA 版 PyTorch 與 NVIDIA GPU。")
    from gsplat import DefaultStrategy, export_splats, rasterization

    if output.suffix.lower() != ".ply":
        raise ValueError("輸出檔名請使用 .ply。")
    if output.exists() or output.with_suffix(".view.json").exists():
        raise ValueError("輸出已存在，請指定新的 --out 檔名。")
    frames, xyz, rgb, view = load_capture(capture, masks)
    if masks is not None:
        foreground = foreground_points(xyz, ((pose, intrinsics, mask.numpy()) for _, pose, intrinsics, mask in frames))
        xyz, rgb = xyz[foreground], rgb[foreground]
        if len(xyz) < 4:
            raise ValueError("前景遮罩內的 COLMAP 點不足，請檢查遮罩對齊與影格覆蓋。")

    gpu_frames = [
        (pixels, torch.as_tensor(pose, device="cuda")[None], torch.as_tensor(intrinsics, device="cuda")[None], *rest)
        for pixels, pose, intrinsics, *rest in frames
    ]
    if eval_every > 0 and len(gpu_frames) >= eval_every * 2:
        train_frames = [f for i, f in enumerate(gpu_frames) if i % eval_every != 0]
        eval_frames = [f for i, f in enumerate(gpu_frames) if i % eval_every == 0]
    else:
        train_frames, eval_frames = gpu_frames, []

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    distances = cKDTree(xyz).query(xyz, k=4)[0][:, 1:]
    scales = np.log(np.clip(np.sqrt((distances ** 2).mean(axis=1)), 0.0003, 0.08))

    def parameter(array):
        return torch.nn.Parameter(torch.as_tensor(array, dtype=torch.float32, device="cuda"))

    param_dict = {
        "means": parameter(xyz),
        "scales": parameter(np.repeat(scales[:, None], 3, axis=1)),
        "quats": parameter(np.tile([1, 0, 0, 0], (len(xyz), 1))),
        "opacities": parameter(np.full(len(xyz), -2.2)),
        "sh0": parameter(((rgb - 0.5) / 0.28209479177387814)[:, None, :]),
    }
    rates = {"means": 0.00016, "scales": 0.005, "quats": 0.001,
             "opacities": 0.05, "sh0": 0.0025}
    if sh_degree > 0:
        sh_rest = (sh_degree + 1) ** 2 - 1
        param_dict["shN"] = parameter(np.zeros((len(xyz), sh_rest, 3), dtype=np.float32))
        rates["shN"] = rates["sh0"] / 20.0

    params = torch.nn.ParameterDict(param_dict)
    optimizers = {name: torch.optim.Adam([param], lr=rates[name]) for name, param in params.items()}
    means_scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"], gamma=0.01 ** (1.0 / max(steps, 1)),
    )
    strategy = DefaultStrategy(
        refine_stop_iter=int(steps * 0.8),
        absgrad=True,
        grow_grad2d=0.0008,
        revised_opacity=True,
    )
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=1.0)
    loss_label = "前景損失" if masks is not None else "像素誤差"
    split_note = f"（訓練 {len(train_frames)} / 驗證 {len(eval_frames)}）" if eval_frames else ""
    print(f"訓練 {steps:,} 步，使用 {len(train_frames)} 張影格{split_note}，初始點數 {len(xyz):,}，SH={sh_degree}。", flush=True)
    train_start = time.perf_counter()

    order = np.empty(0, dtype=np.int64)
    cursor = 0
    for step in range(steps):
        if cursor >= len(order):
            order = rng.permutation(len(train_frames))
            cursor = 0
        pixels, pose, intrinsics, *mask = train_frames[order[cursor]]
        cursor += 1
        target = pixels.to(device="cuda", dtype=torch.float32).unsqueeze(0) / 255.0
        active_sh = min(sh_degree, step // 1000) if sh_degree > 0 else 0
        colors = torch.cat([params["sh0"], params["shN"]], dim=1) if sh_degree > 0 else params["sh0"]
        predicted, alpha, info = rasterization(
            means=params["means"], quats=params["quats"], scales=params["scales"].exp(),
            opacities=params["opacities"].sigmoid(), colors=colors,
            viewmats=pose, Ks=intrinsics,
            width=target.shape[2], height=target.shape[1],
            packed=True, sh_degree=active_sh, absgrad=True,
        )
        strategy.step_pre_backward(params, optimizers, state, step, info)
        if mask:
            foreground = mask[0].to(device="cuda", dtype=torch.float32)[None, ..., None]
            area = foreground.sum().clamp_min(1)
            bg = torch.rand((1, 1, 1, 3), device="cuda", dtype=torch.float32)
            composited = predicted + (1.0 - alpha) * bg
            target_bg = target * foreground + bg * (1.0 - foreground)
            l1_loss = (composited - target_bg).abs().sum() / (3 * area)
            dssim_loss = (1.0 - ssim_map(composited, target_bg)).clamp_min(0.0).sum() / (3 * area)
            silhouette_loss = (alpha - foreground).abs().sum() / area
            loss = 0.8 * l1_loss + 0.2 * dssim_loss + 0.25 * silhouette_loss
        else:
            l1_loss = (predicted - target).abs().mean()
            dssim_loss = (1.0 - ssim_map(predicted, target)).clamp_min(0.0).mean()
            loss = 0.8 * l1_loss + 0.2 * dssim_loss
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        means_scheduler.step()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=True)
        if step == 0 or (step + 1) % 250 == 0 or step + 1 == steps:
            print(f"{step + 1:,}/{steps:,}  {loss_label} {loss.item():.4f}  高斯數 {len(params['means']):,}", flush=True)

    if eval_frames:
        metrics = evaluate_views(params, eval_frames, sh_degree)
        view["metrics"] = metrics
        iou_text = f"  IoU {metrics['silhouette_iou']:.2%}" if "silhouette_iou" in metrics else ""
        print(
            f"未見視角評估（{metrics['eval_views']} 張）：PSNR {metrics['psnr']:.2f} dB  "
            f"SSIM {metrics['ssim']:.4f}  MAE {metrics['mae']:.5f}{iou_text}",
            flush=True,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        keep = params["opacities"].sigmoid() >= 0.005
        if int(keep.sum()) < 4:
            keep = torch.ones_like(keep, dtype=torch.bool)
        sh_rest_export = params["shN"][keep] if sh_degree > 0 else params["sh0"][keep].new_empty((int(keep.sum()), 0, 3))
        export_splats(
            means=params["means"][keep], scales=params["scales"][keep], quats=params["quats"][keep],
            opacities=params["opacities"][keep], sh0=params["sh0"][keep],
            shN=sh_rest_export,
            format="ply", save_to=str(output),
        )
        view["num_gaussians"] = int(keep.sum())
    view["params"] = {
        "steps": int(steps),
        "sh_degree": int(sh_degree),
        "num_frames": int(len(frames)),
        "train_frames": int(len(train_frames)),
        "eval_frames": int(len(eval_frames)),
        "initial_points": int(len(xyz)),
        "remove_background": masks is not None,
        "train_seconds": round(time.perf_counter() - train_start, 1),
    }
    output.with_suffix(".view.json").write_text(json.dumps(view, ensure_ascii=False), encoding="utf-8")
    print(f"已輸出 {output}（保留 {view['num_gaussians']:,} 個高斯）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="用 COLMAP 稀疏重建初始化並訓練 gsplat。")
    parser.add_argument("capture", nargs="?", default=Path("capture"), type=Path)
    parser.add_argument("--out", default=Path("results/camera.ply"), type=Path)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--masks", type=Path, help="已去畸變並縮放到訓練尺寸的前景 PNG 遮罩目錄。")
    parser.add_argument("--sh-degree", type=int, default=2, choices=(0, 1, 2, 3), help="球諧函數階數（預設 2）。")
    parser.add_argument("--eval-every", type=int, default=0, help="每隔 N 幀保留 1 幀做未見視角測試（0 表示全用於訓練）。")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps 必須大於零。")
    if args.eval_every < 0:
        parser.error("--eval-every 不能小於零。")
    try:
        train(args.capture, args.out, args.steps, args.masks, sh_degree=args.sh_degree, eval_every=args.eval_every)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"{error}\n")
