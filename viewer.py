import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import webbrowser

import numpy as np
from plyfile import PlyData
import trimesh
import viser
import viser.transforms as tf

from video_reconstruction import (
    FRAME_RATES,
    MASK_MODELS,
    PROJECT_DIR,
    SH_DEGREES,
    TRAINING_STEPS,
    reconstruct_video,
    uploaded_models,
)


DEFAULT_VIEW = {"position": [0.95, -0.95, 0.63], "up": [0, 0, 1]}
MASK_MODEL_LABELS = {code: label for label, code in MASK_MODELS}


def load_splats(path: Path) -> tuple[dict, int]:
    vertices = PlyData.read(path)["vertex"]
    prop_names = {p.name for p in vertices.properties}
    rest_count = sum(1 for n in prop_names if n.startswith("f_rest_"))
    sh_degree = int(round(math.sqrt(rest_count // 3 + 1))) - 1 if rest_count else 0

    def columns(*names):
        return np.stack([vertices[name] for name in names], axis=-1)

    centers = columns("x", "y", "z")
    scales = np.exp(columns("scale_0", "scale_1", "scale_2"))
    rotations = tf.SO3(columns("rot_0", "rot_1", "rot_2", "rot_3")).normalize().as_matrix()
    opacity_logits = np.clip(vertices["opacity"], -30, 30)
    colors = 0.5 + 0.28209479177387814 * columns("f_dc_0", "f_dc_1", "f_dc_2")
    scaled_rotations = rotations * scales[:, None, :]
    splats = dict(
        centers=centers,
        rgbs=np.clip(colors, 0, 1),
        opacities=(1 / (1 + np.exp(-opacity_logits)))[:, None],
        covariances=scaled_rotations @ scaled_rotations.transpose(0, 2, 1),
    )
    return splats, sh_degree


def add_demo(scene: viser.SceneApi, root: str = "/model_root/camera") -> None:
    def box(name, size, position, color):
        scene.add_box(f"{root}/{name}", dimensions=size, position=position, color=color)

    def cylinder(name, radius, height, position, color, lens_axis=False):
        mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=64)
        rotation = tf.SO3.from_x_radians(np.pi / 2 if lens_axis else 0.0).wxyz
        scene.add_mesh_simple(
            f"{root}/{name}", mesh.vertices, mesh.faces, position=position, wxyz=rotation, color=color,
        )

    box("body", (0.82, 0.30, 0.43), (0, 0, 0), (48, 56, 65))
    box("top", (0.82, 0.30, 0.035), (0, 0, 0.21), (164, 176, 183))
    box("grip", (0.16, 0.09, 0.31), (0.31, -0.17, -0.025), (32, 37, 42))
    box("screen_frame", (0.44, 0.025, 0.263), (-0.075, 0.151, 0), (27, 31, 38))
    box("screen", (0.40, 0.012, 0.225), (-0.075, 0.167, 0), (51, 83, 102))
    box("port_cover", (0.015, 0.105, 0.16), (0.410, 0.045, 0), (23, 29, 36))
    cylinder("lens_barrel", 0.198, 0.20, (-0.08, -0.23, -0.012), (27, 31, 36), True)
    cylinder("lens_trim", 0.187, 0.023, (-0.08, -0.34, -0.012), (103, 120, 125), True)
    cylinder("lens_cap", 0.162, 0.024, (-0.08, -0.35, -0.012), (41, 46, 54), True)
    cylinder("shutter", 0.043, 0.027, (0.29, -0.095, 0.235), (215, 220, 219))
    cylinder("dial", 0.068, 0.033, (-0.27, 0.005, 0.238), (32, 38, 43))


def read_view_json(path: Path) -> dict:
    view_file = path.with_suffix(".view.json")
    if view_file.is_file():
        try:
            return json.loads(view_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return dict(DEFAULT_VIEW)


def default_display_name(path: Path) -> str:
    view_data = read_view_json(path)
    custom = str(view_data.get("name", "")).strip()
    if custom:
        return custom
    if path.name == "model.ply":
        return path.parent.name
    return path.stem


def model_label(path: Path, existing: set[str], *, prefix_dir: bool = False) -> str:
    view_data = read_view_json(path)
    custom = str(view_data.get("name", "")).strip()
    folder = path.parent.name
    if custom:
        stamp = ""
        if path.name == "model.ply" and len(folder) >= 15 and folder[8] == "-":
            stamp = f" ({folder[4:6]}/{folder[6:8]} {folder[9:11]}:{folder[11:13]})"
        base = f"{custom}{stamp}"
    elif path.name == "model.ply":
        base = f"上傳 {folder}"
    elif prefix_dir:
        base = f"{folder}/{path.stem}"
    else:
        base = f"開啟的模型 · {path.stem}"

    label = base
    suffix = 2
    while label in existing:
        label = f"{base} #{suffix}"
        suffix += 1
    return label


def parse_legacy_log(path: Path) -> dict:
    candidates = [
        path.parent / "reconstruction.log",
        path.with_name(f"{path.stem}-train.log"),
        path.with_suffix(".log"),
    ]
    log_file = next((c for c in candidates if c.is_file()), None)
    if log_file is None:
        return {}
    try:
        text = log_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}

    parsed: dict = {}
    if m := re.search(r"每秒抽取\s*(\d+(?:\.\d+)?)\s*張影格", text):
        parsed["fps"] = int(float(m.group(1)))
    if m := re.search(r"已定位\s*(\d+)/(\d+)\s*張影格", text):
        parsed["registered_text"] = f"{m.group(1)} / {m.group(2)} 張"
    if m := re.search(r"訓練\s*([\d,]+)\s*步，使用\s*(\d+)\s*張影格.*?初始點數\s*([\d,]+)", text):
        parsed["steps"] = int(m.group(1).replace(",", ""))
        parsed["train_frames"] = int(m.group(2))
        parsed["initial_points"] = int(m.group(3).replace(",", ""))
    if "前景損失" in text:
        parsed["remove_background"] = True
    elif "像素誤差" in text:
        parsed["remove_background"] = False
    if "BiRefNet-lite" in text:
        parsed["mask_model"] = "birefnet-lite"
    elif "張影格已去背" in text:
        parsed["mask_model"] = "u2net"
    return parsed


def format_duration(seconds: float) -> str:
    sec = int(round(seconds))
    if sec < 60:
        return f"{sec} 秒"
    return f"{sec // 60} 分 {sec % 60} 秒"


def format_params_markdown(path: Path | None, splats: dict | None, sh_degree: int, view: dict) -> str:
    if path is None or splats is None:
        return "_目前顯示示意模型，請選擇已訓練模型或上傳影片。_"

    params = dict(parse_legacy_log(path))
    if isinstance(view.get("params"), dict):
        params.update(view["params"])

    size_mb = path.stat().st_size / (1024 * 1024) if path.is_file() else 0.0
    rows: list[tuple[str, str]] = [
        ("高斯點數", f"`{len(splats['centers']):,}`"),
        ("檔案大小", f"`{size_mb:.2f} MB`"),
        ("球諧階數", f"`SH={params.get('sh_degree', sh_degree)}`"),
    ]
    if "steps" in params:
        rows.append(("訓練步數", f"`{int(params['steps']):,}` 步"))
    if "fps" in params:
        rows.append(("每秒抽幀", f"`{params['fps']}` 張/秒"))
    if "registered_text" in params:
        rows.append(("COLMAP 定位", f"`{params['registered_text']}`"))
    elif "train_frames" in params:
        eval_n = int(params.get("eval_frames", 0))
        frame_str = f"{params['train_frames']} 訓練" + (f" / {eval_n} 驗證" if eval_n else " 張")
        rows.append(("使用影格", f"`{frame_str}`"))
    elif view.get("cameras"):
        rows.append(("相機視角", f"`{len(view['cameras'])}` 張"))
    if "initial_points" in params:
        rows.append(("初始點數", f"`{int(params['initial_points']):,}`"))
    if "remove_background" in params:
        if params["remove_background"]:
            mask_code = params.get("mask_model")
            mask_text = MASK_MODEL_LABELS.get(mask_code, "前景遮罩") if mask_code else "前景遮罩"
            rows.append(("去背模式", mask_text))
        else:
            rows.append(("去背模式", "完整場景（未去背）"))
    if "train_seconds" in params:
        rows.append(("訓練耗時", format_duration(float(params["train_seconds"]))))
    if "total_seconds" in params:
        rows.append(("總重建耗時", format_duration(float(params["total_seconds"]))))
    if view.get("source_file"):
        rows.append(("來源影片", f"`{view['source_file']}`"))
    if view.get("created_at"):
        rows.append(("建立時間", f"`{view['created_at']}`"))

    lines = ["| 項目 | 數值 |", "| :--- | :--- |"]
    lines.extend(f"| {k} | {v} |" for k, v in rows)

    metrics = view.get("metrics")
    if isinstance(metrics, dict) and "psnr" in metrics:
        lines.append("")
        lines.append(f"**未見視角測試指標（{metrics.get('eval_views', '-')} 張）**")
        lines.append("| 指標 | 數值 |")
        lines.append("| :--- | :--- |")
        lines.append(f"| PSNR | `{metrics['psnr']:.2f} dB` |")
        if "ssim" in metrics:
            lines.append(f"| SSIM | `{metrics['ssim']:.4f}` |")
        if "mae" in metrics:
            lines.append(f"| RGB MAE | `{metrics['mae']:.5f}` |")
        if "silhouette_iou" in metrics:
            lines.append(f"| 輪廓 IoU | `{metrics['silhouette_iou']:.2%}` |")

    return "\n".join(lines)


def save_model_name(path: Path, new_name: str, results_root: Path) -> None:
    resolved = path.resolve()
    if not resolved.is_relative_to(results_root.resolve()):
        raise ValueError("僅支援修改位於 results 資料夾內的模型名稱。")
    view_file = resolved.with_suffix(".view.json")
    data = read_view_json(resolved)
    data["name"] = new_name
    view_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def load_model(path: Path) -> tuple[dict, int, dict]:
    splats, sh_degree = load_splats(path)
    view = read_view_json(path)
    return splats, sh_degree, view


def serve(model: Path | None, port: int, *, open_browser: bool = False) -> None:
    results = PROJECT_DIR / "results"
    uploads = uploaded_models()
    models: dict[str, Path] = {}
    for path in uploads:
        models[model_label(path, set(models))] = path
    for directory in (results, results / "test-data"):
        for path in sorted(directory.glob("*.ply")):
            if path.with_suffix(".view.json").is_file():
                models[model_label(path, set(models), prefix_dir=True)] = path
    removable_models = set(models)
    if model is not None:
        model = model.resolve()
        if model not in models.values():
            models[model_label(model, set(models))] = model
    else:
        model = next(iter(models.values()), None)

    no_model = "尚無已訓練模型"
    active_model = next((label for label, path in models.items() if path == model), no_model)
    splats, sh_degree, view = (None, 0, DEFAULT_VIEW) if model is None else load_model(model)

    server = viser.ViserServer(host="127.0.0.1", port=port, label="3D 物體重建與檢視器")
    server.gui.configure_theme(
        control_layout="collapsible",
        control_width="medium",
        show_logo=False,
        show_share_button=False,
        brand_color=(45, 110, 210),
    )
    server.scene.world_axes.visible = False

    model_root = server.scene.add_frame("/model_root", show_axes=False)
    scene_node = "/model_root/camera" if model is None else "/model_root/saved-model-0"
    scene_version = 0
    camera_handles: list = []
    turntable_angle = 0.0

    if model is None:
        add_demo(server.scene, scene_node)
    else:
        server.scene.add_gaussian_splats(scene_node, **splats)

    controls_hint = "左鍵拖曳旋轉 · 右鍵平移 · 滾輪縮放"
    hint = server.gui.add_markdown(("**示意模型** — " if model is None else "") + controls_hint)

    tabs = server.gui.add_tab_group()
    with tabs.add_tab("模型檢視"):
        with server.gui.add_folder("模型管理", expand_by_default=True):
            saved_model = server.gui.add_dropdown(
                "已訓練模型", tuple(models) or (no_model,), initial_value=active_model, disabled=not models,
            )
            model_name_input = server.gui.add_text(
                "模型名稱",
                initial_value=default_display_name(model) if model is not None else "",
                disabled=model is None or active_model not in removable_models,
            )
            rename_model = server.gui.add_button(
                "儲存名稱",
                disabled=model is None or active_model not in removable_models,
            )
            delete_model = server.gui.add_button(
                "刪除選取的模型",
                color="red",
                disabled=sys.platform != "win32" or active_model not in removable_models,
            )
            manage_status = server.gui.add_markdown("")

        with server.gui.add_folder("視角與顯示", expand_by_default=True):
            reset = server.gui.add_button("回到初始視角")
            show_cameras = server.gui.add_checkbox(
                "顯示拍攝相機軌跡", initial_value=False, disabled=not bool(view.get("cameras")),
            )
            auto_rotate = server.gui.add_checkbox("自動旋轉展示", initial_value=False)
            rotate_speed = server.gui.add_slider(
                "旋轉速度", min=0.1, max=2.0, step=0.1, initial_value=0.5,
            )

        with server.gui.add_folder("模型參數與指標", expand_by_default=True):
            params_markdown = server.gui.add_markdown(
                format_params_markdown(model, splats, sh_degree, view),
            )

    with tabs.add_tab("影片重建"):
        with server.gui.add_folder("重建參數設定", expand_by_default=True):
            remove_background = server.gui.add_checkbox("自動去除背景", initial_value=True)
            mask_model_options = {label: code for label, code in MASK_MODELS}
            mask_model_select = server.gui.add_dropdown("去背模型", tuple(mask_model_options))
            frame_options = {f"{fps} 張": fps for fps in FRAME_RATES}
            frame_rate = server.gui.add_dropdown("每秒抽幀", tuple(frame_options))
            step_options = {f"{steps:,} 步": steps for steps in TRAINING_STEPS}
            training_steps = server.gui.add_dropdown("訓練步數", tuple(step_options))
            sh_options = {label: deg for label, deg in SH_DEGREES}
            sh_degree_select = server.gui.add_dropdown("球諧階數", tuple(sh_options))
        upload = server.gui.add_upload_button("上傳影片（MP4 / MOV）", mime_type=".mp4,.mov")
        progress_bar = server.gui.add_progress_bar(0.0, visible=False, animated=True, color="blue")
        cancel_upload = server.gui.add_button("取消重建", color="red", visible=False)
        status = server.gui.add_markdown("選擇環繞拍攝的 MP4 或 MOV 影片開始 3D 重建。")
        capture_status = server.gui.add_markdown("")
    active_task: asyncio.Task | None = None

    def rebuild_cameras(view_data: dict) -> None:
        nonlocal camera_handles
        for handle in camera_handles:
            handle.remove()
        camera_handles = []
        cameras = view_data.get("cameras") or []
        show_cameras.disabled = not bool(cameras)
        if not cameras:
            show_cameras.value = False
            return
        visible = show_cameras.value
        for idx, cam in enumerate(cameras):
            handle = server.scene.add_camera_frustum(
                f"/model_root/cameras/view_{idx:04d}",
                fov=float(cam["fov"]),
                aspect=float(cam["aspect"]),
                scale=0.07,
                line_width=1.5,
                color=(45, 125, 220),
                wxyz=tuple(cam["wxyz"]),
                position=tuple(cam["position"]),
                visible=visible,
            )
            camera_handles.append(handle)

    rebuild_cameras(view)

    def sync_manage_controls(loading: bool) -> None:
        can_edit = not loading and active_model in removable_models and active_model in models
        upload.disabled = loading
        saved_model.disabled = loading or not models
        model_name_input.disabled = not can_edit
        rename_model.disabled = not can_edit
        delete_model.disabled = loading or sys.platform != "win32" or active_model not in removable_models

    @remove_background.on_update
    async def toggle_mask_options(_) -> None:
        mask_model_select.disabled = not remove_background.value or upload.disabled

    @show_cameras.on_update
    async def toggle_cameras(_) -> None:
        visible = show_cameras.value
        with server.atomic():
            for handle in camera_handles:
                handle.visible = visible

    @server.on_client_connect
    async def reset_camera(client: viser.ClientHandle) -> None:
        client.camera.up_direction = tuple(view["up"])
        client.camera.position = tuple(view["position"])
        client.camera.look_at = (0, 0, 0)

    @reset.on_click
    async def reset_view(event) -> None:
        nonlocal turntable_angle
        turntable_angle = 0.0
        model_root.wxyz = (1.0, 0.0, 0.0, 0.0)
        if event.client is not None:
            await reset_camera(event.client)

    def report(message: str) -> None:
        status.content = message

    async def show_model(path: Path | None) -> None:
        nonlocal view, scene_node, scene_version, turntable_angle
        manage_status.content = "正在載入 3D 模型..."
        if path is None:
            new_splats, new_sh, new_view = None, 0, DEFAULT_VIEW
        else:
            new_splats, new_sh, new_view = await asyncio.to_thread(load_model, path)
        new_node = "/model_root/camera"
        turntable_angle = 0.0
        with server.atomic():
            model_root.wxyz = (1.0, 0.0, 0.0, 0.0)
            if new_splats is None:
                add_demo(server.scene, new_node)
            else:
                scene_version += 1
                new_node = f"/model_root/saved-model-{scene_version}"
                server.scene.add_gaussian_splats(new_node, **new_splats)
            server.scene.remove_by_name(scene_node)
            scene_node, view = new_node, new_view
            hint.content = ("**示意模型** — " if path is None else "") + controls_hint
            params_markdown.content = format_params_markdown(path, new_splats, new_sh, new_view)
            model_name_input.value = default_display_name(path) if path is not None else ""
            rebuild_cameras(new_view)
        for client in server.get_clients().values():
            await reset_camera(client)

    @saved_model.on_update
    async def choose_model(event) -> None:
        nonlocal active_model
        selected = event.target.value
        if upload.disabled or selected == active_model or selected not in models:
            return
        sync_manage_controls(True)
        try:
            await show_model(models[selected])
            active_model = selected
            manage_status.content = ""
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            saved_model.value = active_model
            manage_status.content = f"**模型載入失敗**：{error}"
        finally:
            sync_manage_controls(False)

    @rename_model.on_click
    async def handle_rename(_) -> None:
        nonlocal active_model, models
        if rename_model.disabled or active_model not in models:
            return
        new_name = model_name_input.value.strip()
        if not new_name:
            manage_status.content = "請輸入新的模型名稱。"
            return
        if len(new_name) > 60:
            manage_status.content = "名稱請勿超過 60 個字元。"
            return
        path = models[active_model]
        sync_manage_controls(True)
        try:
            await asyncio.to_thread(save_model_name, path, new_name, results)
            other_labels = {k for k in models if k != active_model}
            new_label = model_label(path, other_labels, prefix_dir=path.name != "model.ply")
            updated: dict[str, Path] = {}
            for k, v in models.items():
                updated[new_label if k == active_model else k] = v
            models = updated
            if active_model in removable_models:
                removable_models.discard(active_model)
                removable_models.add(new_label)
            active_model = new_label
            saved_model.options = tuple(models)
            saved_model.value = active_model
            manage_status.content = f"已更新名稱為 **{new_name}**。"
        except (ValueError, OSError) as error:
            manage_status.content = f"**名稱修改失敗**：{error}"
        finally:
            sync_manage_controls(False)

    @delete_model.on_click
    async def request_delete(event) -> None:
        if event.client is None or delete_model.disabled:
            return
        selected = active_model
        path = models[selected]
        gui = event.client.gui
        with gui.add_modal("刪除已訓練模型") as modal:
            gui.add_text("選取的模型", initial_value=selected, disabled=True)
            gui.add_markdown("模型和初始視角檔會移到資源回收筒。")
            confirm = gui.add_button("確認刪除", color="red")
            cancel = gui.add_button("取消")

        @cancel.on_click
        async def cancel_delete(_) -> None:
            modal.close()

        @confirm.on_click
        async def confirm_delete(_) -> None:
            nonlocal active_model
            modal.close()
            if delete_model.disabled or selected != active_model:
                return
            sync_manage_controls(True)
            try:
                recycle_error = None
                try:
                    await asyncio.to_thread(recycle_model, path, results)
                except (OSError, ValueError, subprocess.CalledProcessError) as error:
                    recycle_error = error
                if path.is_file():
                    manage_status.content = "**刪除失敗**。請確認檔案未被其他程式鎖住後再試。"
                    return
                del models[selected]
                removable_models.discard(selected)
                active_model = next(iter(models), no_model)
                try:
                    await show_model(models.get(active_model))
                except (ValueError, OSError, RuntimeError, KeyError):
                    active_model = no_model
                    await show_model(None)
                saved_model.options = tuple(models) + ((no_model,) if active_model == no_model else ())
                saved_model.value = active_model
                if recycle_error is not None:
                    manage_status.content = "**模型已移除**。請檢查初始視角檔是否仍在原本的資料夾。"
                else:
                    manage_status.content = "已將模型移到資源回收筒。"
            finally:
                sync_manage_controls(False)

    @cancel_upload.on_click
    async def handle_cancel(_) -> None:
        if active_task is not None and not active_task.done():
            cancel_upload.disabled = True
            report("**正在取消重建...**")
            active_task.cancel()

    @upload.on_upload
    async def handle_upload(event) -> None:
        nonlocal active_model, models, active_task
        uploaded = event.target.value
        content, uploaded.content = uploaded.content, b""
        if upload.disabled:
            return
        suffix = Path(uploaded.name).suffix.lower()
        if suffix not in {".mp4", ".mov"} or not content:
            report("請選擇有內容的 MP4 或 MOV 影片。")
            return

        use_masks = remove_background.value
        mask_code = mask_model_options[mask_model_select.value]
        fps = frame_options[frame_rate.value]
        steps = step_options[training_steps.value]
        sh_deg = sh_options[sh_degree_select.value]
        sync_manage_controls(True)
        remove_background.disabled = mask_model_select.disabled = True
        frame_rate.disabled = training_steps.disabled = sh_degree_select.disabled = True
        progress_bar.value = 0.0
        progress_bar.visible = True
        cancel_upload.disabled = False
        cancel_upload.visible = True
        capture_status.content = ""
        report("**影片已收到，正在準備重建**")
        failure = "重建失敗"
        try:
            active_task = asyncio.create_task(
                reconstruct_video(
                    content, suffix, report, remove_background=use_masks,
                    report_capture=lambda message: setattr(capture_status, "content", message),
                    report_progress=lambda pct: setattr(progress_bar, "value", round(pct, 1)),
                    steps=steps, fps=fps, source_name=uploaded.name,
                    mask_model=mask_code, sh_degree=sh_deg,
                )
            )
            result = await active_task
            failure = "模型載入失敗"
            await show_model(result)
            active_model = model_label(result, set(models))
            models = {active_model: result, **models}
            removable_models.add(active_model)
            saved_model.options = tuple(models)
            saved_model.value = active_model
            manage_status.content = ""
            report("**重建完成**，已切換至新模型。")
        except asyncio.CancelledError:
            report("**已取消重建**。可重新選擇影片。")
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            report(f"**{failure}**\n\n{error}")
        finally:
            active_task = None
            progress_bar.visible = False
            cancel_upload.visible = False
            cancel_upload.disabled = False
            remove_background.disabled = False
            mask_model_select.disabled = not remove_background.value
            frame_rate.disabled = training_steps.disabled = sh_degree_select.disabled = False
            sync_manage_controls(False)

    url = f"http://127.0.0.1:{server.get_port()}"
    print(url, flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        last_tick = time.perf_counter()
        while True:
            now = time.perf_counter()
            dt = now - last_tick
            last_tick = now
            if auto_rotate.value:
                up_vec = np.asarray(view.get("up", DEFAULT_VIEW["up"]), dtype=np.float64)
                norm = np.linalg.norm(up_vec)
                up_unit = up_vec / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0])
                turntable_angle = (turntable_angle + dt * float(rotate_speed.value)) % (2.0 * math.pi)
                model_root.wxyz = tuple(tf.SO3.exp(up_unit * turntable_angle).wxyz)
                time.sleep(1.0 / 30.0)
            else:
                time.sleep(0.1)
    except KeyboardInterrupt:
        server.stop()


def recycle_model(path: Path, results: Path) -> None:
    files = (path, path.with_suffix(".view.json"))
    for file in files:
        if file.resolve() != file or not file.is_relative_to(results.resolve()):
            raise ValueError("模型檔案必須位於專題的 results 資料夾。")
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         "$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName Microsoft.VisualBasic; "
         "foreach ($file in @($env:PROJECT_RECYCLE_MODEL, $env:PROJECT_RECYCLE_VIEW)) { "
         "if (Test-Path -LiteralPath $file -PathType Leaf) { "
         "[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile($file, "
         "'OnlyErrorDialogs', 'SendToRecycleBin', 'ThrowException') } }"],
        env={**os.environ, "PROJECT_RECYCLE_MODEL": str(files[0]), "PROJECT_RECYCLE_VIEW": str(files[1])},
        check=True, creationflags=subprocess.CREATE_NO_WINDOW,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="在瀏覽器旋轉及縮放 3D 物體。")
    parser.add_argument("model", nargs="?", type=Path, help="gsplat 匯出的 PLY 模型路徑。")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--open-browser", action="store_true", help="啟動後在預設瀏覽器開啟檢視器。")
    args = parser.parse_args()
    try:
        serve(args.model, args.port, open_browser=args.open_browser)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{error}\n")
