import asyncio
from collections.abc import Callable
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory, mkdtemp
import time


PROJECT_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = PROJECT_DIR / "results" / "uploads"
TRAINING_PROGRESS = re.compile(r"^([\d,]+)/([\d,]+)\s+(.+)$")
COLMAP_EXTRACT = re.compile(r"Processed file \[(\d+)/(\d+)\]")
COLMAP_EXHAUSTIVE_BLOCK = re.compile(r"Processing block \[(\d+)/(\d+),\s*(\d+)/(\d+)\]")
COLMAP_SEQUENTIAL_MATCH = re.compile(r"Matching image \[(\d+)/(\d+)\]")
COLMAP_REGISTER = re.compile(r"Registering image #\d+ \(num_reg_images=(\d+)\)")
MASK_PROGRESS = re.compile(r"^(\d+)/(\d+)\s*張影格已去背$")
TRAINING_STEPS = (5000, 10000)
FRAME_RATES = (2, 4)
MASK_MODELS = (("BiRefNet-lite（高精度）", "birefnet-lite"), ("U²-Net（快速）", "u2net"))
SH_DEGREES = (("SH=2（含反光，預設）", 2), ("SH=0（純漫反射）", 0))


def _elapsed_text(t0: float) -> str:
    sec = int(time.perf_counter() - t0)
    if sec < 60:
        return f"{sec} 秒"
    return f"{sec // 60} 分 {sec % 60:02d} 秒"


def uploaded_models() -> list[Path]:
    models = (path for path in UPLOAD_DIR.glob("*/model.ply") if path.with_suffix(".view.json").is_file())
    return sorted(models, key=lambda path: path.stat().st_mtime, reverse=True)


async def run_stage(script: str, args: list[str], log, on_line: Callable[[str], None]) -> None:
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-X", "utf8", "-u", str(PROJECT_DIR / script), *args,
        cwd=PROJECT_DIR, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    assert process.stdout is not None
    failure = {
        "prepare.py": "影片擷取影格失敗。請確認原始影片可以播放。",
        "auto_masks.py": "自動去背失敗。請確認主體物體在畫面中清楚可見。",
        "train.py": "gsplat 訓練失敗。請檢查 CUDA 環境與顯示卡記憶體。",
    }[script]
    location_error = None
    try:
        async for line in process.stdout:
            text = line.decode("utf-8", errors="replace").rstrip()
            log.write(f"{text}\n")
            if script == "prepare.py":
                if text.startswith("已抽出") and "COLMAP" in text:
                    failure = "COLMAP 相機定位失敗。請確認相鄰影格清楚且有重疊。"
                elif text.startswith("COLMAP 定位 "):
                    location_error = text
            on_line(text)
        if await process.wait() != 0:
            raise ValueError(location_error or failure)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


async def reconstruct_video(
    content: bytes, suffix: str, report: Callable[[str], None], *, remove_background: bool = True,
    report_capture: Callable[[str], None] | None = None,
    report_progress: Callable[[float], None] | None = None,
    steps: int = TRAINING_STEPS[0],
    fps: int = FRAME_RATES[0], source_name: str = "", mask_model: str = "birefnet-lite",
    sh_degree: int = 2,
) -> Path:
    if steps not in TRAINING_STEPS:
        raise ValueError("請選擇 5,000 或 10,000 步。")
    if fps not in FRAME_RATES:
        raise ValueError("請選擇每秒 2 或 4 張影格。")
    if mask_model not in {code for _, code in MASK_MODELS}:
        raise ValueError("不支援的去背模型。")
    if sh_degree not in {deg for _, deg in SH_DEGREES}:
        raise ValueError("球諧階數請選擇 0 或 2。")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now()
    t0 = time.perf_counter()
    prefix = started_at.strftime("%Y%m%d-%H%M%S-")
    job = Path(mkdtemp(prefix=prefix, dir=UPLOAD_DIR))
    output = job / "model.ply"
    total_frames = 0
    reg_seen = 0
    train_start_pct = 75.0 if remove_background else 55.0

    total_stages = 3 if remove_background else 2

    def set_progress(pct: float) -> None:
        if report_progress is not None:
            report_progress(max(0.0, min(100.0, pct)))

    def prepare_progress(line: str) -> None:
        nonlocal total_frames, reg_seen
        if line.startswith("已抽出"):
            summary = line.split("，", 1)[0]
            if m := re.search(r"(\d+)", summary):
                total_frames = int(m.group(1))
            set_progress(5.0)
            report(f"**1/{total_stages} COLMAP 特徵提取中**（已耗時 {_elapsed_text(t0)}）\n\n{summary}。")
        elif m := COLMAP_EXTRACT.search(line):
            cur, tot = int(m.group(1)), max(int(m.group(2)), 1)
            total_frames = tot
            if cur == 1 or cur % 5 == 0 or cur == tot:
                set_progress(5.0 + 15.0 * cur / tot)
                report(f"**1/{total_stages} COLMAP 特徵提取中**（已耗時 {_elapsed_text(t0)}）\n\n已處理 {cur} / {tot} 張影格")
        elif m := COLMAP_SEQUENTIAL_MATCH.search(line):
            cur, tot = int(m.group(1)), max(int(m.group(2)), 1)
            if cur == 1 or cur % 5 == 0 or cur == tot:
                set_progress(20.0 + 20.0 * cur / tot)
                report(f"**1/{total_stages} COLMAP 序列配對中**（已耗時 {_elapsed_text(t0)}）\n\n已配對 {cur} / {tot} 張影格")
        elif m := COLMAP_EXHAUSTIVE_BLOCK.search(line):
            bi, bt, bj, _ = map(int, m.groups())
            frac = ((bi - 1) * bt + bj) / max(bt * bt, 1)
            set_progress(20.0 + 20.0 * frac)
            report(f"**1/{total_stages} COLMAP 特徵配對中**（已耗時 {_elapsed_text(t0)}）\n\n區塊 [{bi}/{bt}, {bj}/{bt}]")
        elif m := COLMAP_REGISTER.search(line):
            reg_seen = max(reg_seen, int(m.group(1)))
            if reg_seen == 1 or reg_seen % 5 == 0 or (total_frames and reg_seen >= total_frames):
                frac = reg_seen / max(total_frames, reg_seen, 1)
                set_progress(40.0 + 15.0 * frac)
                denom = f" / {total_frames}" if total_frames else ""
                report(f"**1/{total_stages} COLMAP 增量定位中**（已耗時 {_elapsed_text(t0)}）\n\n已定位 {reg_seen}{denom} 張影格")
        elif report_capture is not None and line.startswith("已定位 "):
            set_progress(55.0)
            report_capture(f"COLMAP {line}")

    def train_progress(line: str) -> None:
        m = TRAINING_PROGRESS.match(line)
        if m:
            cur = int(m.group(1).replace(",", ""))
            tot = max(int(m.group(2).replace(",", "")), 1)
            set_progress(train_start_pct + (100.0 - train_start_pct) * cur / tot)
            report(
                f"**{total_stages}/{total_stages} gsplat 訓練中**（已耗時 {_elapsed_text(t0)}）\n\n"
                f"{m.group(1)} / {m.group(2)} 步 · {m.group(3).strip()}"
            )

    def mask_progress(line: str) -> None:
        if line.startswith("首次使用"):
            report(f"**2/{total_stages} 自動去背（下載模型）**（已耗時 {_elapsed_text(t0)}）\n\n{line}")
        elif m := MASK_PROGRESS.match(line):
            cur, tot = int(m.group(1)), max(int(m.group(2)), 1)
            set_progress(55.0 + 18.0 * cur / tot)
            report(f"**2/{total_stages} 自動去背中**（已耗時 {_elapsed_text(t0)}）\n\n{cur} / {tot} 張影格已去背")
        elif line.startswith("正在比對"):
            set_progress(74.0)
            report(f"**2/{total_stages} 自動去背中**（已耗時 {_elapsed_text(t0)}）\n\n{line}")

    try:
        with (job / "reconstruction.log").open("w", encoding="utf-8", buffering=1) as log:
            with TemporaryDirectory(dir=job) as temporary:
                video = Path(temporary) / f"video{suffix}"
                capture = Path(temporary) / "capture"
                await asyncio.to_thread(video.write_bytes, content)
                del content
                set_progress(2.0)
                report(f"**正在擷取影片影格**（每秒 {fps} 張，上限 160 張）")
                log.write(f"每秒抽取 {fps} 張影格。\n")
                await run_stage("prepare.py", [str(video), "--out", str(capture), "--fps", str(fps)], log, prepare_progress)
                train_args = [
                    str(capture), "--out", str(output), "--steps", str(steps),
                    "--sh-degree", str(sh_degree),
                ]
                if remove_background:
                    masks = Path(temporary) / "masks"
                    set_progress(55.0)
                    report(f"**2/{total_stages} 自動去背中**（已耗時 {_elapsed_text(t0)}）")
                    await run_stage(
                        "auto_masks.py",
                        [str(capture), "--out", str(masks), "--model", mask_model],
                        log, mask_progress,
                    )
                    train_args.extend(["--masks", str(masks)])
                set_progress(train_start_pct)
                report(f"**{total_stages}/{total_stages} gsplat 訓練中**（已耗時 {_elapsed_text(t0)}）\n\n共 {steps:,} 步")
                await run_stage("train.py", train_args, log, train_progress)
                set_progress(100.0)
        view_file = output.with_suffix(".view.json")
        if view_file.is_file():
            view_data = json.loads(view_file.read_text(encoding="utf-8"))
            if source_name:
                view_data["name"] = Path(source_name).stem
                view_data["source_file"] = source_name
            view_data["created_at"] = started_at.strftime("%Y-%m-%d %H:%M:%S")
            params = view_data.setdefault("params", {})
            params["fps"] = int(fps)
            params["remove_background"] = bool(remove_background)
            if remove_background:
                params["mask_model"] = mask_model
            params["total_seconds"] = round(time.perf_counter() - t0, 1)
            view_file.write_text(json.dumps(view_data, ensure_ascii=False), encoding="utf-8")
    except asyncio.CancelledError:
        raise
    except (ValueError, OSError) as error:
        raise ValueError(f"{error}\n\n紀錄位於 `results/uploads/{job.name}/reconstruction.log`。") from error
    return output
