import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import pycolmap


@contextmanager
def colmap_directory(path: Path):
    # Relative paths let COLMAP's image reader work inside Windows folders with Chinese names.
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def prepare(video: Path, output: Path, fps: float, max_frames: int = 160) -> None:
    if not video.is_file():
        raise ValueError(f"找不到影片：{video}")
    if output.exists():
        raise ValueError(f"輸出目錄已存在，請換一個名稱：{output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="capture-") as temporary:
        staging = Path(temporary) / "capture"
        images = staging / "images"
        images.mkdir(parents=True)
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                "-i", str(video), "-map", "0:v:0", "-an", "-vf", f"fps={fps}",
                "-q:v", "2", str(images / "%05d.jpg"),
            ],
            check=True,
        )
        all_frames = sorted(images.glob("*.jpg"))
        orig_count = len(all_frames)
        if orig_count < 8:
            raise ValueError(f"只抽出 {orig_count} 張影格，請換一段較長的環繞影片。")

        if max_frames > 0 and orig_count > max_frames:
            keep_indices = {round(i * (orig_count - 1) / (max_frames - 1)) for i in range(max_frames)}
            kept = []
            for idx, frame_path in enumerate(all_frames):
                if idx in keep_indices:
                    kept.append(frame_path)
                else:
                    frame_path.unlink()
            for new_idx, frame_path in enumerate(kept, start=1):
                target = images / f"{new_idx:05d}.jpg"
                if frame_path != target:
                    frame_path.rename(target)
            count = len(kept)
            print(f"已抽出 {count} 張影格（由 {orig_count} 張均勻精簡），開始 COLMAP 稀疏重建。", flush=True)
        else:
            count = orig_count
            print(f"已抽出 {count} 張影格，開始 COLMAP 稀疏重建。", flush=True)

        sparse = staging / "sparse"
        sparse.mkdir()
        threads = min(os.cpu_count() or 8, 16)
        with colmap_directory(staging):
            pycolmap.extract_features(
                "database.db", "images", camera_mode=pycolmap.CameraMode.SINGLE,
                reader_options=pycolmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL"),
                extraction_options=pycolmap.FeatureExtractionOptions(num_threads=threads),
                device=pycolmap.Device.cpu,
            )
            if count <= 80:
                pycolmap.match_exhaustive("database.db", device=pycolmap.Device.cpu)
            else:
                pycolmap.match_sequential(
                    "database.db",
                    pairing_options=pycolmap.SequentialPairingOptions(
                        overlap=20,
                        quadratic_overlap=True,
                    ),
                    device=pycolmap.Device.cpu,
                )
            with TemporaryDirectory(dir=".") as candidates:
                models = pycolmap.incremental_mapping("database.db", "images", Path(candidates).name)
                if not models:
                    raise ValueError(f"COLMAP 定位 0/{count} 張影格。請檢查清晰度與相鄰畫面重疊。")
                model = max(models.values(), key=lambda model: model.num_reg_images())
                registered = model.num_reg_images()
                points = model.num_points3D()
                if registered < 8 or points < 4:
                    raise ValueError(f"COLMAP 定位 {registered}/{count} 張影格，找到 {points} 個稀疏點，請重新取景。")
                Path("sparse/0").mkdir()
                model.write("sparse/0")

        staging.rename(output)

    print(f"已定位 {registered}/{count} 張影格，重建 {points:,} 個稀疏點。\n{output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="從環繞影片抽取影格並執行 COLMAP。")
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, default=Path("capture"))
    parser.add_argument("--fps", type=float, default=2)
    parser.add_argument("--max-frames", type=int, default=160, help="最多保留影格數（0 表示不限制，預設 160）。")
    args = parser.parse_args()
    if not 0 < args.fps <= 30:
        parser.error("--fps 請設定在 0 到 30 之間。")
    if args.max_frames < 0:
        parser.error("--max-frames 不能小於零。")
    try:
        prepare(args.video.resolve(), args.out.resolve(), args.fps, max_frames=args.max_frames)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
