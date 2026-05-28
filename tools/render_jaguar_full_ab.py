import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tools.render_eevee_batch_parallel import main as run_new_batch
from utils import bvh as BVH
from utils.mesh import extract_mesh_from_bvh, get_diameter, interchange_y_z_axis
from utils.visualization import add_background_to_image_folder, convert_images_to_video


BLENDER = os.environ.get("BLENDER", "/opt/blender/blender")
CHAR_ROOT = REPO / "zoo" / "characters_fix_facezplus"
SCENE = REPO / "utils" / "blank.blend"
OLD_BLENDER_SCRIPT = REPO / "utils" / "blender_mesh_utils.py"
RUN_ROOT = REPO / "compare_runs" / "jaguar_full_ab"
OLD_ROOT = RUN_ROOT / "old_cycles"
NEW_ROOT = RUN_ROOT / "new_eevee"
NEW_WORK = RUN_ROOT / "new_eevee_work"
METRICS = RUN_ROOT / "metrics.jsonl"
STATUS = RUN_ROOT / "status.json"


def now():
    return time.time()


def write_status(data):
    STATUS.write_text(json.dumps(data, indent=2, sort_keys=True))


def append_metric(row):
    with METRICS.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def view_info(bvh_path: Path):
    motion = bvh_path.parent.name
    view = bvh_path.stem
    species = motion.split("#")[0]
    return motion, view, species


def list_jaguar_bvhs():
    paths = sorted((REPO / "zoo" / "bvh").glob("Jaguar#Jaguar-*/*.bvh"))
    return paths


def prep_old(bvh_path: Path, out: Path):
    motion, _, species = view_info(bvh_path)
    char = CHAR_ROOT / species
    mesh_dir = out / "mesh"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    base = char / "base_mesh.obj"
    skin = char / "skinning_weights.npy"
    if not skin.exists():
        skin = char / "skin_weights.npy"

    anim, _, _ = BVH.load(str(bvh_path))
    bone_length = np.linalg.norm(anim.offsets, axis=1)
    diameter, _ = get_diameter(anim.parents, bone_length)
    scale = 1 / diameter
    root_pos = extract_mesh_from_bvh(
        str(bvh_path),
        str(base),
        str(mesh_dir),
        str(skin),
        return_root_pos=True,
        mesh_format="obj",
        scale=scale,
    )

    camera_traj = np.tile(np.array([0, 1.0, -3.8 / 1.3]), (len(root_pos), 1))
    camera_path = out / "camera_trajectory.npy"
    np.save(camera_path, interchange_y_z_axis(camera_traj))
    return mesh_dir, camera_path, len(root_pos), char


def render_old(out: Path, mesh_dir: Path, camera_path: Path, char: Path):
    image_dir = out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "BLENDER_RENDER_ENGINE": "CYCLES",
            "BLENDER_CYCLES_SAMPLES": "128",
            "BLENDER_FAST_VERTEX_UPDATE": "0",
            "BLENDER_SKIP_BACKGROUND": "1",
            "BLENDER_IMAGE_FORMAT": "PNG",
        }
    )
    cmd = [
        BLENDER,
        "-b",
        "-P",
        str(OLD_BLENDER_SCRIPT),
        "--",
        "--folder",
        str(mesh_dir),
        "--scene",
        str(SCENE),
        "--out-folder",
        str(image_dir),
        "--use-mtl",
        "--character-folder",
        str(char),
        "--hdri",
        "transparent",
        "--camera-traj",
        str(camera_path),
    ]
    with (out / "blender.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=log, env=env, check=True)
    return image_dir


def post_old(out: Path, image_dir: Path, view: str):
    add_background_to_image_folder(str(image_dir), (255, 255, 255))
    mp4 = out / f"{view}.mp4"
    convert_images_to_video(str(image_dir), str(mp4), fps=30, crf=18, preset="slow")
    return mp4


def clean_old_intermediate(out: Path):
    for name in ("mesh", "images"):
        p = out / name
        if p.exists():
            shutil.rmtree(p)
    cam = out / "camera_trajectory.npy"
    if cam.exists():
        cam.unlink()


def run_old_all(paths):
    OLD_ROOT.mkdir(parents=True, exist_ok=True)
    total_start = now()
    completed = 0
    total_frames = 0
    for idx, bvh_path in enumerate(paths, start=1):
        motion, view, species = view_info(bvh_path)
        out = OLD_ROOT / motion / view
        mp4 = out / f"{view}.mp4"
        if mp4.exists() and mp4.stat().st_size > 0:
            anim, _, _ = BVH.load(str(bvh_path))
            frames = len(anim.positions)
            completed += 1
            total_frames += frames
            write_status(
                {
                    "phase": "old_cycles",
                    "current": f"{motion}/{view}",
                    "completed_views": completed,
                    "total_views": len(paths),
                    "frames_done_est": total_frames,
                    "elapsed_sec": now() - total_start,
                    "skipped_existing": True,
                }
            )
            continue

        out.mkdir(parents=True, exist_ok=True)
        write_status(
            {
                "phase": "old_cycles",
                "current": f"{motion}/{view}",
                "completed_views": completed,
                "total_views": len(paths),
                "elapsed_sec": now() - total_start,
            }
        )

        t0 = now()
        prep_sec = render_sec = post_sec = 0.0
        try:
            prep_sec_start = now()
            prep_result = prep_old(bvh_path, out)
            prep_sec = now() - prep_sec_start
            mesh_dir, camera_path, frames, char = prep_result

            render_sec_start = now()
            image_dir = render_old(out, mesh_dir, camera_path, char)
            render_sec = now() - render_sec_start

            post_sec_start = now()
            post_old(out, image_dir, view)
            post_sec = now() - post_sec_start

            clean_old_intermediate(out)
            completed += 1
            total_frames += frames
            row = {
                "method": "old_cycles",
                "motion": motion,
                "view": view,
                "frames": frames,
                "prep_sec": prep_sec,
                "render_sec": render_sec,
                "post_sec": post_sec,
                "total_sec": now() - t0,
                "mp4": str(mp4),
            }
            append_metric(row)
            print("[OLD_VIEW] " + json.dumps(row, sort_keys=True), flush=True)
        except Exception as exc:
            append_metric(
                {
                    "method": "old_cycles",
                    "motion": motion,
                    "view": view,
                    "error": repr(exc),
                    "prep_sec": prep_sec,
                    "render_sec": render_sec,
                    "post_sec": post_sec,
                    "total_sec": now() - t0,
                }
            )
            raise

    old_total = now() - total_start
    append_metric(
        {
            "method": "old_cycles_total",
            "views": completed,
            "frames": total_frames,
            "total_sec": old_total,
        }
    )
    return old_total, total_frames


def run_new_all():
    # Reuse the existing optimized runner for the new full pass.
    args = [
        "render_eevee_batch_parallel.py",
        "--workers",
        os.environ.get("JAGUAR_NEW_WORKERS", "4"),
        "--motion-filter",
        "Jaguar#Jaguar-",
        "--image-format",
        "PNG",
        "--eevee-samples",
        os.environ.get("JAGUAR_EEVEE_SAMPLES", "64"),
        "--output-root",
        str(NEW_ROOT.relative_to(REPO)),
        "--work-root",
        str(NEW_WORK.relative_to(REPO)),
    ]
    old_argv = sys.argv[:]
    sys.argv = args
    t0 = now()
    try:
        run_new_batch()
    finally:
        sys.argv = old_argv
    total = now() - t0
    append_metric({"method": "new_eevee_total_wrapper", "total_sec": total})
    return total


def summarize():
    rows = []
    if METRICS.exists():
        for line in METRICS.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))

    old_rows = [r for r in rows if r.get("method") == "old_cycles" and "error" not in r]
    old_total = sum(r.get("total_sec", 0) for r in old_rows)
    old_frames = sum(r.get("frames", 0) for r in old_rows)
    summary = {
        "old_views": len(old_rows),
        "old_frames": old_frames,
        "old_total_sec_sum": old_total,
        "old_fps": old_frames / old_total if old_total else None,
    }
    (RUN_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main():
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    paths = list_jaguar_bvhs()
    write_status({"phase": "start", "total_views": len(paths), "run_root": str(RUN_ROOT)})
    print(f"[START] views={len(paths)} run_root={RUN_ROOT}", flush=True)

    old_total, old_frames = run_old_all(paths)
    print(f"[OLD_DONE] total_sec={old_total:.2f} frames={old_frames}", flush=True)
    write_status({"phase": "new_eevee", "old_total_sec": old_total, "old_frames": old_frames})

    new_total = run_new_all()
    print(f"[NEW_DONE] total_sec={new_total:.2f}", flush=True)
    summary = summarize()
    summary["new_total_sec_wrapper"] = new_total
    (RUN_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    write_status({"phase": "done", **summary})
    print("[DONE] " + json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
