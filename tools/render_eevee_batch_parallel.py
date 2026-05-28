import argparse
import sys
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.mesh import BVH, get_diameter, extract_mesh_from_bvh, interchange_y_z_axis
from utils.visualization import convert_images_to_video

CHAR_ROOT = REPO / 'zoo' / 'characters_fix_facezplus'
BATCH_RENDER = REPO / 'tools' / 'render_batch_blender.py'
SCENE = REPO / 'utils' / 'blank.blend'
BLENDER = os.environ.get('BLENDER', '/opt/blender/blender')


def view_from_bvh(path: Path):
    motion = path.parent.name
    view = path.stem
    species = motion.split('#')[0]
    return motion, view, species


def prepare_one(bvh_path: Path, work_root: Path):
    motion, view, species = view_from_bvh(bvh_path)
    char = CHAR_ROOT / species
    base = char / 'base_mesh.obj'
    skin = char / 'skinning_weights.npy'
    if not skin.exists():
        skin = char / 'skin_weights.npy'
    out = work_root / motion / view
    mesh_dir = out / 'mesh'
    image_dir = out / 'images'
    cam_path = out / 'camera_trajectory.npy'
    mesh_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    anim, _, _ = BVH.load(str(bvh_path))
    expected = len(anim.positions)
    cached = list(mesh_dir.glob('*.obj'))
    if len(cached) != expected:
        for p in mesh_dir.glob('*.obj'):
            p.unlink()
        bone_length = np.linalg.norm(anim.offsets, axis=1)
        diameter, _ = get_diameter(anim.parents, bone_length)
        scale = 1 / diameter
        root_pos = extract_mesh_from_bvh(
            str(bvh_path), str(base), str(mesh_dir), str(skin),
            return_root_pos=True, mesh_format='obj', scale=scale,
        )
    else:
        # Still need root length for camera; fixed camera for this render path.
        root_pos = np.zeros((expected, 3), dtype=np.float32)

    camera_traj = np.tile(np.array([0, 1.0, -3.8 / 1.3]), (expected, 1))
    np.save(cam_path, interchange_y_z_axis(camera_traj))
    return {
        'bvh': str(bvh_path),
        'motion': motion,
        'view': view,
        'species': species,
        'char': str(char),
        'mesh_dir': str(mesh_dir),
        'image_dir': str(image_dir),
        'camera': str(cam_path),
        'frames': expected,
    }


def split_even(items, n):
    buckets = [[] for _ in range(n)]
    for i, item in enumerate(items):
        buckets[i % n].append(item)
    return [b for b in buckets if b]


def run_blender_batch(worker_id, jobs, log_dir: Path, env):
    jobs_file = log_dir / f'worker_{worker_id}.tsv'
    with jobs_file.open('w') as f:
        for j in jobs:
            f.write(f"{j['mesh_dir']}\t{j['image_dir']}\t{j['camera']}\n")
    char = jobs[0]['char']
    log = log_dir / f'worker_{worker_id}.log'
    cmd = [
        BLENDER, '-b', '-P', str(BATCH_RENDER), '--',
        '--jobs-file', str(jobs_file),
        '--scene', str(SCENE),
        '--character-folder', char,
        '--hdri', 'transparent',
    ]
    with log.open('w') as lf:
        return subprocess.run(cmd, stdout=lf, stderr=lf, env=env).returncode


def encode_one(job, out_root: Path, crf=23, preset='ultrafast'):
    final_dir = out_root / job['motion']
    final_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = final_dir / f"{job['view']}.mp4"
    convert_images_to_video(job['image_dir'], str(final_mp4), fps=30, crf=crf, preset=preset)
    return str(final_mp4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--motion-filter', default='')
    ap.add_argument('--output-root', default='zoo/video_eevee_batch')
    ap.add_argument('--work-root', default='zoo/video_eevee_batch_work')
    ap.add_argument('--skip-existing', action='store_true')
    ap.add_argument('--jpeg-quality', type=int, default=90)
    ap.add_argument('--image-format', choices=['JPEG', 'PNG'], default='JPEG')
    ap.add_argument('--eevee-samples', type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    out_root = REPO / args.output_root
    work_root = REPO / args.work_root
    log_dir = work_root / '_logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    bvh_paths = sorted((REPO / 'zoo' / 'bvh').glob('*/*.bvh'))
    if args.motion_filter:
        bvh_paths = [p for p in bvh_paths if args.motion_filter in str(p)]
    if args.skip_existing:
        kept = []
        for p in bvh_paths:
            motion, view, _ = view_from_bvh(p)
            if not (out_root / motion / f'{view}.mp4').exists():
                kept.append(p)
        bvh_paths = kept
    if args.limit:
        bvh_paths = bvh_paths[:args.limit]

    print(f'[INFO] views={len(bvh_paths)} workers={args.workers}', flush=True)
    if not bvh_paths:
        return

    prep_start = time.time()
    jobs = [prepare_one(p, work_root) for p in bvh_paths]
    prep_sec = time.time() - prep_start
    print(f'[INFO] prep_sec={prep_sec:.2f} frames={sum(j["frames"] for j in jobs)}', flush=True)

    env = os.environ.copy()
    env.update({
        'BLENDER_RENDER_ENGINE': 'BLENDER_EEVEE_NEXT',
        'BLENDER_VIEWPORT_RENDER': '0',
        'BLENDER_EEVEE_SAMPLES': str(args.eevee_samples),
        'BLENDER_FAST_VERTEX_UPDATE': '1',
        'BLENDER_SKIP_BACKGROUND': '1',
        'BLENDER_IMAGE_FORMAT': args.image_format,
        'BLENDER_JPEG_QUALITY': str(args.jpeg_quality),
    })

    render_start = time.time()
    buckets = split_even(jobs, max(1, args.workers))
    with ThreadPoolExecutor(max_workers=len(buckets)) as ex:
        futs = [ex.submit(run_blender_batch, i, bucket, log_dir, env) for i, bucket in enumerate(buckets)]
        for fut in as_completed(futs):
            rc = fut.result()
            if rc != 0:
                raise RuntimeError(f'Blender worker failed rc={rc}')
    render_sec = time.time() - render_start
    print(f'[INFO] render_sec={render_sec:.2f}', flush=True)

    enc_start = time.time()
    encoded = []
    with ThreadPoolExecutor(max_workers=min(8, max(1, args.workers * 2))) as ex:
        futs = [ex.submit(encode_one, j, out_root) for j in jobs]
        for fut in as_completed(futs):
            encoded.append(fut.result())
    encode_sec = time.time() - enc_start
    total_sec = time.time() - t0
    frames = sum(j['frames'] for j in jobs)
    print(f'[RESULT] views={len(jobs)} frames={frames} mp4={len(encoded)} prep_sec={prep_sec:.2f} render_sec={render_sec:.2f} encode_sec={encode_sec:.2f} total_sec={total_sec:.2f} fps={frames/total_sec:.3f}', flush=True)


if __name__ == '__main__':
    main()
