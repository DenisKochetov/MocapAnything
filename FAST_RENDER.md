# Fast EEVEE Batch Rendering

This branch adds a faster Blender rendering path for BVH mesh previews.

## What changed

- Uses Blender EEVEE (`BLENDER_EEVEE_NEXT`) instead of Cycles for the fast path.
- Keeps one Blender process open for a batch of views instead of launching Blender once per view.
- Supports multiple parallel Blender batch workers.
- Updates vertices on an already-imported textured base mesh instead of importing an OBJ for every frame.
- Renders directly to PNG or JPEG.
- Can skip the background postprocess step when the render output is already usable.
- Cleans material normal/bump links in the batch renderer to keep EEVEE lighting close to the original Cycles path.

## Main command

```bash
BLENDER=/opt/blender/blender \
.venv/bin/python -u tools/render_eevee_batch_parallel.py \
  --workers 4 \
  --motion-filter 'Jaguar#Jaguar-' \
  --image-format PNG \
  --eevee-samples 64 \
  --output-root zoo/video_eevee_batch \
  --work-root zoo/video_eevee_batch_work
```

Useful options:

- `--workers`: number of parallel Blender batch processes.
- `--motion-filter`: substring filter for BVH paths.
- `--limit`: render only the first N matching views.
- `--skip-existing`: skip views whose output mp4 already exists.
- `--image-format PNG|JPEG`: frame format rendered by Blender.
- `--jpeg-quality`: JPEG quality when `--image-format JPEG` is used.
- `--eevee-samples`: EEVEE TAA render samples.
- `--output-root`: final mp4 output root.
- `--work-root`: temporary mesh/frame work root.

## Benchmark tool

For old-vs-new comparison:

```bash
.venv/bin/python -u tools/render_jaguar_full_ab.py
```

The benchmark writes:

- `compare_runs/jaguar_full_ab/status.json`
- `compare_runs/jaguar_full_ab/metrics.jsonl`
- `compare_runs/jaguar_full_ab/summary.json`

Benchmark artifacts are ignored by git.

## Measured Jaguar result

On the RunPod test machine for 156 Jaguar views / 14,628 frames:

- Old Cycles path: about 12.61 hours.
- New EEVEE batch path: about 52.3 minutes.
- End-to-end speedup: about 14.5x.
