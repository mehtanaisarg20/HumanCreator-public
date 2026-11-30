#!/usr/bin/env python3
"""Render one canonical LHM++ still through its neural refinement decoder.

This intentionally reuses the exact image/model/SMPL-X preparation used by
``to_gs_ply.py``.  It is an experiment for comparing the raw Gaussian output
with LHM++'s published neural renderer; it does not alter the reconstructed
body or export topology.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
_LHM_ROOT = _HERE.parent.parent
sys.path.insert(0, str(_LHM_ROOT))

import to_gs_ply as gs_export


def main() -> None:
    parser = gs_export.build_arg_parser()
    parser.description = __doc__
    parser.add_argument(
        "--renderer",
        choices=("neural", "gs"),
        default="neural",
        help="LHM++ output renderer used for the still.",
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = str(_LHM_ROOT / "outputs" / "neural_still.png")

    os.environ.update(
        {
            "APP_ENABLED": "1",
            "APP_MODEL_NAME": args.model_name,
            "APP_TYPE": "infer.human_lrm_a4o",
            "NUMBA_THREADING_LAYER": "omp",
        }
    )

    (
        model,
        _cfg,
        ref_imgs_tensor,
        smplx_params,
        motion_seqs,
        _pose_estimator,
        device,
    ) = gs_export.setup_loaders_and_inputs(args)

    frames = gs_export._ai.inference_results(
        model=model,
        ref_img_tensors=ref_imgs_tensor,
        smplx_params=smplx_params,
        motion_seq=motion_seqs,
        video_size=1,
        visualized_center=False,
        batch_size=1,
        device=device,
        infer_output_renderer=args.renderer,
    )
    if frames.ndim != 4 or frames.shape[0] != 1:
        raise RuntimeError(f"Unexpected rendered frame shape: {frames.shape}")

    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    frame = np.asarray(frames[0])
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    Image.fromarray(frame).save(out)
    print(f"Saved {args.renderer} LHM++ still to {out}")


if __name__ == "__main__":
    main()
