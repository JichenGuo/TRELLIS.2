"""Time a single TRELLIS.2 image-to-3D run and save MP4, GLB and JSON files."""

import argparse
import gc
import json
import os
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, required=True, help="Input image path")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("outputs"),
                        help="Directory for all outputs (default: outputs)")
    parser.add_argument("-n", "--name", help="Shared filename stem (default: input stem)")
    parser.add_argument("--skip-video", action="store_true", help="Only export GLB and timings")
    parser.add_argument("--render-resolution", type=int, default=1024,
                        help="Pixels per preview view (default 1024, try 512 for lower VRAM)")
    parser.add_argument("--texture-size", type=int, default=4096,
                        help="GLB texture side in pixels (default 4096)")
    args = parser.parse_args()
    if args.render_resolution < 2 or args.render_resolution % 2:
        parser.error("--render-resolution must be a positive even integer")
    if args.texture_size < 1:
        parser.error("--texture-size must be positive")
    if not args.input.is_file():
        parser.error(f"Image file does not exist: {args.input}")
    if args.name is None:
        args.name = args.input.stem
    if not args.name or args.name in (".", "..") or Path(args.name).name != args.name:
        parser.error("--name must be a filename stem without directories")
    return args


def time_pipeline_method(method, measure):
    @wraps(method)
    def timed(*args, **kwargs):
        label = method.__name__
        if label == "get_cond":
            resolution = kwargs["resolution"] if "resolution" in kwargs else args[1]
            label += f"_{resolution}"
        with measure(label):
            return method(*args, **kwargs)
    return timed


def main():
    args = parse_args()
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("TRELLIS.2 requires a CUDA-enabled GPU.")
    import cv2
    import imageio
    import o_voxel
    from PIL import Image
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    from trellis2.renderers import EnvMap
    from trellis2.utils import render_utils

    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.output_dir / args.name
    timings = {}

    @contextmanager
    def measure(label):
        # Wait for asynchronous GPU work so it is charged to the correct stage.
        torch.cuda.synchronize()
        start = perf_counter()
        yield
        torch.cuda.synchronize()
        timings[label] = timings.get(label, 0.0) + perf_counter() - start

    with measure("model_load"):
        pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
        pipeline.cuda()
    with measure("image_load"):
        with Image.open(args.input) as source:
            image = source.copy()

    # Instrument only this instance, keeping the pipeline's default execution path.
    for name in ("preprocess_image", "get_cond", "sample_sparse_structure",
                 "sample_shape_slat", "sample_shape_slat_cascade", "sample_tex_slat",
                 "decode_shape_slat", "decode_tex_slat"):
        setattr(pipeline, name, time_pipeline_method(getattr(pipeline, name), measure))

    with measure("inference_total"):
        mesh = pipeline.run(image)[0]
    # The timing wrappers hold bound methods, creating cycles around the pipeline.
    del pipeline
    gc.collect()
    torch.cuda.empty_cache()
    with measure("mesh_simplify"):
        mesh.simplify(16777216)  # nvdiffrast limit
    report_path = Path(f"{base}_timings.json")

    def save_timings():
        report = {"input": str(args.input), "seconds": timings,
                  "texture_size": args.texture_size,
                  "render_resolution": None if args.skip_video else args.render_resolution}
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    save_timings()
    with measure("build_glb"):
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
            coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=1000000, texture_size=args.texture_size, remesh=True,
            remesh_band=1, remesh_project=0, verbose=True,
        )
    with measure("write_glb"):
        glb.export(f"{base}.glb", extension_webp=True)

    del glb
    save_timings()
    print(f"Saved {base}.glb and {report_path}", flush=True)

    if not args.skip_video:
        torch.cuda.empty_cache()
        with measure("environment_map"):
            path = Path(__file__).resolve().parent / "assets/hdri/forest.exr"
            hdr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            envmap = EnvMap(torch.tensor(cv2.cvtColor(hdr, cv2.COLOR_BGR2RGB),
                                         dtype=torch.float32, device="cuda"))
        with measure("render_video"):
            frames = render_utils.render_video(mesh, envmap=envmap, resolution=args.render_resolution)
        with measure("pbr_frames"):
            video = render_utils.make_pbr_vis_frames(frames, resolution=args.render_resolution)
            del frames
        with measure("write_mp4"):
            imageio.mimsave(f"{base}.mp4", video, fps=15)
        save_timings()
        print(f"Saved {base}.mp4")

    print("\nTimings (inference_total includes preprocessing through decoding)")
    for label, seconds in timings.items():
        print(f"{label:30} {seconds:10.4f} s")


if __name__ == "__main__":
    main()
