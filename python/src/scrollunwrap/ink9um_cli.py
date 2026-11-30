"""Command-line workflow for the vendored 9 um ink checkpoint."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .ink9um import (
    INK9UM_CONTEXT_HALO,
    INK9UM_CONTINUOUS_INFERENCE_STRIDE,
    INK9UM_INFERENCE_STRIDE,
    INK9UM_PUBLISHED_INFERENCE_STRIDE,
    activate_vendored_runtime,
    artifact_paths,
    build_volume_source,
    crop_inference_outputs,
    prediction_preview,
    prepare_surface_volume,
    published_checkpoint_path,
    run_vendored_inference,
    surface_input_preview,
    validate_published_checkpoint,
    vendor_paths,
)
from .surface_fit import (
    fit_tifxyz_normal_displacement,
    transform_tifxyz_lattice,
)

LOGGER = logging.getLogger(__name__)


def _candidate_id(path: Path, explicit: str | None) -> str:
    value = explicit or path.name
    safe = "".join(char if char.isalnum() or char in "-_." else "_" for char in value)
    if not safe:
        raise ValueError("candidate id is empty after sanitization")
    return safe


def _load_xyz_affine(path: Path) -> object:
    """Load a 3x4/4x4 XYZ affine from a plain or provenance JSON file."""

    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict):
        for key in (
            "source_xyz_to_target_xyz",
            "tifxyz_to_raw_affine_xyz",
            "fine_to_coarse_affine_xyz",
            "matrix",
            "affine",
        ):
            if key in value:
                return value[key]
        raise ValueError(
            f"{path} has no recognized XYZ affine key; expected "
            "source_xyz_to_target_xyz or matrix"
        )
    return value


def _add_raw_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--raw-zarr", type=Path)
    group.add_argument("--raw-cubes", type=Path)
    parser.add_argument(
        "--raw-level",
        default="0",
        help=(
            "Zarr array key (default: 0); tifxyz coordinates and UV pixel pitch "
            "must already be expressed in this array's voxel lattice"
        ),
    )


def _add_prepare_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("tifxyz", type=Path)
    _add_raw_args(parser)
    parser.add_argument("--id")
    parser.add_argument("--out-root", type=Path, default=Path("output/ink9um"))
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument(
        "--source-voxel-um",
        type=float,
        help="override source L0 voxel pitch (normally inferred from the volume or manifest)",
    )
    parser.add_argument(
        "--tifxyz-voxel-um",
        type=float,
        help=(
            "physical pitch of the tifxyz coordinate lattice; when supplied, "
            "convert it into the raw scan's L0 lattice before fitting/rendering "
            "(production PHerc scans normally use 9.362)"
        ),
    )
    parser.add_argument(
        "--tifxyz-to-raw-affine",
        type=Path,
        help=(
            "JSON 3x4/4x4 registered XYZ affine from tifxyz voxels to raw-scan "
            "voxels; required when the acquisitions do not share origin/orientation"
        ),
    )
    parser.add_argument(
        "--target-voxel-um",
        type=float,
        help=(
            "surface-volume pitch; auto preserves native 9.36/9.60 um data and "
            "resamples other scans to 9.596 um"
        ),
    )
    parser.add_argument(
        "--normal-step",
        type=float,
        help="diagnostic override for normal spacing in source voxels",
    )
    parser.add_argument(
        "--render-scale",
        type=float,
        help="diagnostic override for flat-canvas scale relative to tifxyz",
    )
    parser.add_argument(
        "--flip-normal",
        action="store_true",
        help="diagnostic only: reverse the resolved surface-normal direction",
    )
    parser.add_argument(
        "--normal-orientation",
        choices=("auto", "as-authored", "inward", "outward"),
        default="auto",
        help=(
            "normal orientation (default auto: use nearest atlas.json axis and "
            "match the ink9um surface-volume inward convention)"
        ),
    )
    parser.add_argument("--axis-y", type=float)
    parser.add_argument("--axis-x", type=float)
    sheet = parser.add_argument_group("optional target-scan sheet fit")
    sheet.add_argument(
        "--sheet-volume",
        type=Path,
        help=(
            "target-scan surface-prediction Zarr used to recover the local sheet "
            "centre before CT rendering"
        ),
    )
    sheet.add_argument(
        "--sheet-level",
        default="0",
        help="sheet Zarr array key; OME scale is applied relative to target-scan L0",
    )
    sheet.add_argument("--sheet-threshold", type=float, default=0.5)
    sheet.add_argument("--sheet-origin-z", type=float, default=0.0)
    sheet.add_argument("--sheet-origin-y", type=float, default=0.0)
    sheet.add_argument("--sheet-origin-x", type=float, default=0.0)
    sheet.add_argument("--fit-search-radius-um", type=float, default=150.0)
    sheet.add_argument(
        "--fit-sample-step-um",
        type=float,
        help="normal-profile step in microns (default: one quarter scan voxel)",
    )
    sheet.add_argument("--fit-smooth-sigma-um", type=float, default=150.0)
    sheet.add_argument(
        "--fit-reference-offset-um",
        type=float,
        default=0.0,
        help="explicit signed offset from sheet-component centre; positive is inward",
    )
    parser.add_argument(
        "--fill-holes",
        type=int,
        default=256,
        metavar="PIXELS",
        help="harmonically fill enclosed tifxyz raster holes up to this area (0 disables)",
    )
    crop = parser.add_argument_group("optional VC3D output-canvas crop")
    crop.add_argument("--crop-y", type=int)
    crop.add_argument("--crop-x", type=int)
    crop.add_argument("--crop-height", type=int)
    crop.add_argument("--crop-width", type=int)
    parser.add_argument(
        "--context-halo",
        type=int,
        default=INK9UM_CONTEXT_HALO,
        metavar="PIXELS",
        help=(
            "real tifxyz/CT context rendered around a requested crop before "
            "inference (default: one complete 128-pixel model patch)"
        ),
    )
    parser.add_argument(
        "--allow-insufficient-context",
        action="store_true",
        help="permit a diagnostic run when the requested ROI has no complete model context",
    )


def _add_infer_options(
    parser: argparse.ArgumentParser, *, default_stride: int
) -> None:
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--stride",
        type=int,
        default=int(default_stride),
        help=(
            f"spatial inference stride (command default: {int(default_stride)}; "
            "96 is the author's released recipe and 32 is the continuous "
            "candidate phase ensemble)"
        ),
    )
    parser.add_argument(
        "--blend-mode", choices=("constant", "gaussian", "hann"), default="gaussian"
    )
    parser.add_argument(
        "--direction",
        choices=("forward", "reverse"),
        default="forward",
        help="normal-layer order; use a separate candidate id to compare reverse",
    )
    parser.add_argument(
        "--layer-start",
        type=int,
        help="first source layer to consider before the model's centered 17-layer crop",
    )
    parser.add_argument(
        "--layer-end",
        type=int,
        help="exclusive last source layer to consider (use with --layer-start for z-offset sweeps)",
    )
    parser.add_argument("--gpus", default="0")
    parser.add_argument(
        "--compile",
        action="store_true",
        help="enable torch.compile (off by default for Windows reliability)",
    )


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser("doctor", help="verify vendor files, imports, and CUDA")
    doctor.add_argument(
        "--build-model", action="store_true", help="also instantiate the published architecture"
    )

    fetch = commands.add_parser("fetch", help="run ink9um's vendored HF bucket downloader")
    fetch.add_argument("prefix")
    fetch.add_argument("destination", type=Path)
    fetch.add_argument("--workers", type=int, default=16)

    prepare = commands.add_parser(
        "prepare", help="build a VC3D-compatible native 28-slice surface volume"
    )
    _add_prepare_args(prepare)

    infer = commands.add_parser(
        "infer", help="run the pinned model on an existing surface volume"
    )
    infer.add_argument("surface_zarr", type=Path)
    infer.add_argument("checkpoint", type=Path)
    infer.add_argument("output_tif", type=Path)
    infer.add_argument(
        "--inference-mask",
        dest="inference_mask",
        type=Path,
        help=(
            "inference-support mask used for patch scheduling and pixelwise "
            "blending; do not pass a stricter review/validity mask here"
        ),
    )
    infer.add_argument(
        "--preview-mask",
        type=Path,
        help="optional validity mask for preview statistics only; display remains continuous",
    )
    infer.add_argument("--preview", type=Path)
    infer.add_argument("--log", type=Path)
    infer.add_argument(
        "--input-center",
        type=Path,
        help="literal center-channel audit PNG (default: beside output TIFF)",
    )
    infer.add_argument(
        "--input-layers",
        type=Path,
        help="literal selected-channel montage (default: beside output TIFF)",
    )
    _add_infer_options(
        infer, default_stride=INK9UM_PUBLISHED_INFERENCE_STRIDE
    )

    run = commands.add_parser(
        "run", help="prepare a candidate, infer ink, and render a preview"
    )
    _add_prepare_args(run)
    run.add_argument(
        "checkpoint",
        type=Path,
        nargs="?",
        default=published_checkpoint_path(),
        help=(
            "checkpoint path (default: the downloaded original seed-42 "
            "step-075000.pth; other checkpoint identities are rejected)"
        ),
    )
    _add_infer_options(
        run, default_stride=INK9UM_CONTINUOUS_INFERENCE_STRIDE
    )
    args = parser.parse_args(argv)
    return args


def _tee_logging(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s")
    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    old_handlers = list(root.handlers)
    for handler in old_handlers:
        root.removeHandler(handler)
    root.addHandler(stream)
    root.addHandler(file_handler)

    @contextlib.contextmanager
    def manager():
        try:
            yield
        finally:
            root.removeHandler(stream)
            root.removeHandler(file_handler)
            stream.close()
            file_handler.close()
            for handler in old_handlers:
                root.addHandler(handler)

    return manager()


def _inference_argv(
    args, surface: Path, checkpoint: Path, output: Path, mask: Path | None
) -> list[str]:
    argv = [
        str(surface),
        str(checkpoint),
        str(output),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.workers),
        "--stride",
        str(args.stride),
        "--blend-mode",
        args.blend_mode,
        "--direction",
        args.direction,
    ]
    if args.gpus:
        argv.extend(("--gpus", args.gpus))
    if args.layer_start is not None:
        argv.extend(("--layer-start", str(args.layer_start)))
    if args.layer_end is not None:
        argv.extend(("--layer-end", str(args.layer_end)))
    if mask is not None:
        argv.extend(("--mask-path", str(mask)))
    if not args.compile:
        argv.append("--no-compile")
    return argv


def _log_stitching_contract(stride: int) -> None:
    stride = int(stride)
    if stride == INK9UM_PUBLISHED_INFERENCE_STRIDE:
        LOGGER.info(
            "Using the author's published 128-pixel patch / stride=%d inference recipe.",
            stride,
        )
    elif stride == INK9UM_CONTINUOUS_INFERENCE_STRIDE:
        LOGGER.warning(
            "Using stride=%d dense phase ensembling. This can reduce patch-phase "
            "texture, but it does not reproduce the author's released recipe "
            "(stride=%d).",
            stride,
            INK9UM_PUBLISHED_INFERENCE_STRIDE,
        )
    else:
        LOGGER.warning(
            "Using non-reference inference stride=%d (published=%d).",
            stride,
            INK9UM_PUBLISHED_INFERENCE_STRIDE,
        )


def _infer_input_paths(args) -> tuple[Path, Path]:
    """Choose deterministic audit paths beside a standalone prediction."""

    stem = args.output_tif.stem
    stem = stem.removesuffix("_prediction")
    center = args.input_center or args.output_tif.with_name(stem + "_input_center.png")
    layers = args.input_layers or args.output_tif.with_name(stem + "_input_layers.png")
    return center, layers


def _doctor(build_model: bool) -> int:
    paths = vendor_paths()
    activate_vendored_runtime()
    import numpy
    import scipy
    import tifffile
    import timm
    import torch
    import zarr

    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "vendor": {key: str(value) for key, value in paths.items()},
        "versions": {
            "torch": torch.__version__,
            "timm": timm.__version__,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "zarr": zarr.__version__,
            "tifffile": tifffile.__version__,
        },
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    if build_model:
        from koine_machines.models.make_model import make_model

        config_path = paths["runtime"] / "configs" / "aligned21_hybrid_3d2d.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        model = make_model(config)
        report["model_parameters"] = sum(
            parameter.numel() for parameter in model.parameters()
        )
        report["model_type"] = config["model_type"]
    print(json.dumps(report, indent=2))
    return 0


def _run_upstream_script(name: str, argv: list[str]) -> int:
    script = vendor_paths()["ink9um"] / "scripts" / name
    command = [sys.executable, str(script), *argv]
    return subprocess.run(command, check=False).returncode


def _prepare(args, paths: dict[str, Path]) -> dict:
    crop_values = (args.crop_y, args.crop_x, args.crop_height, args.crop_width)
    if any(value is not None for value in crop_values) and not all(
        value is not None for value in crop_values
    ):
        raise ValueError(
            "--crop-y, --crop-x, --crop-height, and --crop-width must be used together"
        )
    crop_yxhw = (
        tuple(int(value) for value in crop_values)
        if all(value is not None for value in crop_values)
        else None
    )
    if (args.axis_y is None) != (args.axis_x is None):
        raise ValueError("--axis-y and --axis-x must be used together")
    axis_yx = (
        (float(args.axis_y), float(args.axis_x))
        if args.axis_y is not None
        else None
    )
    source = build_volume_source(
        raw_zarr=args.raw_zarr,
        raw_cubes=args.raw_cubes,
        raw_level=args.raw_level,
    )
    scan_voxel_um = (
        float(args.source_voxel_um)
        if args.source_voxel_um is not None
        else getattr(source, "voxel_size_um", None)
    )
    prepared_tifxyz = args.tifxyz
    geometry_preparation: dict[str, object] = {
        "input_tifxyz": str(args.tifxyz.resolve()),
        "target_scan_voxel_um": scan_voxel_um,
        "lattice_transform": None,
        "normal_displacement_fit": None,
    }
    affine = (
        _load_xyz_affine(args.tifxyz_to_raw_affine)
        if args.tifxyz_to_raw_affine is not None
        else None
    )
    if args.tifxyz_voxel_um is not None or affine is not None:
        if scan_voxel_um is None:
            raise ValueError(
                "cannot transform tifxyz into the raw scan lattice without its "
                "pitch; use a path containing the pitch or pass --source-voxel-um"
            )
        tifxyz_voxel_um = (
            float(args.tifxyz_voxel_um)
            if args.tifxyz_voxel_um is not None
            else float(scan_voxel_um)
        )
        lattice_tifxyz = paths["root"] / "geometry_scan_lattice_tifxyz"
        transform_report = transform_tifxyz_lattice(
            prepared_tifxyz,
            lattice_tifxyz,
            source_voxel_um=tifxyz_voxel_um,
            target_voxel_um=float(scan_voxel_um),
            source_xyz_to_target_xyz=affine,
        )
        prepared_tifxyz = lattice_tifxyz
        geometry_preparation["lattice_transform"] = transform_report.as_dict()
    if args.sheet_volume is not None:
        if scan_voxel_um is None:
            raise ValueError(
                "cannot fit in physical units without the target scan pitch; "
                "pass --source-voxel-um (9.362 for the native PHerc scan)"
            )
        if axis_yx is None:
            raise ValueError(
                "--sheet-volume requires --axis-y and --axis-x so positive normal "
                "displacement has an unambiguous inward direction"
            )
        fit_tifxyz = paths["root"] / "geometry_sheet_fit_tifxyz"
        fit_report = fit_tifxyz_normal_displacement(
            prepared_tifxyz,
            fit_tifxyz,
            args.sheet_volume,
            axis_yx=axis_yx,
            sheet_level=args.sheet_level,
            scan_voxel_um=float(scan_voxel_um),
            threshold=args.sheet_threshold,
            search_radius_um=args.fit_search_radius_um,
            sample_step_um=args.fit_sample_step_um,
            smooth_sigma_um=args.fit_smooth_sigma_um,
            reference_offset_um=args.fit_reference_offset_um,
            volume_origin_zyx=(
                args.sheet_origin_z,
                args.sheet_origin_y,
                args.sheet_origin_x,
            ),
        )
        prepared_tifxyz = fit_tifxyz
        geometry_preparation["normal_displacement_fit"] = fit_report.as_dict()
    geometry_preparation["rendered_tifxyz"] = str(prepared_tifxyz.resolve())
    report = prepare_surface_volume(
        tifxyz_dir=prepared_tifxyz,
        source=source,
        output_zarr=paths["surface"],
        tile_size=args.tile_size,
        normal_step=args.normal_step,
        render_scale=args.render_scale,
        source_voxel_um=scan_voxel_um,
        target_voxel_um=args.target_voxel_um,
        flip_normal=args.flip_normal,
        fill_holes=args.fill_holes,
        candidate_id=paths["root"].name,
        crop_yxhw=crop_yxhw,
        normal_orientation=args.normal_orientation,
        axis_yx=axis_yx,
        inference_stride=getattr(args, "stride", INK9UM_INFERENCE_STRIDE),
        context_halo=args.context_halo,
    )
    report["geometry_preparation"] = geometry_preparation
    paths["prepare_report"].write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    crop_report = report["inference_crop"]
    LOGGER.info(
        "crop contract requested=%s render=%s roi_in_render=%s halo_tblr=%s "
        "lattice_phase=%s tail_phase=%s",
        crop_report["requested_crop_yxhw"],
        crop_report["render_crop_yxhw"],
        crop_report["requested_crop_in_render_yxhw"],
        crop_report["actual_halo_tblr"],
        crop_report["render_origin_lattice_phase_yx"],
        crop_report["forced_tail_patch_phase_yx"],
    )
    if not crop_report["full_halo_available"]:
        LOGGER.warning(
            "The canvas boundary clipped the requested %d-pixel halo to %s. "
            "Only output-context-mask pixels are scientifically reviewable.",
            crop_report["requested_halo"],
            crop_report["actual_halo_tblr"],
        )
    if not report["model_context_ok"]:
        message = (
            "requested ROI has no pixel with the "
            f"{report['model_context_radius']}-pixel context required by a "
            f"{report['model_patch_size']}x{report['model_patch_size']} model patch"
        )
        if not args.allow_insufficient_context:
            raise RuntimeError(
                message
                + "; refusing inference (pass --allow-insufficient-context for diagnostics)"
            )
        LOGGER.warning("%s; predictions are diagnostic only", message)
    return report


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "doctor":
        return _doctor(args.build_model)
    if args.command == "fetch":
        return _run_upstream_script(
            "fetch_bucket.py",
            [args.prefix, str(args.destination), "--workers", str(args.workers)],
        )
    if args.command == "prepare":
        cid = _candidate_id(args.tifxyz, args.id)
        paths = artifact_paths(args.out_root, cid)
        paths["root"].mkdir(parents=True, exist_ok=True)
        with _tee_logging(paths["log"]):
            LOGGER.info(
                "ink9um prepare start candidate=%s argv=%s",
                cid,
                sys.argv if argv is None else argv,
            )
            report = _prepare(args, paths)
            LOGGER.info("ink9um prepare summary=%s", json.dumps(report, sort_keys=True))
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "infer":
        checkpoint_sha256 = validate_published_checkpoint(args.checkpoint)
        log_path = args.log or args.output_tif.with_suffix(".log")
        preview_path = args.preview or args.output_tif.with_name(
            args.output_tif.stem + "_preview.png"
        )
        input_center_path, input_layers_path = _infer_input_paths(args)
        with _tee_logging(log_path):
            LOGGER.info("ink9um inference argv=%s", sys.argv if argv is None else argv)
            LOGGER.info(
                "validated published checkpoint path=%s sha256=%s",
                args.checkpoint.resolve(),
                checkpoint_sha256,
            )
            _log_stitching_contract(args.stride)
            input_report = surface_input_preview(
                args.surface_zarr,
                input_center_path,
                input_layers_path,
                mask_tif=args.inference_mask,
                layer_start=args.layer_start,
                layer_end=args.layer_end,
                direction=args.direction,
            )
            LOGGER.info(
                "detector input summary=%s", json.dumps(input_report, sort_keys=True)
            )
            rc = run_vendored_inference(
                _inference_argv(
                    args,
                    args.surface_zarr,
                    args.checkpoint,
                    args.output_tif,
                    args.inference_mask,
                )
            )
            if rc == 0:
                preview = prediction_preview(
                    args.output_tif,
                    preview_path,
                    mask_tif=args.preview_mask or args.inference_mask,
                )
                LOGGER.info("preview summary=%s", json.dumps(preview, sort_keys=True))
            LOGGER.info("ink9um inference exit=%d", rc)
        return rc

    cid = _candidate_id(args.tifxyz, args.id)
    checkpoint_sha256 = validate_published_checkpoint(args.checkpoint)
    paths = artifact_paths(args.out_root, cid)
    paths["root"].mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    with _tee_logging(paths["log"]):
        LOGGER.info(
            "ink9um run start candidate=%s argv=%s",
            cid,
            sys.argv if argv is None else argv,
        )
        LOGGER.info(
            "validated published checkpoint path=%s sha256=%s",
            args.checkpoint.resolve(),
            checkpoint_sha256,
        )
        _log_stitching_contract(args.stride)
        prepare_report = _prepare(args, paths)
        LOGGER.info("prepare summary=%s", json.dumps(prepare_report, sort_keys=True))
        input_report = surface_input_preview(
            paths["surface"],
            paths["input_center"],
            paths["input_layers"],
            mask_tif=paths["inference_mask"],
            layer_start=args.layer_start,
            layer_end=args.layer_end,
            direction=args.direction,
            crop_yxhw=tuple(
                int(value)
                for value in prepare_report["requested_crop_in_render_yxhw"]
            ),
        )
        LOGGER.info(
            "detector input summary=%s", json.dumps(input_report, sort_keys=True)
        )
        rc = run_vendored_inference(
            _inference_argv(
                args,
                paths["surface"],
                args.checkpoint,
                paths["prediction_context"],
                paths["inference_mask"],
            )
        )
        preview_report = None
        preview_all_report = None
        output_crop_report = None
        if rc == 0:
            output_crop_report = crop_inference_outputs(
                paths["prediction_context"],
                paths["prediction"],
                context_inference_mask_tif=paths["inference_mask"],
                output_inference_mask_tif=paths["output_inference_mask"],
                context_mask_tif=paths["mask"],
                output_mask_tif=paths["output_mask"],
                context_safe_mask_tif=paths["context_mask"],
                output_context_safe_mask_tif=paths["output_context_mask"],
                crop_yxhw=tuple(
                    int(value)
                    for value in prepare_report[
                        "requested_crop_in_render_yxhw"
                    ]
                ),
            )
            preview_all_report = prediction_preview(
                paths["prediction"],
                paths["preview_all"],
                mask_tif=paths["output_mask"],
            )
            preview_report = prediction_preview(
                paths["prediction"],
                paths["preview"],
                mask_tif=paths["output_context_mask"],
            )
            LOGGER.info(
                "context-safe preview summary=%s",
                json.dumps(preview_report, sort_keys=True),
            )
        finished = datetime.now(timezone.utc)
        run_report = {
            "schema": "scrollfiesta-ink9um-run-v3",
            "candidate_id": cid,
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_sha256,
            "inference": {
                "stride": int(args.stride),
                "blend_mode": args.blend_mode,
                "direction": args.direction,
                "layer_start": args.layer_start,
                "layer_end": args.layer_end,
                "batch_size": int(args.batch_size),
                "workers": int(args.workers),
                "gpus": args.gpus,
            },
            "started_utc": started.isoformat(),
            "finished_utc": finished.isoformat(),
            "wall_seconds": (finished - started).total_seconds(),
            "exit_code": rc,
            "prepare": prepare_report,
            "detector_input": input_report,
            "output_crop": output_crop_report,
            "preview": preview_report,
            "preview_all": preview_all_report,
            "artifacts": {key: str(value.resolve()) for key, value in paths.items()},
        }
        paths["run_report"].write_text(
            json.dumps(run_report, indent=2) + "\n", encoding="utf-8"
        )
        LOGGER.info("ink9um run summary=%s", json.dumps(run_report, sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
