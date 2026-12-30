"""Command line: ``edes-localizer demo | run | evaluate | echonet-labels``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def _add_method_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("method (the defaults are the published settings)")
    group.add_argument(
        "--peak-prominence", "--prominence", type=float, default=0.6, metavar="P",
        help="how far a peak must stand out, in z-score units (default: 0.6)",
    )
    group.add_argument(
        "--no-padding", action="store_true",
        help="do not pad the ends of the signal (the paper's sensitivity analysis)",
    )
    group.add_argument(
        "--device", default=None, metavar="NAME",
        help="cuda, cuda:0 or cpu (default: the GPU if there is one)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edes-localizer",
        description="Find end-diastolic and end-systolic frames in echo videos without labels.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    demo = commands.add_parser("demo", help="check the installation on a made-up video")
    demo.add_argument("-o", "--output", default="edes_demo", metavar="DIR")
    demo.add_argument("--device", default=None, metavar="NAME")

    run = commands.add_parser("run", help="find candidate frames in your videos (no labels needed)")
    run.add_argument("inputs", nargs="+", metavar="VIDEO_OR_FOLDER",
                     help="videos, folders of videos, or .txt files listing one video per line")
    run.add_argument("-o", "--output", default="edes_results", metavar="DIR")
    run.add_argument("--fps", type=float, default=None,
                     help="frame rate, if the one stored in the video is wrong")
    run.add_argument("--no-plots", action="store_true", help="write results.csv only")
    _add_method_options(run)

    ev = commands.add_parser("evaluate", help="compare with expert ED/ES frames (Excel report)")
    ev.add_argument("--input-csv", "--labels", required=True, metavar="FILE",
                    help="table (.csv or .xlsx) with file names and expert ED/ES frame numbers")
    ev.add_argument("--video-directory", "--videos", default=None, metavar="DIR",
                    help="folder with the videos (not needed if the table has a Video_Path column)")
    ev.add_argument("-o", "--output-excel", default="edes_evaluation.xlsx", metavar="FILE")
    ev.add_argument("--prediction-mode", choices=["gt_guided", "independent"], default="gt_guided",
                    help="gt_guided: nearest detected frame to each expert frame, as in the paper "
                         "(default). independent: strongest peak/trough pair, labels not used")
    ev.add_argument("--evaluation-fps", type=float, default=30.0, metavar="FPS",
                    help="frame rate for the extra 'Standardized' ms columns (default: 30)")
    ev.add_argument("--checkpoint-every", type=int, default=500, metavar="N",
                    help="save the workbook every N videos; 0 turns it off (default: 500)")
    ev.add_argument("--start-index", type=int, default=None, metavar="N",
                    help="first row to process, counted from 0 (to split a job)")
    ev.add_argument("--end-index", type=int, default=None, metavar="N",
                    help="stop before this row")
    echonet = ev.add_argument_group("EchoNet-Dynamic")
    echonet.add_argument("--filelist", default=None, metavar="FILE",
                         help="EchoNet's FileList.csv, for the true frame rates")
    echonet.add_argument("--split", default=None, metavar="NAME",
                         help="only this split: TRAIN, VAL or TEST (needs --filelist)")
    names = ev.add_argument_group("column names (only if they are not found automatically)")
    names.add_argument("--video-path-column", default=None, metavar="NAME")
    names.add_argument("--file-name-column", default=None, metavar="NAME")
    names.add_argument("--fps-column", default=None, metavar="NAME")
    names.add_argument("--gt-edv-column", "--ed-column", default=None, metavar="NAME")
    names.add_argument("--gt-esv-column", "--es-column", default=None, metavar="NAME")
    _add_method_options(ev)

    labels = commands.add_parser("echonet-labels",
                                 help="make ED/ES frame labels from EchoNet's VolumeTracings.csv")
    labels.add_argument("--echonet-dir", required=True, metavar="DIR",
                        help="the EchoNet-Dynamic folder that holds VolumeTracings.csv")
    labels.add_argument("-o", "--output", default="echonet_labels.csv", metavar="FILE")
    return parser


def _demo(args: argparse.Namespace) -> int:
    from .demo import make_demo_video
    from .method import load_video_frames, localize
    from .plotting import save_plot

    output = Path(args.output)
    video = output / "demo_video.avi"
    ed, es = make_demo_video(video)
    result = localize(video, device=args.device)
    frames, _ = load_video_frames(video)
    save_plot(result, output / "demo_result.png", frames=frames, title="Synthetic demo video")

    print(f"True ED frames:   {ed}")
    print(f"True ES frames:   {es}")
    print(f"Detected peaks:   {result.peaks}")
    print(f"Detected troughs: {result.troughs}")
    print("(The first and last frames can also be listed; that is expected.)")
    print(f"Video and picture saved in: {output.resolve()}")
    if all(min(abs(c - truth) for c in result.candidates) <= 2 for truth in ed + es):
        print("OK: EDES-Localizer is installed and working.")
        return 0
    print("PROBLEM: the demo frames were not found. Please open an issue on GitHub.")
    return 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "demo":
            return _demo(args)

        if args.command == "echonet-labels":
            from .echonet import echonet_labels

            table = echonet_labels(args.echonet_dir)
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(args.output, index=False)
            print(f"Saved labels for {len(table)} videos to: {args.output}")
            return 0

        from .batch import PipelineConfig, process_csv, run_videos

        config = PipelineConfig(peak_prominence=args.peak_prominence, pad=not args.no_padding)
        if args.command == "run":
            results = run_videos(
                args.inputs, args.output, fps=args.fps, config=config,
                plots=not args.no_plots, device=args.device,
            )
            return 0 if (results["Status"] == "OK").any() else 1

        config.prediction_mode = args.prediction_mode
        config.evaluation_fps = args.evaluation_fps
        config.checkpoint_every = args.checkpoint_every
        results = process_csv(
            input_csv=args.input_csv,
            output_excel=args.output_excel,
            config=config,
            video_path_column=args.video_path_column,
            fps_column=args.fps_column,
            gt_edv_column=args.gt_edv_column,
            gt_esv_column=args.gt_esv_column,
            file_name_column=args.file_name_column,
            video_directory=args.video_directory,
            filelist_path=args.filelist,
            split=args.split,
            start_index=args.start_index,
            end_index=args.end_index,
            device=args.device,
        )
        return 0 if (results["Processing_Status"] == "OK").any() else 1
    except (OSError, ValueError, KeyError) as error:
        message = error.args[0] if isinstance(error, KeyError) and error.args else error
        print(f"ERROR: {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
