"""
Entry point for running the transcribe-anything prgram.
"""

# flake8: noqa E501
# pylint: disable=too-many-branches,import-outside-toplevel

import argparse
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

# appdirs is used to get the cache directory
from appdirs import user_cache_dir  # type: ignore

from transcribe_anything.parse_whisper_options import parse_whisper_options
from transcribe_anything.util import detect_macos_x86_unsupported

HERE = Path(os.path.abspath(os.path.dirname(__file__)))
WHISPER_OPTIONS = HERE / "WHISPER_OPTIONS.json"

os.environ["PYTHONIOENCODING"] = "utf-8"

WHISPER_MODEL_OPTIONS = [
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "medium",
    "medium.en",
    "large-legacy",
    "large",
    "large-v2",
    "large-v3",
    "distil-whisper/distil-large-v2",
]

WHISPERX_VALUE_ARGS = [
    ("compute_type", "--compute_type"),
    ("min_speakers", "--min_speakers"),
    ("max_speakers", "--max_speakers"),
    ("align_model", "--align_model"),
    ("vad_method", "--vad_method"),
    ("chunk_size", "--chunk_size"),
]

WHISPERX_FLAG_ARGS = [
    ("diarize", "--diarize"),
    ("no_align", "--no_align"),
    ("highlight_words", "--highlight_words"),
]

INSANE_DEVICES = {"insane", "insane-flash"}


def route_whisperx_args(args: argparse.Namespace, unknown: list[str]) -> None:
    """Append WhisperX-only CLI args to unknown when the WhisperX backend is selected."""
    use_whisperx = args.device == "whisperx"
    align_for_insane = bool(getattr(args, "align", False)) and args.device in INSANE_DEVICES
    for attr, option in WHISPERX_VALUE_ARGS:
        value = getattr(args, attr)
        if value is None:
            continue
        if use_whisperx:
            unknown.extend([option, str(value)])
        elif attr == "align_model" and align_for_insane:
            # --align_model is also consumed by the insane --align post-pass;
            # the host plumbs args.align_model through transcribe().
            continue
        else:
            print(f"{option} only works with --device whisperx. Ignoring {option}")

    for attr, option in WHISPERX_FLAG_ARGS:
        if not getattr(args, attr):
            continue
        if use_whisperx:
            unknown.append(option)
        else:
            print(f"{option} only works with --device whisperx. Ignoring {option}")


def get_whisper_options() -> dict:
    """Get whisper options."""
    if not WHISPER_OPTIONS.exists():
        whisper_options = parse_whisper_options()
        WHISPER_OPTIONS.write_text(json.dumps(whisper_options, indent=4))
        return whisper_options
    file_age = time.time() - os.path.getmtime(WHISPER_OPTIONS)
    if file_age > 60 * 60 * 24 * 7:  # 1 week
        whisper_options = parse_whisper_options()
        WHISPER_OPTIONS.write_text(json.dumps(whisper_options, indent=4))
        return whisper_options
    return json.loads(WHISPER_OPTIONS.read_text())


def parse_arguments() -> argparse.Namespace:
    """Parse arguments."""
    whisper_options = get_whisper_options()
    help_str = "Any unrecognized args are assumed to be for the selected whisper backend and will be passed through."
    parser = argparse.ArgumentParser(description=help_str)
    parser.add_argument(
        "url_or_file",
        help="Provide file path or url (includes youtube/facebook/twitter/etc)",
        nargs="?",
    )
    parser.add_argument(
        "--query-gpu-json-path",
        help=("Query the GPU and store it in the given path," " warning takes a long time on first load!"),
        type=Path,
    )
    parser.add_argument(
        "--clear-nvidia-cache",
        help="Clear the NVIDIA detection cache to force re-detection",
        action="store_true",
    )
    parser.add_argument(
        "--output_dir",
        help="Provide output directory name,d efaults to the filename of the file.",
        default=None,
    )
    parser.add_argument(
        "--model",
        help="name of the Whisper model to us",
        default="small",
        choices=WHISPER_MODEL_OPTIONS,
    )
    parser.add_argument(
        "--task",
        help="whether to perform transcription or translation",
        default="transcribe",
        choices=whisper_options["task"],
    )
    parser.add_argument(
        "--language",
        help="language to the target audio is in, default None will auto-detect",
        default=None,
        choices=[None] + whisper_options["language"],
    )
    choices = [None, "cpu", "cuda", "xpu", "insane", "insane-flash", "whisperx", "sensevoice"]
    if platform.system() == "Darwin":
        choices.extend(["mlx", "mps"])  # mps for backward compatibility
        if platform.machine() == "arm64":
            choices.append("parakeet")  # FluidAudio/CoreML Parakeet v3, see README
    parser.add_argument(
        "--device",
        help="device to use for processing, None will auto select CUDA if available or else CPU. On Apple Silicon, 'parakeet' runs FluidAudio/CoreML Parakeet v3 (English and 24 European languages, word timestamps).",
        default=None,
        choices=choices,
    )
    parser.add_argument(
        "--hf_token",
        help="huggingface token to use for downloading models",
        default=None,
    )
    parser.add_argument(
        "--save_hf_token",
        help="save huggingface token to a file for future use",
        action="store_true",
    )
    parser.add_argument(
        "--diarization_model",
        help=("Name of the pretrained model/ checkpoint to perform diarization." + " (default: pyannote/speaker-diarization). Only works for --device insane/insane-flash."),
        default="pyannote/speaker-diarization-3.1",
    )
    parser.add_argument(
        "--timestamp",
        help=("Whisper supports both chunked as well as word level timestamps. (default: chunk)." + " Only works for --device insane/insane-flash."),
        choices=["chunk", "word"],
        default=None,
    )
    parser.add_argument(
        "--compute_type",
        help="WhisperX compute type. Only works for --device whisperx.",
        default=None,
    )
    parser.add_argument(
        "--diarize",
        help="Enable WhisperX speaker diarization. Only works for --device whisperx.",
        action="store_true",
    )
    parser.add_argument(
        "--min_speakers",
        help="Minimum speaker count for WhisperX diarization. Only works for --device whisperx.",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--max_speakers",
        help="Maximum speaker count for WhisperX diarization. Only works for --device whisperx.",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--align_model",
        help=(
            "Alignment model to use. Wav2vec2 model id for forced alignment. "
            "Applies to --device whisperx (always on by default) and to "
            "--device insane / --device insane-flash when --align is passed."
        ),
        default=None,
    )
    parser.add_argument(
        "--no_align",
        help="Disable WhisperX forced alignment. Only works for --device whisperx.",
        action="store_true",
    )
    parser.add_argument(
        "--align",
        help=(
            "Run a WhisperX wav2vec2 forced-alignment post-pass on the transcript "
            "to replace HF Whisper's segment-level timestamps with phoneme-precise "
            "word-level timing. Only applies to --device insane and --device "
            "insane-flash (WhisperX already aligns by default). Reuses the WhisperX "
            "iso-env, so no new deps land in the insane env."
        ),
        action="store_true",
    )
    parser.add_argument(
        "--highlight_words",
        help="Enable WhisperX word highlighting in subtitle output. Only works for --device whisperx.",
        action="store_true",
    )
    parser.add_argument(
        "--vad_method",
        help="WhisperX VAD method. Only works for --device whisperx.",
        default=None,
    )
    parser.add_argument(
        "--chunk_size",
        help="WhisperX chunk size. Only works for --device whisperx.",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--embed",
        help="whether to embed the translation file into the output file",
        action="store_true",
    )
    parser.add_argument(
        "--initial_prompt",
        help="Initial prompt to provide context for transcription. Useful for custom vocabulary, names, or domain-specific terms. Example: 'The speaker discusses AI, machine learning, and neural networks.'",
        default=None,
        type=str,
    )
    parser.add_argument(
        "--prompt_file",
        help="Path to a text file containing the initial prompt. Alternative to --initial_prompt.",
        default=None,
        type=str,
    )
    parser.add_argument(
        "--remote",
        help=("URL of a transcribe-anything daemon to use instead of running locally. " "Also reads TRANSCRIBE_ANYTHING_REMOTE."),
        default=None,
    )
    parser.add_argument(
        "--token",
        help=("Auth token for the remote daemon (Authorization: Bearer). " "Also reads TRANSCRIBE_ANYTHING_TOKEN."),
        default=None,
    )
    parser.add_argument(
        "--stream-in",
        action="store_true",
        help=(
            "Realtime mode (#124): read PCM16-LE mono audio from stdin and stream transcripts "
            "to stdout as they arrive. Requires --remote pointing at a daemon with --allow-stream. "
            "Example: arecord -f S16_LE -c 1 -r 16000 -t raw - | "
            "transcribe-anything --remote ws://127.0.0.1:8765 --stream-in"
        ),
    )
    # add extra options that are passed into the transcribe function
    args, unknown = parser.parse_known_args()
    if args.url_or_file is None and args.query_gpu_json_path is None and not getattr(args, "clear_nvidia_cache", False) and not getattr(args, "stream_in", False):
        print("No file or url provided")
        parser.print_help()
        sys.exit(1)

    # Handle prompt arguments
    if args.initial_prompt and args.prompt_file:
        print("Error: Cannot specify both --initial_prompt and --prompt_file")
        sys.exit(1)

    if args.prompt_file:
        try:
            with open(args.prompt_file, "r", encoding="utf-8") as f:
                args.initial_prompt = f.read().strip()
        except FileNotFoundError:
            print(f"Error: Prompt file not found: {args.prompt_file}")
            sys.exit(1)
        except Exception as e:
            print(f"Error reading prompt file: {e}")
            sys.exit(1)

    args.unknown = unknown
    return args


def main() -> int:
    """Main entry point for the command line tool."""
    # `transcribe-anything serve …` is shorthand for the dedicated daemon launcher.
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        from transcribe_anything.cli_serve import main as serve_main

        return serve_main(sys.argv[2:])

    unsupported_msg = detect_macos_x86_unsupported()
    if unsupported_msg is not None:
        print(unsupported_msg, file=sys.stderr)
        return 1
    args = parse_arguments()
    unknown = args.unknown

    # Handle clear NVIDIA cache option
    if getattr(args, "clear_nvidia_cache", False):
        from transcribe_anything.util import clear_nvidia_cache

        clear_nvidia_cache()
        print("NVIDIA detection cache cleared successfully.")
        return 0

    if args.query_gpu_json_path is not None:
        from transcribe_anything.insanely_fast_whisper import get_cuda_info

        json_str = get_cuda_info().to_json_str()
        path: Path = args.query_gpu_json_path
        path.write_text(json_str, encoding="utf-8")
        return 0
    if args.model == "large-legacy":
        args.model = "large"
    elif args.model == "large":
        print("Defaulting to large-v3 model for --model large," + " use --model large-legacy for the old model")
        args.model = "large-v3"
    elif args.model is None and args.device in INSANE_DEVICES:
        print(f"Defaulting to large-v3 model for --device {args.device}")
        args.model = "large-v3"

    hf_token_path = Path(user_cache_dir(), "hf_token.txt")
    if args.hf_token is None:
        args.hf_token = os.environ.get("HF_TOKEN", None)
        if args.hf_token is None and hf_token_path.exists():
            # read from file
            args.hf_token = hf_token_path.read_text(encoding="utf-8").strip() or None
        if args.hf_token is None:
            args.diarization_model = None
    if args.save_hf_token:
        hf_token_path.write_text(args.hf_token or "", encoding="utf-8")
        print("Saved huggingface token to", hf_token_path)

    # For now, just stuff --diarization_model and --timestamp into unknown
    if args.diarization_model:
        if args.device not in INSANE_DEVICES:
            print("--diarization_model only works with --device insane/insane-flash. Ignoring --diarization_model")
        else:
            unknown.append("--diarization_model")
            unknown.append(args.diarization_model)

    if args.timestamp:
        if args.device not in INSANE_DEVICES:
            print("--timestamp only works with --device insane/insane-flash. Ignoring --timestamp")
        else:
            # unknown.append(f"--timestamp {args.timestamp}")
            unknown.append("--timestamp")
            unknown.append(args.timestamp)

    align = bool(getattr(args, "align", False))
    align_model = getattr(args, "align_model", None)
    if align and args.device not in INSANE_DEVICES:
        print("--align only works with --device insane/insane-flash. Ignoring --align")
        align = False

    route_whisperx_args(args, unknown)

    # Add initial_prompt to other_args if specified
    if args.initial_prompt:
        if unknown is None:
            unknown = []
        unknown.extend(["--initial_prompt", args.initial_prompt])
        print(f"Using initial prompt: {args.initial_prompt[:100]}{'...' if len(args.initial_prompt) > 100 else ''}")

    if unknown:
        print(f"Args passed to whisper backend: {unknown}")
    print(f"Running transcribe_audio on {args.url_or_file}")

    from transcribe_anything.client import resolve_remote_and_token

    remote, token = resolve_remote_and_token(
        remote_arg=getattr(args, "remote", None),
        token_arg=getattr(args, "token", None),
    )
    if remote and getattr(args, "stream_in", False):
        from transcribe_anything.client import (
            RemoteTranscriberError,
            stream_pcm_from_stdin,
        )

        # --stream-in: pipe stdin PCM to the daemon's WS /v1/stream and
        # print transcripts as they arrive. The daemon must be on a
        # WebSocket URL (ws:// or wss://) — http(s):// is auto-rewritten.
        print(f"Streaming to remote daemon at {remote}", file=sys.stderr)
        try:
            stream_pcm_from_stdin(
                remote=remote,
                token=token,
                model=args.model if args.model != "None" else None,
                language=args.language if args.language != "None" else None,
            )
            return 0
        except KeyboardInterrupt:
            print("KeyboardInterrupt", file=sys.stderr)
            return 130
        except RemoteTranscriberError as e:
            sys.stderr.write(f"Error: {e}\nwhile streaming to {remote}\n")
            return 1
        except Exception as e:  # pylint: disable=broad-except
            stack = traceback.format_exc()
            sys.stderr.write(f"Error: {e}\n{stack}\nwhile streaming to {remote}\n")
            return 1

    if remote:
        from transcribe_anything.client import (
            RemoteTranscriberError,
            transcribe_remote,
        )

        print(f"Submitting to remote daemon at {remote}")
        try:
            transcribe_remote(
                url_or_file=args.url_or_file,
                remote=remote,
                output_dir=args.output_dir,
                token=token,
                model=args.model if args.model != "None" else None,
                task=args.task,
                language=args.language if args.language != "None" else None,
                initial_prompt=args.initial_prompt,
                align=align,
                align_model=align_model if align else None,
                other_args=unknown,
                embed=args.embed,
            )
        except KeyboardInterrupt:
            print("KeyboardInterrupt")
            return 1
        except RemoteTranscriberError as e:
            sys.stderr.write(f"Error: {e}\nwhile submitting {args.url_or_file} to {remote}\n")
            return 1
        except Exception as e:  # pylint: disable=broad-except
            stack = traceback.format_exc()
            sys.stderr.write(f"Error: {e}\n{stack}\nwhile submitting {args.url_or_file} to {remote}\n")
            return 1
        return 0

    try:
        from transcribe_anything.api import transcribe

        transcribe(
            url_or_file=args.url_or_file,
            output_dir=args.output_dir,
            model=args.model if args.model != "None" else None,
            task=args.task,
            language=args.language if args.language != "None" else None,
            device=args.device,
            embed=args.embed,
            hugging_face_token=args.hf_token,
            other_args=unknown,
            align=align,
            align_model=align_model if align else None,
        )
    except KeyboardInterrupt:
        print("KeyboardInterrupt")
        return 1
    except Exception as e:  # pylint: disable=broad-except
        stack = traceback.format_exc()
        sys.stderr.write(f"Error: {e}\n{stack}\nwhile processing {args.url_or_file}\n")
        return 1
    return 0


if __name__ == "__main__":
    # push sys argv prior to call
    here = Path(os.path.abspath(os.path.dirname(__file__)))
    project_root = here.parent.parent
    localfile_dir = project_root / "tests" / "localfile"
    os.chdir(localfile_dir)
    # sys.argv.append("test.wav")
    # sys.argv.append("--model")
    # sys.argv.append("large")
    # sys.argv.append('--initial_prompt "What is your name?"')
    sys.argv.append("video.mp4")
    sys.argv.append("--language")
    sys.argv.append("en")
    sys.argv.append("--model")
    sys.argv.append("tiny")
    sys.exit(main())
