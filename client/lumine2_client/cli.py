"""Command line, prompt loading, and startup for the evaluation loop."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys

from lumine2_client.config import CONFIG_PATH, apply_config
from lumine2_client.env.stop_hotkey import StopController
from lumine2_client.model.action_protocol import ACTION_FPS, OBS_FPS
from lumine2_client.model.frame_size import DEFAULT_FRAME_SIZE, parse_frame_size
from lumine2_client.model.interruptible import InterruptibleModel
from lumine2_client.paths import PROMPT_ROOT


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Manually open a game and run real-time evaluation. Press Ctrl+F12 to stop.")
    parser.add_argument("--instruction",
                        help="Task instruction; overrides games.<game>.instruction and "
                             "default_instruction in config.json")
    parser.add_argument("--process-name",
                        help="Running game executable name, e.g. GTA5.exe (used to focus the game window); "
                             "overrides games.<game>.process_name in config.json")
    parser.add_argument("--game", help="Prompt name in prompts/games/; omit to choose interactively")
    parser.add_argument("--prompt", type=Path, metavar="PATH",
                        help="External prompt file (.txt). Supports either a full prompt (containing the action "
                             "protocol header) or a game-controls snippet (auto-prepends the built-in protocol header)")
    parser.add_argument("--prompt-lang", choices=("en", "zh", "cn"),
                        help="Prompt language for protocol header and mode ending (default: inferred from filename or content)")
    parser.add_argument("--start-delay", type=float, default=5,
                        help="Seconds before focusing/controlling the game (default: %(default)s)")
    parser.add_argument("--monitor-index", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="0 runs until Ctrl+F12")
    parser.add_argument("--frame-size", default=None,
                        help="Max model input resolution WxH (e.g. 1280x720, 960x540, 864x480, 640x360, or auto; capped at 1920x1080; overrides LUMINE_FRAME_SIZE, default: 1280x720)")
    parser.add_argument("--no-crop-window", action="store_true",
                        help="Capture the full monitor instead of cropping to the focused game window")
    parser.add_argument("--user-mouse-pause-ms", type=float, default=0.0,
                        help="Pause agent for N ms after physical user mouse input (0 disables; try 750 when enabling; default: %(default)s)")
    parser.add_argument("--execution-data-path", type=Path)
    parser.add_argument("--config", type=Path,
                        help=f"JSON config file (default: {CONFIG_PATH.name} in the client directory)")
    parser.add_argument("--model-api-url", metavar="URL",
                        help="Use a compatible model service for this run; overrides MODEL_API_URL and MODEL_BASE_URL")
    args = parser.parse_args(argv)
    if args.game is not None and args.prompt is not None:
        parser.error("--game and --prompt cannot be used together")
    if args.prompt_lang == "cn":
        args.prompt_lang = "zh"
    if args.model_api_url is not None:
        from lumine2_client.model.client import normalize_endpoint

        try:
            args.model_api_url = normalize_endpoint(args.model_api_url)
        except ValueError as exc:
            parser.error(f"--model-api-url: {exc}")
    if args.process_name is not None:
        args.process_name = args.process_name.strip()
        if not args.process_name:
            parser.error("--process-name must not be empty")
    if args.instruction is not None and not args.instruction.strip():
        parser.error("--instruction must not be empty")
    if not 0 <= args.start_delay < float("inf"):
        parser.error("--start-delay must be finite and >= 0")
    if not 0 <= args.user_mouse_pause_ms < float("inf"):
        parser.error("--user-mouse-pause-ms must be finite and >= 0")
    if args.monitor_index < 1 or args.max_steps < 0:
        parser.error("--monitor-index must be >= 1 and --max-steps must be >= 0")
    args.frame_size = args.frame_size or os.environ.get("LUMINE_FRAME_SIZE") or DEFAULT_FRAME_SIZE
    try:
        parse_frame_size(args.frame_size)
    except ValueError as exc:
        parser.error(f"--frame-size: {exc}")
    return args


# prompts/games/<game>.txt holds official benchmarked presets;
# prompts/base/protocol[.en].txt holds the canonical action-protocol header prepended to
# snippet-only prompts, and prompts/modes/<mode>[.en].txt supplies the mode-specific ending.
BASE_ROOT = PROMPT_ROOT / "base"
GAME_ROOT = PROMPT_ROOT / "games"
MODE_ROOT = PROMPT_ROOT / "modes"
_PROTOCOL_MARKER = "<|action_start|>"


def _contains_cjk(text):
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def prompt_language(game, *, content=None, explicit=None):
    """Prompt language: explicit override > filename suffix > content CJK check > zh."""
    if explicit is not None:
        return "zh" if explicit == "cn" else explicit
    stem = game.rsplit("/", 1)[-1]
    if stem.endswith(("_en", "-en")):
        return "en"
    if stem.endswith(("_cn", "-cn", "_zh", "-zh")):
        return "zh"
    if content is not None:
        return "zh" if _contains_cjk(content) else "en"
    return "zh"


def list_games():
    """Official prompt names in prompts/games/, which are also the game names in config.json."""
    return sorted((path.stem for path in GAME_ROOT.glob("*.txt")), key=str.casefold)


def resolve_game_prompt_path(game):
    """Resolve a built-in '<name>' game identifier to its prompt file."""
    if "/" in game or "\\" in game or Path(game).name != game or game in {".", ".."}:
        raise ValueError(f"Invalid game prompt name: {game!r}")
    path = GAME_ROOT / f"{game}.txt"
    if not path.is_file():
        raise ValueError(f"No prompt for game {game!r}; omit --game to list and choose one.")
    return path


def select_game(args, games):
    """Resolve --prompt or --game (or ask interactively) before connecting to the model server."""
    if getattr(args, "prompt", None) is not None:
        prompt_path = Path(args.prompt)
        if not prompt_path.is_file():
            raise ValueError(f"Prompt file not found: {prompt_path}")
        return None
    if not games:
        raise ValueError(f"No game prompts found in {GAME_ROOT}")
    if args.game is None:
        print(f"Select a game prompt ({GAME_ROOT}):", flush=True)
        for index, game in enumerate(games, 1):
            print(f"  {index}. {game}")
        while True:
            try:
                choice = input("Enter a game number or full game name: ").strip()
            except EOFError as exc:
                raise ValueError("Cannot choose interactively; pass --game with a prompt name.") from exc
            if choice in games:
                args.game = choice
                break
            if choice.isdecimal() and 1 <= int(choice) <= len(games):
                args.game = games[int(choice) - 1]
                break
            print("Invalid choice; enter a number or full game name from the list.", flush=True)
    if args.game not in games:
        raise ValueError(f"No prompt for game {args.game!r}; omit --game to list and choose one.")
    return args.game


def load_prompt_file(prompt_path, mode, *, lang=None, name=None):
    """Load an external or built-in prompt file in dual mode (full prompt or controls snippet)."""
    path = Path(prompt_path)
    if not path.is_file():
        raise ValueError(f"Prompt file not found: {path}")
    body = path.read_text(encoding="utf-8-sig").rstrip()
    if not body:
        raise ValueError(f"Empty system prompt: {path}")

    resolved_lang = prompt_language(name or path.stem, content=body, explicit=lang)
    suffix = "" if resolved_lang == "zh" else f".{resolved_lang}"
    has_protocol = _PROTOCOL_MARKER in body
    has_instruction = "<instruction>" in body

    parts = []
    labels = []
    if not has_protocol:
        base_path = BASE_ROOT / f"protocol{suffix}.txt"
        parts.append(base_path.read_text(encoding="utf-8-sig").rstrip())
        labels.append(base_path.name)
    parts.append(body)
    labels.append(str(path))
    if not has_instruction:
        mode_path = MODE_ROOT / f"{mode}{suffix}.txt"
        parts.append(mode_path.read_text(encoding="utf-8-sig").strip())
        labels.append(mode_path.name)

    kind = "full prompt" if has_protocol else "prompt snippet"
    print(f"Using game {kind} ({mode} mode, {resolved_lang}): {' + '.join(labels)}", flush=True)
    return "\n\n".join(parts)


def load_prompt(game, mode, *, lang=None):
    """Join the shared game prompt with the ending for the server-selected mode."""
    game_path = resolve_game_prompt_path(game)
    return load_prompt_file(game_path, mode, lang=lang, name=game)


def build_system_prompt(template, instruction, history_rounds=None):
    """Fill the runtime placeholders of a complete system prompt template."""
    if "<instruction>" not in template:
        raise ValueError("System prompt template is missing the <instruction> placeholder")
    if "<history_rounds>" in template:
        if history_rounds is None:
            raise ValueError("Template contains <history_rounds>, but the server did not report reasoning_history_rounds")
        template = template.replace("<history_rounds>", str(history_rounds))
    return template.replace("<instruction>", instruction)


def run_evaluation(run_loop, argv=None):
    args = parse_args(argv)
    games = list_games()
    select_game(args, games)
    apply_config(args, games)
    print(f"Instruction: {args.instruction}", flush=True)
    print(f"Keys released at batch handoff: {', '.join(sorted(args.handoff_release_keys)) or '(none)'}", flush=True)
    from lumine2_client.env.game_env import CAPTURE_BEFORE_COUNTDOWN, GeneralGameEnv
    from lumine2_client.model.client import make_model_client
    from lumine2_client.model.inference import set_target_frame_size
    resolved_size = set_target_frame_size(args.frame_size)
    size_label = f"{resolved_size[0]}x{resolved_size[1]}" if resolved_size else "auto (capped at 1920x1080)"
    # Window cropping is implemented for Windows only; Linux captures the monitor.
    crop_to_window = not args.no_crop_window and sys.platform == "win32"
    print(f"Capture: {'game window crop' if crop_to_window else 'full monitor'} -> model input {size_label}", flush=True)
    save_path = args.execution_data_path or Path(
        f"execution_data/general_game_async_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Execution log: {save_path.resolve()}", flush=True)
    print("Press Ctrl+F12 to stop at any time (Ctrl+C also works).", flush=True)
    try:
        with StopController() as stop, make_model_client(endpoint=args.model_api_url) as client:
            server_config = stop.call(client.check_server_config, log_path=save_path)
            if args.prompt is not None:
                prompt = load_prompt_file(args.prompt, client.mode, lang=args.prompt_lang)
            else:
                prompt = load_prompt(args.game, client.mode, lang=args.prompt_lang)
            system_prompt = build_system_prompt(
                prompt, args.instruction, server_config.get("reasoning_history_rounds"))
            model = InterruptibleModel(client, stop)
            # Reset before the countdown so server setup cannot consume switch time.
            model.reset()

            def open_game():
                return GeneralGameEnv(obs_fps=OBS_FPS, action_fps=ACTION_FPS,
                                      monitor_index=args.monitor_index, stop_event=stop.event,
                                      process_name=args.process_name,
                                      crop_to_window=crop_to_window)

            # Linux asks for screen-sharing consent, which must not eat into the
            # countdown or cover the game; Windows starts capture afterwards.
            game = open_game() if CAPTURE_BEFORE_COUNTDOWN else None
            try:
                if args.process_name:
                    print(f"Model ready; focusing game process {args.process_name} in {args.start_delay:g}s.", flush=True)
                else:
                    print(f"Model ready; switch to the open game within {args.start_delay:g}s.", flush=True)
                stop.wait(args.start_delay)
                if game is None:
                    game = open_game()
                with save_path.open("a", encoding="utf-8") as fout:
                    run_loop(game, model, args, fout, system_prompt=system_prompt)
            finally:
                if game is not None:
                    game.close()
    except KeyboardInterrupt:
        print("Stopped. Model-controlled keys and mouse buttons released.", flush=True)
