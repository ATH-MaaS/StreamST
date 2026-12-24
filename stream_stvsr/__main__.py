"""Run Stream-STVSR with its packaged inference defaults."""

import argparse
import json
import os
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).with_name("configs") / "default_inference.json"
OPTION_SECTIONS = ("defaults", "runtime", "inference")


def _read_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Expected a JSON object.")
    supported = {*OPTION_SECTIONS, "demo", "environment", "attention_implementation", "strsr_frame_seed", "description"}
    unknown = config.keys() - supported
    if unknown:
        raise ValueError(f"Unknown configuration sections: {', '.join(sorted(unknown))}.")
    for section in (*OPTION_SECTIONS, "demo", "environment"):
        if section in config and not isinstance(config[section], dict):
            raise ValueError(f"{section!r} must be a JSON object.")
    return config


def _config_arguments(parser, defaults, argv):
    """Turn configured values into parser inputs, with CLI values taking precedence."""
    actions = parser._option_string_actions
    explicit = set()
    for token in argv:
        if not token.startswith("--"):
            continue
        option = token.partition("=")[0]
        if option in actions:
            explicit.add(actions[option].dest)
        else:
            abbreviated = {action.dest for flag, action in actions.items() if flag.startswith(option)}
            if len(abbreviated) == 1:
                explicit.update(abbreviated)

    configured = []
    for name, value in defaults.items():
        flag = f"--{name}"
        action = actions.get(flag)
        if action is None:
            parser.error(f"Unknown configuration option {name!r}.")
        if action.dest in explicit or value is None:
            continue
        if isinstance(value, bool):
            negative = f"--no-{name}"
            if isinstance(action, argparse.BooleanOptionalAction):
                configured.append(flag if value else negative)
            elif action.nargs == 0 and action.const is True:
                if value:
                    configured.append(flag)
            else:
                parser.error(f"Configuration option {name!r} does not accept a boolean.")
            continue
        repeated = isinstance(action, argparse._AppendAction)
        multi_value = action.nargs not in (None, "?", 0)
        values = value if isinstance(value, list) else [value]
        if (action.nargs == 0 or (isinstance(value, list) and not (repeated or multi_value))
                or any(type(item) not in (str, int, float) for item in values)):
            parser.error(f"Invalid configured value for {name!r}.")
        if multi_value:
            configured.extend((flag, *(str(item) for item in values)))
        else:
            configured.extend(f"{flag}={item}" for item in values)
    return configured


def _set_attention_backend(backend):
    from .models import wan_video_dit as wan

    if backend == "flash_attention_3":
        if not wan.FLASH_ATTN_3_AVAILABLE:
            raise RuntimeError("FlashAttention 3 is unavailable. Set DIFFSYNTH_ATTENTION_IMPLEMENTATION=flash_attention_2 to use FA2.")
        wan.FLASH_ATTN_2_AVAILABLE = False
    elif backend == "flash_attention_2":
        if not wan.FLASH_ATTN_2_AVAILABLE:
            raise RuntimeError("FlashAttention 2 is unavailable.")
        wan.FLASH_ATTN_3_AVAILABLE = False
    else:
        raise ValueError("Stream-STVSR supports flash_attention_2 and flash_attention_3.")
    wan.SAGE_ATTN_AVAILABLE = False


def parse_inference_args(argv=None, *, runtime_only=False, manual=False, demo=False):
    launcher = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    launcher.add_argument("--config", type=Path, help=f"Runtime and inference JSON (default: {DEFAULT_CONFIG}).")
    launcher.add_argument("--runtime_profile", choices=("swift_style",), help="Retained for existing launch commands.")
    options, remaining = launcher.parse_known_args(argv)
    if "-h" in remaining or "--help" in remaining:
        from .inference import build_parser

        parser = build_parser(parents=[launcher])
        if demo:
            parser.prog = "python -m stream_stvsr.demo"
            parser.usage = "%(prog)s [options]"
        elif not (runtime_only or manual):
            parser.prog = "python -m stream_stvsr"
            parser.usage = (
                "%(prog)s --config JOB.json [options]\n"
                "       %(prog)s --input_video INPUT --output_video OUTPUT [options]"
            )
        parser.print_help()
        return None, None

    try:
        config_path = DEFAULT_CONFIG
        config = _read_config(config_path)
        if options.config is not None:
            config_path = options.config
            custom = _read_config(config_path)
        else:
            custom = {}

        all_sections = (*OPTION_SECTIONS, "demo") if demo else OPTION_SECTIONS
        sections = all_sections
        if options.config is None:
            if manual:
                sections = ("defaults",)
            elif runtime_only:
                sections = ("defaults", "runtime")
        defaults = {}
        for section in sections:
            defaults.update(config[section])
        if demo:
            # Derive the canvas after parsing the requested output size.
            defaults.pop("width", None)
            defaults.pop("height", None)
        for section in all_sections:
            defaults.update(custom.get(section, {}))

        backend = None
        if "runtime" in sections:
            environment = {**config["environment"], **custom.get("environment", {})}
            for name, value in environment.items():
                if value is not None:
                    os.environ.setdefault(name, value)
            if "inference" in sections:
                seed = custom.get("strsr_frame_seed", config["strsr_frame_seed"])
                if seed is not None:
                    os.environ.setdefault("STRSR_FRAME_SEED", str(seed))
            backend = custom.get("attention_implementation", config["attention_implementation"])
            backend = os.environ.get("DIFFSYNTH_ATTENTION_IMPLEMENTATION", backend)
            if backend is not None:
                os.environ.setdefault("DIFFSYNTH_ATTENTION_IMPLEMENTATION", backend)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        launcher.error(f"Cannot load configuration {config_path}: {error}")

    from . import inference

    parser = inference.build_parser()
    configured = _config_arguments(parser, defaults, remaining)
    args = parser.parse_args([*configured, *remaining])
    if demo:
        if args.width is None:
            args.width = (args.output_crop_width + 127) // 128 * 128
        if args.height is None:
            args.height = (args.output_crop_height + 127) // 128 * 128
    if demo and args.ref_strsr_cache_dir is None:
        args.ref_strsr_cache_dir = str(Path(args.output_video).with_name("references"))
    return args, backend


def main(argv=None, *, runtime_only=False, manual=False, demo=False):
    args, backend = parse_inference_args(argv, runtime_only=runtime_only, manual=manual, demo=demo)
    if args is None:
        return
    if backend is not None:
        _set_attention_backend(backend)

    from . import inference

    inference.main(args)


if __name__ == "__main__":
    main()
