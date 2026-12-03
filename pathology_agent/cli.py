"""Run inference on one case containing one or more tissue slides."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from pathology_agent.config import DEFAULT_CONFIG, merge_configs
from pathology_agent.io_utils import save_yaml
from pathology_agent.pipeline import PathologyAgentPipeline


def apply_gpu_overrides(config: dict, gpu: int) -> None:
    device = "cpu" if gpu < 0 else f"cuda:{gpu}"
    config.setdefault("trident", {})["gpu"] = gpu
    config.setdefault("stpath", {})["device"] = "cpu" if gpu < 0 else gpu
    config.setdefault("gigapath", {})["device"] = device
    config.setdefault("pathoclip", {})["device"] = device
    config.setdefault("pathor1", {})["device_map"] = {"": device}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="stPathAgent whole-slide inference")
    parser.add_argument("--wsi", nargs="+", required=True, help="Slides belonging to the same case")
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--task", help="Question and complete options, or report instructions")
    task.add_argument("--task-file", type=Path, help="UTF-8 task text file")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--task-config", "--task_config", action="append", default=[])
    parser.add_argument("--policy", help="Learned policy YAML overlay")
    parser.add_argument("--output-dir", "--output_dir", required=True, type=Path)
    parser.add_argument("--organ", help="Known organ/site, provided to both reasoning and captioning")
    parser.add_argument("--gpu", type=int, default=0, help="Visible GPU index, or -1 for CPU")
    parser.add_argument("--mpp", type=float, help="Verified micrometers per pixel, overriding slide metadata")
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--preprocessing-workers", type=int)
    parser.add_argument("--preprocessing-dir", help="Reusable preprocessing directory for these same slides")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacement of an existing final result")
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if (output / "final/final_result.json").exists() and not args.overwrite:
        parser.error("Output already contains a final result. Use a new directory or --overwrite.")
    for path in args.wsi:
        if not Path(path).is_file():
            parser.error(f"WSI not found: {path}")
    question = args.task if args.task is not None else args.task_file.read_text(encoding="utf-8")
    if not question.strip():
        parser.error("Task text must not be empty")
    overlays = [*args.task_config, *([args.policy] if args.policy else [])]
    config = merge_configs(args.config, overlays)
    if config.get("llm", {}).get("api_key"):
        parser.error("Set the API key through llm.api_key_env, not inside a configuration file.")
    llm_config = config.get("llm", {})
    key_env = llm_config.get("api_key_env", "DEEPSEEK_API_KEY")
    if not llm_config.get("mock", False) and not os.environ.get(key_env):
        parser.error(f"Missing API credential. Set the {key_env} environment variable.")
    apply_gpu_overrides(config, args.gpu)
    if args.organ:
        for section in ("caption_context", "diagnosis_context"):
            config.setdefault(section, {})["organ_site"] = args.organ
    if args.mpp is not None:
        if not 0 < args.mpp < float("inf"):
            parser.error("--mpp must be finite and positive")
        config.setdefault("trident", {}).update(image_mpp=args.mpp, force_image_mpp_for_all=True,
                                                use_mpp_for_patching=True)
    for value, section, key in ((args.max_iterations, "iteration", "max_iterations"),
                                (args.preprocessing_workers, "multi_slide", "preprocessing_workers")):
        if value is not None:
            if value < 1:
                parser.error(f"{key} must be positive")
            config.setdefault(section, {})[key] = value
    snapshot = output / "run_config.yaml"
    save_yaml(config, snapshot)
    pipeline = PathologyAgentPipeline(str(snapshot))
    result = pipeline.run(args.wsi, question.strip(), str(output), args.preprocessing_dir)
    print(f"status={result['status']}")
    print(f"final_result={output / 'final/final_result.json'}")
    return 0 if result["status"] in {"sufficient", "forced_choice"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
