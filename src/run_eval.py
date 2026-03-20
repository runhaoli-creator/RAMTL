"""
run_eval.py  –  Entry point: Evaluation across all benchmarks.

Usage
-----
  python -m src.run_eval --config configs/exp/ramtl_mistral7b_eval.yaml
  python -m src.run_eval --config configs/exp/ramtl_mistral7b_eval.yaml \
      eval.benchmarks='[toolbench]' \
      eval.max_samples=100
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import List

from omegaconf import OmegaConf

from src.models.backbone import BackboneModel, BackboneConfig
from src.models.role_adapters import RoleAdapterBank, RoleAdapterBankConfig, LoraAdapterConfig
from src.models.router import RoleRouter, RouterConfig
from src.inference.adaptive_inference import RAMTLInference, InferenceConfig
from src.environments.env_apibank import ApiBankEnv, ApiBankConfig
from src.environments.env_toolbench import ToolBenchEnv, ToolBenchConfig
from src.environments.env_stabletoolbench import StableToolBenchEnv, StableToolBenchConfig
from src.eval.evaluate import RAMTLEvaluator, EvalConfig
from src.models.tool_state import Trajectory
from src.utils.logging import setup_logging
from src.utils.seed import set_seed

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="RAMTL Evaluation")
    parser.add_argument("--config", type=str, required=True)
    args, overrides = parser.parse_known_args()
    return args, overrides


def run_ramtl_on_env(
    env,
    inference_engine,
    n_samples: int,
    seeds: List[int],
    split: str = "eval",
) -> List[List[Trajectory]]:
    """Run RAMTL on an environment for multiple seeds."""
    import time as _time
    trajs_per_seed = []
    global_tools = env.load_tools()
    for seed_idx, seed in enumerate(seeds):
        set_seed(seed)
        trajs = env.build_trajectories(split=split, seed=seed)
        if n_samples:
            trajs = trajs[:n_samples]
        predicted = []
        t0 = _time.perf_counter()
        for i, traj in enumerate(trajs):
            try:
                sample_tools = _get_sample_tools(traj, global_tools)
                pred = inference_engine.run(
                    task_id=traj.task_id,
                    query=traj.query,
                    available_tools=sample_tools[:20],
                    seed=seed,
                )
                predicted.append(pred)
            except Exception as e:
                logger.warning(f"Inference failed for {traj.task_id}: {e}")
            if (i + 1) % 10 == 0 or (i + 1) == len(trajs):
                elapsed = _time.perf_counter() - t0
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                eta = (len(trajs) - i - 1) / rate if rate > 0 else 0
                solved = sum(1 for p in predicted if p.is_solved)
                logger.info(
                    f"  seed={seed} [{i+1}/{len(trajs)}] "
                    f"solved={solved} rate={rate:.2f}/s ETA={eta/60:.1f}min"
                )
        trajs_per_seed.append(predicted)
        logger.info(f"  seed {seed_idx+1}/{len(seeds)} done: {len(predicted)} predicted")
    return trajs_per_seed


def _get_sample_tools(traj: Trajectory, global_tools: List) -> List:
    """Extract per-sample ToolSpec objects from a trajectory's available_tools."""
    from src.models.tool_state import ToolSpec, ArgSchema

    global_by_name: dict = {t.tool_name: t for t in global_tools} if global_tools else {}

    if traj.available_tools:
        sample_tools = []
        for name in traj.available_tools:
            if name in global_by_name:
                sample_tools.append(global_by_name[name])
            else:
                sample_tools.append(
                    ToolSpec(tool_name=name, description=f"Tool: {name}", args_schema=[])
                )
        return sample_tools

    if global_tools:
        return global_tools
    return []


def main():
    args, overrides = parse_args()
    cfg = OmegaConf.load(args.config)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))

    setup_logging(cfg.get("log_level", "INFO"))

    backbone_name = cfg.backbone.backbone_name
    seeds = list(cfg.eval.get("seeds", [0, 1, 2]))
    benchmarks = list(cfg.eval.get("benchmarks", ["toolbench", "apibank", "stabletoolbench"]))
    max_samples = cfg.eval.get("max_samples", None)

    # Load model
    backbone_cfg = BackboneConfig(**OmegaConf.to_container(cfg.backbone, resolve=True))
    backbone = BackboneModel(backbone_cfg)

    lora_cfg = LoraAdapterConfig(**OmegaConf.to_container(cfg.lora, resolve=True))
    lora_cfg.target_modules = backbone.get_lora_target_modules()
    adapter_cfg = RoleAdapterBankConfig(num_roles=cfg.get("num_roles", 5), lora=lora_cfg)
    adapter_bank = RoleAdapterBank(backbone.model, backbone.get_lora_target_modules(), adapter_cfg)

    # Load checkpoint
    ckpt = cfg.get("checkpoint")
    if ckpt:
        adapter_bank.load_adapters(ckpt)
        import torch
        router_pt = f"{ckpt}/router.pt"
        if os.path.exists(router_pt):
            router_state = torch.load(router_pt, map_location="cpu")
        else:
            router_state = None

    router_cfg = RouterConfig(
        hidden_size=backbone.hidden_size,
        num_roles=adapter_cfg.num_roles,
        **OmegaConf.to_container(cfg.router, resolve=True),
    )
    router = RoleRouter(router_cfg)
    if ckpt and router_state:
        router.load_state_dict(router_state)

    model_device = next(backbone.model.parameters()).device
    router = router.to(model_device)

    # Build InferenceConfig
    inf_dict = OmegaConf.to_container(cfg.inference, resolve=True)
    import dataclasses as _dc
    _inf_fields = {f.name for f in _dc.fields(InferenceConfig)}
    inf_dict = {k: v for k, v in inf_dict.items() if k in _inf_fields}
    inf_cfg = InferenceConfig(**inf_dict)
    eval_cfg = EvalConfig(**OmegaConf.to_container(cfg.eval, resolve=True))
    evaluator = RAMTLEvaluator(eval_cfg)
    all_results = []

    for benchmark in benchmarks:
        logger.info(f"=== Evaluating on {benchmark} ===")

        if benchmark == "apibank":
            env = ApiBankEnv(ApiBankConfig(**OmegaConf.to_container(cfg.data.apibank, resolve=True)))
        elif benchmark == "toolbench":
            env = ToolBenchEnv(ToolBenchConfig(**OmegaConf.to_container(cfg.data.toolbench, resolve=True)))
        elif benchmark == "stabletoolbench":
            env = StableToolBenchEnv(StableToolBenchConfig(**OmegaConf.to_container(cfg.data.stabletoolbench, resolve=True)))
        else:
            logger.warning(f"Unknown benchmark: {benchmark}")
            continue

        inf_engine = RAMTLInference(
            adapter_bank=adapter_bank,
            router=router,
            tokenizer=backbone.tokenizer,
            tool_env=env,
            cfg=inf_cfg,
        )

        trajs_per_seed = run_ramtl_on_env(env, inf_engine, max_samples, seeds)
        results = evaluator.evaluate_multi_seed(
            trajectory_lists=trajs_per_seed,
            benchmark=benchmark,
            method="ramtl",
            backbone=backbone_name,
        )
        all_results.append(results)
        logger.info(f"{benchmark} results: {json.dumps({k: v for k, v in results.items() if isinstance(v, float)}, indent=2)}")

    evaluator.print_table(all_results)

    # Save combined results
    out_file = os.path.join(eval_cfg.output_dir, f"combined_ramtl_{backbone_name}.json")
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"All results saved to {out_file}")


if __name__ == "__main__":
    main()
