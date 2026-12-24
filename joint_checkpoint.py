"""Exact epoch-boundary continuation for the joint-control runner."""
import json
import random
from pathlib import Path

import numpy as np
import torch

import chen


def contract(controller, args):
    keys = ["pricing_alg", "frequency", "position_encode", "od_permutation", "auto_correlation",
            "searching", "policy_delay", "forget", "share_period", "share_policy", "kappa_lr", "driver_decision_period",
            "income_window", "loss_aversion", "reference_alpha", "driver_state_dependence", "driver_kappa_mean", "driver_kappa_delta", "driver_earnings_signal", "driver_signal_scale", "driver_vp_floor", "driver_signal_demand",
            "seed", "br_random_seed", "data_folder",
            "actor_lr", "critic_lr", "batch_size", "update_frequency", "kernel_size", "stride", "pooling",
            "use_passenger_entry_br", "use_driver_online_br",
            "beta_passenger", "beta_driver", "passenger_base_utility", "passenger_price_sensitivity",
            "passenger_wait_sensitivity"]
    configuration = {key: getattr(args, key, None) for key in keys}
    # round 9: recorded only when non-default, so every earlier checkpoint keeps matching its contract
    if getattr(args, "driver_decision_timing", "legacy") != "legacy":
        configuration["driver_decision_timing"] = args.driver_decision_timing
        configuration["driver_dropoff_decision_prob"] = float(getattr(args, "driver_dropoff_decision_prob", 1.0))
    # round 23: same rule
    for key, default in (("train_rng", "legacy"), ("gamma", 0.99), ("critic_target_tau", 0.001)):
        if getattr(args, key, default) != default:
            configuration[key] = getattr(args, key)
    if getattr(args, "obs_bin_minutes", None) not in (None, getattr(args, "frequency", None)):
        configuration["obs_bin_minutes"] = args.obs_bin_minutes
    if getattr(args, "behavior_model", "calibrated") != "calibrated":   # round 28: same rule
        configuration["behavior_model"] = args.behavior_model
        configuration["chen"] = {k: getattr(args, k, None) for k in chen.DEFAULTS}
    return {"action_space": controller.action_spec.metadata(), "time_period": controller.pricer.actor.max_len,
            "configuration": configuration}


def save_checkpoint(controller, env, args, epoch):
    pricer = controller.pricer
    payload = {
        "version": 1, "contract": contract(controller, args), "epoch": epoch,
        "models": {key: getattr(pricer, key).state_dict() for key in
                   ["actor", "actor_target", "critic", "critic_target", "actor_optim", "critic_optim"]
                   + (["kappa", "kappa_optim"] if getattr(pricer, "kappa", None) is not None else [])},
        "learner": {key: getattr(pricer, key) for key in
                    ["update_time", "critic_updates", "policy_freq", "last_metrics", "critic_reset_updates"]},
        "held_share": getattr(controller, "held_share", None),
        "epsilon": controller.epsilon, "noise": getattr(controller, "noise", None),
        "environment": env.__dict__, "replay": controller.buffer.memory,
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if str(args.device) == "cuda" else []},
    }
    if getattr(args, "checkpoint_light", False):
        # round 19: evaluation-only checkpoint (weights, optimisers, contract); no replay / environment / RNG, so it cannot resume training
        payload.update(environment=None, replay=None, rng=None, light=True)
    folder = Path(args.store_model_folder)
    torch.save(payload, folder / ("joint_checkpoint_{}.pt".format(epoch)))
    controller.pricer.save_model(str(folder) + "/", epoch)
    (folder / ("action_spec_{}.json".format(epoch))).write_text(
        json.dumps(payload["contract"], indent=2), encoding="utf-8")


def load_checkpoint(controller, env, args, epoch, training=True):
    path = Path(args.store_model_folder) / ("joint_checkpoint_{}.pt".format(epoch))
    if not path.exists() and not training and (Path(args.store_model_folder) / "weights_epoch{}.pt".format(epoch)).exists():
        path = Path(args.store_model_folder) / "weights_epoch{}.pt".format(epoch)   # round 20: tools/extract_weights.py output (actor / targets / critic / kappa weights), evaluation only
    if not path.exists() and not training and (Path(args.store_model_folder) / "policy_best.pt").exists():
        path = Path(args.store_model_folder) / "policy_best.pt"   # slim export (tools/export_policy.py): actor / critic / kappa weights only, evaluation only
    if not path.exists() and not training and (Path(args.store_model_folder) / "policy_epoch{}.pt".format(epoch)).exists():
        path = Path(args.store_model_folder) / "policy_epoch{}.pt".format(epoch)   # slim export of a non-selected epoch (P1S last epoch)
    if not path.exists():
        raise ValueError("joint checkpoint missing; a price-only checkpoint cannot be loaded into joint mode")
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if payload.get("version") != 1 or payload.get("contract") != contract(controller, args):
        raise ValueError("checkpoint action space, state layout or experiment configuration does not match")
    if payload.get("epoch") != epoch:
        raise ValueError("checkpoint epoch does not match requested resume")
    controller.device = args.device
    controller.buffer.device = args.device
    for name in ["actor", "actor_target", "critic", "critic_target"] + (
            ["kappa"] if getattr(controller.pricer, "kappa", None) is not None else []):
        getattr(controller.pricer, name).to(args.device)
    for key, value in payload["models"].items():
        if training or not key.endswith("optim"):
            getattr(controller.pricer, key).load_state_dict(value)
    if training and payload.get("light"):
        raise ValueError("light checkpoint (--checkpoint_light) holds no replay / environment state and cannot resume training")
    if training:
        for key, value in payload["learner"].items():
            setattr(controller.pricer, key, value)
        controller.epsilon = payload["epsilon"]
        controller.held_share = payload.get("held_share")
        if payload["noise"] is not None:
            controller.noise = payload["noise"]
        controller.buffer.memory = payload["replay"]
        env.__dict__.clear()
        env.__dict__.update(payload["environment"])
        random.setstate(payload["rng"]["python"])
        np.random.set_state(payload["rng"]["numpy"])
        torch.set_rng_state(payload["rng"]["torch"])
        if args.device == "cuda" and payload["rng"]["cuda"]:
            torch.cuda.set_rng_state_all(payload["rng"]["cuda"])
    return payload
