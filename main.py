import hashlib
# input: parameters
# output: trainded model under "train mode", tested results under "test mode"
import chen
from sim import Environment
from center import MAXP, MINP, Platform
import sys
import numpy as np
import argparse
import json
import os
import time
import random
import subprocess
from economic_action import ActionSpec
import driver_params
import driver_preset
import data_loading
from datetime import datetime
import torch
from torch.utils.tensorboard import SummaryWriter
from runner import train, test


# usage example
# python main.py -d grid_small_dynamic/3/0/ --pricing_alg TD3_MLP -alr 0.00001 -clr 0.001 --n_epochs 50 -m all -n 0 --batch_size 32 --seed 5 -sa Gaussian -pd 0 -pe 0 -ac
# TODO:
# Add another algorithm for SAR

def tag_float(value):
    return str(value).replace("-", "m").replace(".", "p")

def normalize_mechanism_flags(args):
    """Resolve the legacy all-on switch into two explicit mechanism flags."""
    legacy_all_on = bool(getattr(args, "use_bounded_rationality", False))
    if getattr(args, "passenger_model", None) in ("M1", "M2"):
        args.use_passenger_entry_br = True
    elif getattr(args, "passenger_model", None) == "M0":
        args.use_passenger_entry_br = False
    args.use_passenger_entry_br = bool(
        getattr(args, "use_passenger_entry_br", False) or legacy_all_on
    )
    args.use_driver_online_br = bool(
        getattr(args, "use_driver_online_br", False) or legacy_all_on
    )
    args.use_bounded_rationality = bool(
        args.use_passenger_entry_br or args.use_driver_online_br
    )
    return args

def enabled_mechanisms(args):
    mechanisms = []
    if args.use_passenger_entry_br:
        mechanisms.append("passenger_entry")
    if args.use_driver_online_br:
        mechanisms.append("driver_online")
    return mechanisms

def bounded_rationality_tag(args):
    if not args.use_bounded_rationality:
        return ""
    parts = ["BR"]
    if args.use_passenger_entry_br:
        parts.extend([
            "passenger_entry",
            "bp{}".format(tag_float(args.beta_passenger)),
            "pu{}".format(tag_float(args.passenger_base_utility)),
            "pp{}".format(tag_float(args.passenger_price_sensitivity)),
            "pw{}".format(tag_float(args.passenger_wait_sensitivity)),
        ])
    if args.use_driver_online_br:
        parts.extend([
            "driver_online",
            "bd{}".format(tag_float(args.beta_driver)),
        ])
    return "_" + "_".join(parts)

def _read_json_if_exists(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:
        print(f"Warning: failed to read {path}: {exc}")
        return {}

def write_metadata(args, result_folder):
    model_family = "bounded_rationality" if args.use_bounded_rationality else "baseline"
    mechanisms = enabled_mechanisms(args)
    metadata_path = os.path.join(result_folder, "metadata.json")
    existing_metadata = _read_json_if_exists(metadata_path)
    existing_runtime = existing_metadata.get("runtime")
    metadata = {
        "model_family": model_family,
        "schema_version": 2,
        "enabled_mechanisms": mechanisms,
        "mechanism_flags": {
            "passenger_entry": bool(args.use_passenger_entry_br),
            "driver_online": bool(args.use_driver_online_br),
        },
        "data_folder": args.data_folder,
        "pricing_alg": args.pricing_alg,
        "mode": args.mode,
        "name": args.name,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "n_epochs": args.n_epochs,
        "min_price_multiplier": MINP,
        "max_price_multiplier": MAXP,
        "simulation_parameters": {
            "alpha0": 2.0,
            "alpha1": 2.0,
            "alpha2": 0.1,
            "beta1": 0.4,
            "beta2": 0.1,
            "delta": 0.75,
        },
        "bounded_rationality_parameters": {
            "beta_passenger": args.beta_passenger if args.use_passenger_entry_br else None,
            "beta_driver": args.beta_driver if args.use_driver_online_br else None,
            "passenger_base_utility": args.passenger_base_utility if args.use_passenger_entry_br else None,
            "passenger_price_sensitivity": args.passenger_price_sensitivity if args.use_passenger_entry_br else None,
            "passenger_wait_sensitivity": args.passenger_wait_sensitivity if args.use_passenger_entry_br else None,
            "passenger_model": (args.passenger_model or "M1") if args.use_passenger_entry_br else "M0",
            "br_random_seed": (
                args.br_random_seed if args.br_random_seed is not None else args.seed
            ) if mechanisms else None,
            "rng_streams": {
                mechanism: "SeedSequence.spawn({})".format(stream_index)
                for mechanism, stream_index, is_enabled in [
                    ("passenger_entry", 0, args.use_passenger_entry_br),
                    ("driver_online", 1, args.use_driver_online_br),
                ]
                if is_enabled
            } if mechanisms else None,
        },
        "driver_v2_parameters": {
            "driver_decision_period": args.driver_decision_period,
            "driver_busy_decision": args.driver_busy_decision,
            "driver_decision_timing": args.driver_decision_timing,
            "driver_dropoff_decision_prob": args.driver_dropoff_decision_prob,
            "income_window": args.income_window,
            "loss_aversion": args.loss_aversion,
            "reference_alpha": args.reference_alpha,
            "driver_state_dependence": args.driver_state_dependence,
            "driver_kappa_mean": args.driver_kappa_mean,
            "driver_earnings_signal": args.driver_earnings_signal,
            "driver_signal_scale": args.driver_signal_scale,
            "driver_signal_demand": args.driver_signal_demand,
            "driver_signal_unmet_weight": args.driver_signal_unmet_weight,
            "driver_kappa_delta": args.driver_kappa_delta,
            "driver_vp_floor": args.driver_vp_floor,
            "driver_preset": getattr(args, "driver_preset", None),
            "driver_preset_file_sha256": getattr(args, "driver_preset_sha256", None),
            "theta_d": args.beta_driver,
            "run_class": args.run_class,
            "driver_params_source": getattr(args, "driver_params_used", None),
        },
        "process_audit_enabled": bool(args.enable_process_audit),
        "event_order": [
            "match_existing_waiting_requests",
            "apply_configured_passenger_response",
            "execute_matched_services_and_update_vehicles",
            "expire_and_enqueue_requests",
        ],
    }
    spec = getattr(args, "action_spec", None) or ActionSpec(
        getattr(args, "num_zone", 1), getattr(args, "action_mode", "price_only"),
        getattr(args, "compensation_min", 0.5), getattr(args, "compensation_max", 2.0))
    metadata["action_space"] = spec.metadata()
    try:
        metadata["code_commit"] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=os.path.dirname(os.path.abspath(__file__)), text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        metadata["code_commit"] = None
    metadata["frequency"] = args.frequency
    for key in ("train_rng", "gamma", "critic_target_tau", "obs_bin_minutes", "log_update_stats", "keep_best_nonzero"):
        metadata[key] = getattr(args, key, None)
    if getattr(args, "behavior_model", "calibrated") != "calibrated":
        metadata["behavior_model"] = args.behavior_model
        metadata["chen"] = {k: getattr(args, k, None) for k in chen.DEFAULTS}
    if not hasattr(args, "num_zone"):
        metadata["action_space"].update(num_zone=None, dimension=None)
    if existing_runtime is not None:
        metadata["runtime"] = existing_runtime
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)

def safe_cuda_synchronize(device):
    device_text = str(device).lower()
    if "cuda" not in device_text:
        return False
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            return True
    except Exception as exc:
        print(f"Warning: CUDA synchronize failed: {exc}")
    return False

def build_runtime_info(args, start_time, end_time, start_counter, end_counter, cuda_synchronized):
    elapsed_seconds = max(0.0, end_counter - start_counter)
    return {
        "train_start_time": start_time.replace(microsecond=0).isoformat(),
        "train_end_time": end_time.replace(microsecond=0).isoformat(),
        "train_elapsed_seconds": round(elapsed_seconds, 4),
        "train_elapsed_minutes": round(elapsed_seconds / 60.0, 4),
        "train_elapsed_hours": round(elapsed_seconds / 3600.0, 4),
        "avg_epoch_seconds": round(elapsed_seconds / max(int(args.n_epochs) - int(args.resume), 1), 4),
        "wall_clock_timer": "time.perf_counter",
        "device": args.device,
        "cuda_synchronized": bool(cuda_synchronized),
    }

def update_runtime_metadata(metadata_path, runtime_info):
    metadata = _read_json_if_exists(metadata_path)
    metadata["runtime"] = runtime_info
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)

def write_runtime_summary(result_dir, runtime_info, args):
    summary = {
        "data_folder": args.data_folder,
        "pricing_alg": args.pricing_alg,
        "mode": args.mode,
        "name": args.name,
        "seed": args.seed,
        "n_epochs": args.n_epochs,
        "batch_size": args.batch_size,
        "actor_lr": args.actor_lr,
        "critic_lr": args.critic_lr,
        "device": args.device,
        "use_bounded_rationality": bool(args.use_bounded_rationality),
        "use_passenger_entry_br": bool(args.use_passenger_entry_br),
        "use_driver_online_br": bool(args.use_driver_online_br),
        "enabled_mechanisms": enabled_mechanisms(args),
        "beta_passenger": args.beta_passenger if args.use_passenger_entry_br else None,
        "beta_driver": args.beta_driver if args.use_driver_online_br else None,
        "action_space": (getattr(args, "action_spec", None) or ActionSpec(
            args.num_zone, args.action_mode, args.compensation_min, args.compensation_max)).metadata(),
        **runtime_info,
    }
    with open(os.path.join(result_dir, "runtime_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

def build_train_env(td, tt, vp, args):
    from evaluation import obs_bin_minutes
    if getattr(args, 'behavior_model', 'calibrated') == 'chen' and (args.chen_standard_fare is None or args.chen_standard_minutes is None):
        demand = data_loading.load_demand(os.path.join(args.data_folder, 'dd_train.npy'), True)
        fare, minutes = chen.standard_order(td, tt, np.asarray(demand[:1440]))
        args.chen_standard_fare = fare if args.chen_standard_fare is None else args.chen_standard_fare
        args.chen_standard_minutes = minutes if args.chen_standard_minutes is None else args.chen_standard_minutes
    return Environment(td, tt, vp, args.num_zone, frequency=obs_bin_minutes(args), br_config=args)

def apply_learner_options(controller, args):
    """Round 23: discount and critic-target coefficient of a TD3 learner (defaults equal the earlier constants)."""
    if args.pricing_alg.startswith('TD3'):
        controller.pricer.gamma = args.gamma
        controller.pricer.critic_target_tau = args.critic_target_tau

def build_share_spec(args):
    """ActionSpec for the V2 share mode from CLI arguments (needs args.num_zone)."""
    groups = None
    if args.share_groups:
        groups = np.load(args.share_groups) if args.share_groups.endswith('.npy') else json.load(open(args.share_groups))
        groups = tuple(int(g) for g in np.asarray(groups).reshape(-1))
        if len(groups) != args.num_zone:
            raise SystemExit('share_groups has {} entries for {} zones'.format(len(groups), args.num_zone))
    price_center = share_center = None
    if args.residual_start:
        start = json.load(open(args.residual_start))
        periods = int(start.get('periods', 1))   # round 7 T2b: p_star / s_star are lists over `periods` equal parts of the day
        price_center, share_center = start['p_star'], start['s_star']
        if periods > 1:
            to_rows = lambda v: tuple(tuple([float(x)] * args.num_zone) for x in v)
            return ActionSpec(args.num_zone, 'share', share_policy=args.share_policy, share_groups=groups,
                              share_min=args.share_min, share_max=args.share_max,
                              price_center=to_rows(price_center), share_center=to_rows(share_center), center_periods=periods,
                              share_residual_clip=getattr(args, 'share_residual_clip', 0.0))
        as_tuple = lambda v: tuple(float(x) for x in np.atleast_1d(v))
        price_center, share_center = as_tuple(price_center), as_tuple(share_center)
        if len(price_center) == 1:
            price_center = price_center * args.num_zone
        if len(share_center) == 1:
            share_center = share_center * args.num_zone
    return ActionSpec(args.num_zone, 'share', share_policy=args.share_policy, share_groups=groups,
                      share_min=args.share_min, share_max=args.share_max,
                      price_center=price_center, share_center=share_center,
                      share_residual_clip=getattr(args, 'share_residual_clip', 0.0))


def dry_run_report(args, run_folder, model_folder, res_folder):
    """Validate everything a job needs without training; returns the process exit code."""
    report = {"data_folder": args.data_folder, "problems": [], "paths": {
        "runs": run_folder, "models": model_folder, "results": res_folder}}
    for name in ('td', 'tt', 'vp', 'dd_train', 'dd_test', 'permutation', 'permutation2'):
        path = os.path.join(args.data_folder, name + '.npy')
        if not os.path.exists(path):
            report["problems"].append("missing " + path)
            continue
        array = np.load(path, mmap_mode='r')
        report.setdefault("arrays", {})[name] = {"shape": list(array.shape), "dtype": str(array.dtype)}
    for folder in (run_folder, model_folder, res_folder):
        parent = os.path.abspath(folder)
        while not os.path.exists(parent):
            parent = os.path.dirname(parent)
        if not os.access(parent, os.W_OK):
            report["problems"].append("not writable: " + parent)
    if args.device == 'cuda' and not torch.cuda.is_available():
        report["problems"].append("--device cuda requested but CUDA is not available")
    if args.action_mode == 'share' and "arrays" in report and "td" in report["arrays"]:
        args.num_zone = report["arrays"]["td"]["shape"][0]
        try:
            spec = build_share_spec(args)
            report["action_space"] = spec.metadata()
            if spec.n_groups > spec.num_zone:
                report["problems"].append("more groups than zones")
        except (SystemExit, ValueError, OSError) as exc:
            report["problems"].append("share spec: {}".format(exc))
    report["driver_params"] = getattr(args, "driver_params_used", None)
    report["seed"] = args.seed
    report["resume"] = args.resume
    report["ok"] = not report["problems"]
    print(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    return 0 if report["ok"] else 2


def get_arguments(argv):
    parser = argparse.ArgumentParser(description='SpatioTemporal Pricing')
    # Simulation settings
    parser.add_argument('-d', '--data_folder',
                        help='the folder that contains all the input data')
    parser.add_argument('-v', '--verbose', action='store_true', default=False,
                        help='show info messages')
    parser.add_argument('-m', '--mode', type=str, default='all',
                        help='running mode, train/all for training or test for testing. (DEFAULT: all)')
    parser.add_argument('-n', '--name', type=str, default='0', help='name_of the run')
    parser.add_argument('-rs', '--seed', type=int, default=47, help='random seed')
    # Training settings
    parser.add_argument('-e', '--n_epochs', type=int, default=10,
                        help='number of epochs (DEFAULT: 10)')
    parser.add_argument('-p', '--pricing_alg', type=str, default='dummy',
                        help='pricing algorithms, can be ddpg_MLP, ddpg_CNN, dummy, or equilibrium')
    parser.add_argument('-c', '--device', type=str, default='cpu',
                        help='cpu or gpu (cuda)')
    parser.add_argument('--deterministic', action='store_true',
                        help='require deterministic PyTorch algorithms on the selected device')
    parser.add_argument('-f', '--frequency', type=int, default=1,
                        help='pricing freqency')  # update the price every minute
    parser.add_argument('--train_rng', choices=['legacy', 'isolated'], default='legacy',
                        help='round 23, joint / share training. legacy: demand from the global NumPy state (unchanged). isolated: demand from a '
                             'generator of (seed, epoch) only, and validation saves and restores all random states')
    parser.add_argument('--gamma', type=float, default=0.99, help='round 23: per-decision discount of the TD3 target value (TD3 only)')
    parser.add_argument('--critic_target_tau', type=float, default=0.001,
                        help='round 23: soft-update coefficient of the TD3 critic target (the actor target stays at 0.001; TD3 only)')
    parser.add_argument('--obs_bin_minutes', type=int, default=None,
                        help='round 23: width of the arrival-time bins of busy vehicles in the observation, used by training, validation '
                             'and testing alike (default: --frequency)')
    parser.add_argument('--log_update_stats', action='store_true', default=False,
                        help='round 23, joint / share training: write per-epoch critic / actor gradient statistics to update_stats.jsonl')
    parser.add_argument('--keep_best_nonzero', action='store_true', default=False,
                        help='round 23: with --keep_checkpoints, also keep the best validated epoch > 0 (matters when the start, epoch 0, is selected)')
    parser.add_argument('--behavior_model', choices=['calibrated', 'chen'], default='calibrated',
                        help='round 28: chen = Chen-style passenger / driver choice in standard-order units (chen.py); calibrated = the model used so far')
    for flag, kind, text in (
            ('--chen_value_dist', str, 'passenger valuation: common (one value for all) or lognormal'),
            ('--chen_value', float, 'common valuation in standard fares'),
            ('--chen_value_mu', float, 'lognormal valuation: mean of log'), ('--chen_value_sigma', float, 'lognormal valuation: sd of log'),
            ('--chen_wait', float, 'congestion coefficient a in standard fares'),
            ('--chen_beta_c', float, 'passenger error scale'), ('--chen_beta_p', float, 'driver error scale'),
            ('--chen_constant', float, 'driver participation constant added to the net utility, in standard orders (default 0)'),
            ('--chen_switch_cost', float, 'fixed switching cost h: +h when online, -h when offline (default 0; instead of --chen_inertia)'),
            ('--chen_ratio_window', int, 'minutes over which the driver order opportunity is averaged (1 = the current minute)'),
            ('--chen_standard_fare', float, 'F of a standard order (default: demand-weighted mean base fare of the training demand)'),
            ('--chen_standard_minutes', float, 'minutes tau of a standard order (default: demand-weighted mean trip time)')):
        parser.add_argument(flag, type=kind, default=None, help='round 28, --behavior_model chen: ' + text)
    parser.add_argument('--chen_inertia', action='store_true', default=False,
                        help='round 28, --behavior_model chen: reopen driver inertia (logit offset +/- kappa_delta / 2); off in the main model')
    parser.add_argument('--action_mode', choices=['price_only', 'joint', 'share'], default='price_only',
                        help='joint: TD3 controls passenger price and independent order compensation (q mode); '
                             'share: V2 driver share s_j = clip(s_bar + Delta_g(j)) (P1 / P1.5 / P2)')
    parser.add_argument('--share_policy', choices=['P0', 'P1', 'P1.5', 'P2'], default='P2',
                        help='share mode only (P0: s = 0.75 through the same joint runner as P1..P2): P1 kappa, P1.5 one global share, P2 K group offsets')
    parser.add_argument('--share_groups', type=str, default=None,
                        help='.npy/.json zone->group map for P2 (default: every zone its own group, K = N)')
    parser.add_argument('--share_period', type=int, default=30, help='T_s: minutes between share updates (1 = every minute)')
    parser.add_argument('--share_min', type=float, default=0.05)
    parser.add_argument('--share_max', type=float, default=1.2)
    parser.add_argument('--kappa_init', type=float, default=0.75)
    parser.add_argument('--kappa_lr', type=float, default=1e-2, help='independent optimiser of the P1 scalar kappa (not clipped)')
    parser.add_argument('--residual_zero_init', action='store_true',
                        help='with --residual_start: zero the last actor layer so the initial action equals the static optimum (default off)')
    parser.add_argument('--residual_start', type=str, default=None,
                        help='JSON {"p_star": scalar|list, "s_star": scalar|list} enabling the residual form around a static optimum')
    parser.add_argument('--compensation_min', type=float, default=0.5)
    parser.add_argument('--compensation_max', type=float, default=2.0)
    parser.add_argument('-pc', '--policy_constr', action='store_true', default=False,
                        help='constrained pricing change speed')  # constrained policy
    parser.add_argument('-re', '--resume', type=int, default=0,
                        help='resume_prev_training')
    # Hyper parameters for RL algorithms
    parser.add_argument('-b', '--batch_size', type=int, default=32,
                        help='batch_size. (DEFAULT: 32)')
    parser.add_argument('-k', '--kernel_size', type=int, default=3,
                        help='kernel size of CNN layer')
    parser.add_argument('-s', '--stride', type=int, default=2,
                        help='stride of CNN layer')
    parser.add_argument('-o', '--od_permutation', action='store_false', default=True,
                        help='enable the permutation of OD features')
    parser.add_argument('-alr', '--actor_lr', type=float, default=0.00001, help='learning rate of actor')
    parser.add_argument('-clr', '--critic_lr', type=float, default=0.001, help='learning rate of critic')
    parser.add_argument('-u', '--update_frequency', type=int, default=25,
                        help='base frequency for policy update') 
    parser.add_argument('-ps', '--pooling', type=int, default=2, help='kernel/stride size of pooling layer for downsampling')
    parser.add_argument('-sa', '--searching', type=str, default='Gaussian', help='searching mechanism')
    parser.add_argument('-pd', '--policy_delay', type = int, default = 0,
                        help='incremental policy delay') # -1: n; 0: n/ln(n); other values: constant
    parser.add_argument('-pe', '--position_encode', type=int, default= 64,\
                        help='whether to use NN for positional encoding')
    parser.add_argument('-ac', '--auto_correlation', action='store_true', default=False,
                        help='whether to use auto-correlated noise for exploration')
    parser.add_argument('-fg', '--forget', action='store_true', default=False,
                        help='whether to use forget in the critic network')
    parser.add_argument('-pm', '--pricing_mode', action='store_true', default=False,
                        help='demand sensitivity to price, either inverse or linear')
    parser.add_argument('--use_bounded_rationality', action='store_true', default=False,
                        help='legacy compatibility switch: enable both passenger-entry and driver-online BR mechanisms')
    parser.add_argument('--use_passenger_entry_br', action='store_true', default=False,
                        help='enable only the passenger-entry bounded-rationality mechanism')
    parser.add_argument('--use_driver_online_br', action='store_true', default=False,
                        help='enable only the driver online/active-supply bounded-rationality mechanism')
    parser.add_argument('--passenger_model', choices=['M0', 'M1', 'M2'], default=None,
                        help='M0 original 1/p rule (passenger entry BR off), M1 logit, M2 anchor-calibrated logit')
    parser.add_argument('--passenger_anchor_c', type=float, default=1.0)
    parser.add_argument('--passenger_anchor_e', type=float, default=-1.0)
    parser.add_argument('--passenger_anchor_p0', type=float, default=1.0)
    parser.add_argument('--beta_passenger', '--beta_c', dest='beta_passenger', type=float, default=1.0,
                        help='passenger bounded rationality scale; smaller values approach deterministic utility choice')
    parser.add_argument('--beta_driver', '--beta_a', dest='beta_driver', type=float, default=1.0,
                        help='driver bounded rationality scale for online/active decisions')
    parser.add_argument('--passenger_base_utility', '--passenger_value', dest='passenger_base_utility',
                        type=float, default=2.0, help='baseline passenger service utility in the entry logit')
    parser.add_argument('--passenger_price_sensitivity', type=float, default=1.0,
                        help='price coefficient in the passenger entry utility')
    parser.add_argument('--passenger_wait_sensitivity', type=float, default=0.1,
                        help='congestion coefficient in the passenger entry utility')
    parser.add_argument('--br_random_seed', type=int, default=None,
                        help='random seed for bounded rationality choices; defaults to --seed')
    # V2 driver module (defaults reproduce V1 exactly)
    parser.add_argument('--driver_decision_period', type=int, default=1,
                        help='T_d in minutes: each driver decides once per period at a staggered phase (1 = every minute, V1)')
    parser.add_argument('--driver_busy_decision', choices=['defer', 'skip'], default='defer',
                        help='in-service vehicles: draw when the trip ends (defer) or lose the decision (skip)')
    parser.add_argument('--driver_decision_timing', choices=['legacy', 'before_dispatch'], default='legacy',
                        help='legacy: a decision due during a trip is drawn after the next dispatch (original order); '
                             'before_dispatch: drawn at the arrival minute before the car re-enters dispatch')
    parser.add_argument('--driver_dropoff_decision_prob', type=float, default=1.0,
                        help='q: under before_dispatch, probability that the drop-off decision is drawn at arrival '
                             '(1 = corrected rule, 0 = legacy); ignored under legacy')
    parser.add_argument('--income_window', type=int, default=30, help='T_omega, minutes of the driver income signal')
    parser.add_argument('--loss_aversion', type=float, default=1.0, help='Lambda (1 = no reference dependence)')
    parser.add_argument('--reference_alpha', type=float, default=0.0085, help='alpha_R per minute')
    parser.add_argument('--driver_state_dependence', action='store_true',
                        help='state-dependent online decision: stay online sigma(V/theta+kappa_on), go online '
                             'sigma(V/theta+kappa_off); re-enter at the zone left (default off)')
    parser.add_argument('--driver_earnings_signal', choices=['available', 'online'], default='available',
                        help='driver income signal: per available vehicle (default, V0) or per online vehicle')
    parser.add_argument('--driver_signal_demand', choices=['served', 'entered'], default='served',
                        help='income-signal numerator: dispatched fares (default) or plus fares of requests that leave unmatched')
    parser.add_argument('--driver_signal_unmet_weight', type=float, default=1.0,
                        help='weight w on unmatched-request fares in the entered numerator: dispatched + w * unmatched (default 1 = entered)')
    parser.add_argument('--driver_signal_scale', type=float, default=1.0,
                        help='c in h\'=c*h, theta\'=c*theta for the online signal (signal is divided by c)')
    parser.add_argument('--driver_kappa_mean', type=float, default=0.0, help='(kappa_on+kappa_off)/2, logit units')
    parser.add_argument('--driver_kappa_delta', type=float, default=0.0, help='kappa_on-kappa_off, logit units')
    parser.add_argument('--driver_vp_floor', type=float, default=0.0,
                        help='external-opportunity floor f on the reserve income: vp\'=max(vp,f), same units as omega (0 = off)')
    parser.add_argument('--driver_preset', type=str, default=None,
                        help='named driver model from --driver_preset_json (e.g. sd_v2): sets state dependence, theta_d, '
                             'kappa_mean/delta, T_d, earnings signal and (if listed) the vp floor for --driver_preset_scenario')
    parser.add_argument('--driver_preset_json', type=str, default=None,
                        help='preset file (default artifacts/nyc_driver_params/driver_model_v2_final_draft.json)')
    parser.add_argument('--driver_preset_scenario', type=str, default='nyc242',
                        help='scenario key inside the preset (nyc242, nyc30, S0, S1, S2, S3)')
    parser.add_argument('--driver_params_json', type=str, default=None,
                        help='NYC driver parameter JSON; overrides beta_driver, Lambda, alpha_R, T_d')
    parser.add_argument('--driver_params_scenario', type=str, default=None,
                        help='scenario in the JSON: main, or e.g. Lambda=2.62, theta_d=0.09, theta_d=2.03, theta_d=4.24')
    parser.add_argument('--val_every', type=int, default=0,
                        help='validate on 3 validation days every N epochs (0 = off); selects the checkpoint for --eval_checkpoint best')
    parser.add_argument('--validation_days', type=int, default=3,
                        help='number of validation days (seeds 301..300+N, demand days cycle over the held-out validation days) used by --val_every; 3 = original behaviour; N <= 20 never overlaps the test seeds')
    parser.add_argument('--eval_full_horizon', action='store_true', default=False,
                        help='validation and --crn_test score each seed on the WHOLE held-out horizon (NYC: 2880 min, as the static references) instead of one 1440-minute day')
    parser.add_argument('--checkpoint_every', type=int, default=1, help='write a full checkpoint (incl. replay) every N epochs and at the last one; must divide --val_every (NYC: 10)')
    parser.add_argument('--replay_epochs', type=int, default=10, help='replay capacity in epochs of transitions (default 10 = original)')
    parser.add_argument('--crn_days', type=int, default=20, help='number of CRN test days for --crn_test (seeds 201..; NYC static references use 10)')
    parser.add_argument('--keep_checkpoints', type=int, default=0,
                        help='keep only the latest N epoch checkpoints (+ the validation-selected one); 0 keeps all')
    parser.add_argument('--eval_checkpoint', choices=['last', 'best'], default='last')
    parser.add_argument('--share_residual_clip', type=float, default=0.0,
                        help='share mode with --residual_start: clip the share offset from s* to +-X (0 = off)')
    parser.add_argument('--share_noise_scale', type=float, default=1.0,
                        help='share mode: multiply the exploration noise on the share dims by X (1 = unchanged)')
    parser.add_argument('--share_actor_lr_scale', type=float, default=1.0,
                        help='share mode: scale the Adam update of the share output rows of the last actor layer by X (1 = unchanged)')
    parser.add_argument('--checkpoint_light', action='store_true', default=False,
                        help='round 19: write evaluation-only checkpoints (no replay buffer / environment / RNG; ~MB instead of ~56 GB on nyc242_sb); such a run cannot be resumed. off = unchanged')
    parser.add_argument('--validate_at_start', action='store_true', default=False,
                        help='round 18: validate the starting policy before epoch 1 (logged as epoch 0, checkpoint joint_checkpoint_0.pt) so that it competes for the validation-selected checkpoint; off = unchanged')
    parser.add_argument('--val_early_every', type=int, default=0,
                        help='round 18: validate every N epochs while epoch <= --val_early_until, then every --val_every (0 = off); must divide --checkpoint_every-saved epochs (use --checkpoint_every 1)')
    parser.add_argument('--val_early_until', type=int, default=0, help='round 18: last epoch of the early validation schedule')
    parser.add_argument('--explore_noise_scale', type=float, default=1.0,
                        help='round 18: multiply the Gaussian exploration noise on ALL action dims by X (the noise std is epsilon = 0.5 decaying x0.9 per epoch to 0.1; 1 = unchanged)')
    parser.add_argument('--clock_encoding', choices=['legacy', 'sincos', 'onehot4'], default='legacy',
                        help='round 16: time input of the actors/critics when -pe 0. legacy = learned per-minute embedding (unchanged); sincos = sin/cos of the minute of day; onehot4 = 6-hour block one-hot (both through one linear map)')
    parser.add_argument('--crn_zone_detail', action='store_true', default=False,
                        help='round 17, with --crn_test: also write the mean price of every zone in each quarter of the horizon (price_zone_period)')
    parser.add_argument('--log_action_stats', action='store_true', default=False,
                        help='share mode training: write per-epoch executed price / share statistics by zone to action_stats.jsonl')
    parser.add_argument('--crn_test', action='store_true', default=False,
                        help='joint/share test mode: score the checkpoint on the 20 CRN test days (seeds 201-220) and write crn_test_epoch<N>.json')
    parser.add_argument('--eval_timing', choices=['legacy', 'before_dispatch'], default=None,
                        help='round 9, with --crn_test: score the frozen policy under another driver decision order (output file gets --eval_tag)')
    parser.add_argument('--eval_kappa_mean', type=float, default=None, help='round 9, with --crn_test: score under this driver kappa_mean')
    parser.add_argument('--eval_tag', default='', help='round 9: suffix of the crn_test file when --eval_timing / --eval_kappa_mean are used')
    parser.add_argument('--eval_override', action='append', default=[], metavar='KEY=VALUE',
                        help='round 11, with --crn_test: score the frozen policy with this configuration key changed (e.g. driver_earnings_signal=online, driver_signal_scale=0.307, income_window=1); needs --eval_tag')
    parser.add_argument('--eval_demand_shock', type=float, default=None, help='round 11, with --crn_test: demand multiplier during minutes 240-480 of the day (e.g. 1.3)')
    parser.add_argument('--eval_driver_shock', type=float, default=None, help='round 11, with --crn_test: fraction of the fleet forced offline from minute 240 (e.g. 0.2)')
    parser.add_argument('--eval_epoch', type=int, default=0, help='with --crn_test: checkpoint epoch (0 = validation-selected / last)')
    parser.add_argument('--dry_run', action='store_true', default=False,
                        help='check configuration, data files and output paths, print a JSON report and exit (no training)')
    parser.add_argument('--train_minutes', type=int, default=0,
                        help='smoke/timing: truncate dd_train and dd_test to the first N minutes (0 = full length)')
    parser.add_argument('--no_mmap_demand', dest='mmap_demand', action='store_false', default=True,
                        help='load dd_train/dd_test fully into memory instead of memory mapping them')
    parser.add_argument('--run_class', choices=['smoke', 'check', 'formal'], default='smoke',
                        help='formal batches (T2 onwards) refuse draft driver parameters')
    parser.add_argument('--allow_draft_driver_params', action='store_true', default=False)
    parser.add_argument('--disable_process_audit', dest='enable_process_audit', action='store_false', default=True,
                        help='disable step/zone audit logs and sampled snapshots generated during test runs')
    parser.add_argument('--audit_sample_seed', type=int, default=2026,
                        help='fixed seed for selecting random process-audit snapshot steps')
    parser.add_argument('--audit_random_sample_count', type=int, default=7,
                        help='number of randomly selected process-audit snapshot steps per test log')
    parser.add_argument('--enable_visual_trace', action='store_true', default=False,
                        help='export per-step vehicle/order trace files during test mode')
    parser.add_argument('--trace_dir', type=str, default=None,
                        help='directory for visual trace output; defaults under the selected test result folder')
    parser.add_argument('--trace_test_k', type=int, default=1,
                        help='which test repeat to trace; use 0 to trace all repeats')
    parser.add_argument('--trace_interval', type=int, default=1,
                        help='record one visual trace frame every N simulation steps')
    parser.add_argument('--trace_only', action='store_true', default=False,
                        help='when existing test logs are present, rerun only the traced test without overwriting logs')
    args = parser.parse_args(argv)
    if args.driver_preset:
        try:
            driver_preset.apply_preset(args)
        except (ValueError, KeyError, OSError) as exc:
            parser.error(str(exc))
    args = normalize_mechanism_flags(args)
    try:
        args.driver_params_used = driver_params.apply_to_args(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    if args.val_early_every and args.checkpoint_every != 1:
        parser.error('--val_early_every needs --checkpoint_every 1 (every validated epoch needs a checkpoint)')
    if args.checkpoint_every < 1 or (args.checkpoint_every > 1 and args.val_every % args.checkpoint_every):
        parser.error('checkpoint_every must be >= 1 and divide val_every (the validation-selected epoch needs a checkpoint)')
    if args.replay_epochs < 1:
        parser.error('replay_epochs must be >= 1')
    if not 1 <= args.validation_days <= 20:
        parser.error('validation_days must be in [1, 20]')
    if not 0.0 <= args.driver_dropoff_decision_prob <= 1.0:
        parser.error('driver_dropoff_decision_prob must be in [0, 1]')
    if args.driver_decision_period < 1 or args.income_window < 1:
        parser.error('driver_decision_period and income_window must be >= 1')
    try:
        ActionSpec(1, args.action_mode, args.compensation_min, args.compensation_max)
    except ValueError as exc:
        parser.error(str(exc))
    if args.frequency <= 0 or args.batch_size <= 0 or args.n_epochs <= 0 or args.resume < 0:
        parser.error('frequency, batch_size and n_epochs must be positive; resume must be nonnegative')
    if not 0.0 <= args.gamma < 1.0:
        parser.error('gamma must be in [0, 1)')
    if not 0.0 < args.critic_target_tau <= 1.0:
        parser.error('critic_target_tau must be in (0, 1]')
    if not args.pricing_alg.startswith('TD3') and (args.gamma != 0.99 or args.critic_target_tau != 0.001):
        parser.error('gamma and critic_target_tau are TD3 options')
    if args.obs_bin_minutes is None:
        args.obs_bin_minutes = args.frequency
    if args.obs_bin_minutes <= 0:
        parser.error('obs_bin_minutes must be positive')
    if args.action_mode not in ('joint', 'share') and (args.train_rng != 'legacy' or args.log_update_stats or args.keep_best_nonzero):
        parser.error('train_rng isolated, log_update_stats and keep_best_nonzero need --action_mode joint or share')
    chen_given = [k for k in chen.DEFAULTS if getattr(args, k) not in (None, False)]
    if args.behavior_model != 'chen' and chen_given:
        parser.error('{} need --behavior_model chen'.format(', '.join('--' + k for k in chen_given)))
    if args.behavior_model == 'chen':
        if args.chen_value_dist not in (None, 'common', 'lognormal'):
            parser.error('chen_value_dist must be common or lognormal')
        if args.chen_inertia and args.chen_switch_cost:
            parser.error('use either chen_inertia or chen_switch_cost')
        for key in ('chen_beta_c', 'chen_beta_p', 'chen_wait', 'chen_switch_cost'):
            if getattr(args, key) is not None and getattr(args, key) < 0:
                parser.error(key + ' must be >= 0')
    if args.train_rng == 'isolated' and args.seed < 0:
        parser.error('train_rng isolated needs a non-negative seed')
    if args.action_mode == 'share':
        if args.share_period < 1 or args.share_period % args.frequency != 0:
            parser.error('share_period must be a positive multiple of frequency')
        if args.searching != 'Gaussian':
            parser.error('share mode supports Gaussian exploration only')
    if args.action_mode in {'joint', 'share'}:
        if args.pricing_alg not in {'TD3_MLP', 'TD3_CNN'}:
            parser.error('joint actions require TD3_MLP or TD3_CNN')
        if args.policy_constr:
            parser.error('policy_constr is a legacy price-only option; joint actions use independent box bounds')
        if args.searching not in {'Gaussian', 'Greedy'}:
            parser.error('joint exploration must be Gaussian or Greedy')
        if args.mode in {'train', 'all'} and args.resume >= args.n_epochs:
            parser.error('resume must be smaller than n_epochs')

    return args


if __name__ == '__main__':

    # loading arguments
    args = get_arguments(sys.argv[1:])
    import model as _model_mod
    _model_mod.set_clock_encoding(args.clock_encoding)   # round 16 (default legacy = unchanged)
    is_train_mode = args.mode in ['all', 'train']

    if args.deterministic:
        if args.device == 'cuda':
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)

    torch.manual_seed(args.seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    permutation_tag = '' if not args.od_permutation else '_perm'
    constraint_tag = '' if not args.policy_constr else '_constr' # unused for this study
    auto_tag = '' if not args.auto_correlation else '_auto'
    forget_tag = '' if not args.forget else '_forget'

    scenario_tag = args.data_folder.replace("/", "_")
    settings_tag = args.pricing_alg + permutation_tag + constraint_tag + auto_tag + forget_tag + "_" +args.searching + "_" +\
                   str(args.policy_delay) +"_"+str(args.position_encode) + "_" + args.name
    settings_tag += bounded_rationality_tag(args)
    if args.clock_encoding != 'legacy':
        settings_tag += '_clk' + args.clock_encoding
    if args.action_mode == 'share':
        settings_tag += '_share{}_ts{}_f{}'.format(args.share_policy.replace('.', 'p'), args.share_period, args.frequency)
        if args.residual_start:
            settings_tag += '_res'
    if args.action_mode == 'joint':
        settings_tag += '_joint_q{}_{}_f{}'.format(tag_float(args.compensation_min),
            tag_float(args.compensation_max), args.frequency)
    if args.passenger_model == 'M2':
        settings_tag += '_M2'
    v2_tag = ''
    if args.driver_decision_period != 1:
        v2_tag += '_Td{}'.format(args.driver_decision_period)
    if args.income_window != 30:
        v2_tag += '_Tw{}'.format(args.income_window)
    if args.loss_aversion != 1.0:
        v2_tag += '_L{}_aR{}'.format(tag_float(args.loss_aversion), tag_float(args.reference_alpha))
    if args.driver_vp_floor > 0:
        v2_tag += '_VF{}'.format(tag_float(args.driver_vp_floor))
    if args.driver_signal_demand != 'served':
        v2_tag += '_SDm{}'.format(args.driver_signal_demand)
        if args.driver_signal_unmet_weight != 1.0:
            v2_tag += '_UW{}'.format(tag_float(args.driver_signal_unmet_weight))
    if args.driver_decision_timing != 'legacy':
        v2_tag += '_DT{}'.format('bd' if args.driver_dropoff_decision_prob >= 1.0 else 'bdq' + tag_float(args.driver_dropoff_decision_prob))
    if args.driver_earnings_signal != 'available':
        v2_tag += '_ES{}_{}'.format(args.driver_earnings_signal, tag_float(args.driver_signal_scale))
    if args.driver_state_dependence:
        v2_tag += '_SD{}_{}'.format(tag_float(args.driver_kappa_mean), tag_float(args.driver_kappa_delta))
    settings_tag += v2_tag
    # round 23: only non-default values change the folder name
    if args.train_rng != 'legacy':
        settings_tag += '_iso'
    if args.gamma != 0.99:
        settings_tag += '_g' + tag_float(args.gamma)
    if args.critic_target_tau != 0.001:
        settings_tag += '_ct' + tag_float(args.critic_target_tau)
    if args.obs_bin_minutes != args.frequency:
        settings_tag += '_ob{}'.format(args.obs_bin_minutes)
    if args.behavior_model != 'calibrated':   # round 28: the settings are in metadata and the checkpoint contract
        chosen = {k: getattr(args, k) for k in chen.DEFAULTS}
        settings_tag += '_chen' + hashlib.sha1(json.dumps(chosen, sort_keys=True).encode('utf-8')).hexdigest()[:8]
    if args.deterministic:
        settings_tag += "_deterministic"
    hyperp_tag = str(args.batch_size) + "_" + str(args.actor_lr) + "_" + str(args.critic_lr) + "_" + str(args.kernel_size)

    if len((settings_tag + "_" + hyperp_tag).encode('utf-8')) > 255:   # the longest single directory level (TensorBoard run folder)
        sys.exit('run folder name exceeds 255 bytes; shorten --name')
    # prepare the folders for storing the results
    store_run_folder = f"results/{scenario_tag[:-1]}/runs"
    store_model_folder = f"results/{scenario_tag[:-1]}/models/{settings_tag}/{hyperp_tag}" 
    if (args.mode == 'test'):
        store_res_folder = f"results/{scenario_tag[:-1]}/tests/{settings_tag}/{hyperp_tag}"
    else:
        store_res_folder = f"results/{scenario_tag[:-1]}/results/{settings_tag}/{hyperp_tag}"

    if args.dry_run:
        sys.exit(dry_run_report(args, store_run_folder, store_model_folder, store_res_folder))

    if (not os.path.isdir(
            store_run_folder + "/")):
        os.makedirs(
            store_run_folder + "/")

    if (not os.path.isdir(
            store_model_folder + "/")):
        os.makedirs(
            store_model_folder + "/")

    if (not os.path.isdir(
            store_res_folder + "/")):
        os.makedirs(
            store_res_folder + "/")

    args.store_run_folder = store_run_folder
    args.store_model_folder = store_model_folder
    args.store_res_folder = store_res_folder

    if is_train_mode and (os.path.exists(args.store_res_folder+"/"+"train_log_"+str(args.n_epochs)+".csv")):
        print("Files are already there, exit!")
        sys.exit()

    if (args.mode == 'test') and (len(os.listdir(args.store_model_folder)) == 0) and (args.pricing_alg not in ['dummy','equilibrium']):
        print("No trained model can be found, exit!")
        sys.exit()

    if (args.mode == 'test') and os.path.exists(args.store_res_folder+"/"+"test_log_1.csv") and (not args.enable_visual_trace):
        print("Files are already there, exit!")
        sys.exit()

    if (args.mode == 'test') and os.path.exists(args.store_res_folder+"/"+"test_log_1.csv") and args.enable_visual_trace and (not args.trace_only):
        print("Test logs are already there. Use --trace_only with --enable_visual_trace to generate trace without overwriting logs.")
        sys.exit()

    write_metadata(args, args.store_res_folder)

    # load data
    if args.verbose:
        print("Loading data")

    # time_tag = datetime.datetime.now().strftime("%m-%d-%H-%M")
    writer = None
    if is_train_mode:
        writer = SummaryWriter(store_run_folder + "/" + settings_tag + "_" + hyperp_tag)

    #td = np.load(args.data_folder + 'td.npy')
    td = np.load(os.path.join(args.data_folder, 'td.npy'))
    tt = np.load(os.path.join(args.data_folder, 'tt.npy'))
    vp = np.load(os.path.join(args.data_folder, 'vp.npy'))
    dd_train = data_loading.load_demand(os.path.join(args.data_folder, 'dd_train.npy'), args.mmap_demand)
    dd_test = data_loading.load_demand(os.path.join(args.data_folder, 'dd_test.npy'), args.mmap_demand)
    if args.train_minutes:  # smoke / timing runs: use only the first N minutes of both demand tensors
        dd_train, dd_test = dd_train[:args.train_minutes], dd_test[:args.train_minutes]
    demand_mean, demand_std = data_loading.mean_std_over_time(dd_train)
    permutation = np.load(os.path.join(args.data_folder, 'permutation.npy'))
    permutation2 = np.load(os.path.join(args.data_folder, 'permutation2.npy'))
    args.num_zone = td.shape[0]
    if args.action_mode == 'share':
        args.action_spec = build_share_spec(args)
    T_train = dd_train.shape[0]
    T_test = dd_test.shape[0]
    write_metadata(args, args.store_res_folder)

    # initialize environment
    if args.verbose:
        print("Initialize environment, vehicle num: " + str(len(vp)))
    if args.action_mode in ('joint', 'share'):
        controller = None
    elif args.pricing_alg == 'PPO_CNN':
        controller = Platform(td, tt, args.num_zone, actor_lr=args.actor_lr, critic_lr=args.critic_lr, option='PPO_CNN',
                              permutation=permutation, permutation2=permutation2, kernel_size=args.kernel_size,
                              stride=args.stride, pooling=args.pooling, device=args.device, writer=writer,
                              od_permutation=args.od_permutation, update_freq=args.frequency,
                              veh_num=len(vp), \
                              demand_mean=demand_mean, demand_std=demand_std,
                              wage_mean=np.mean(vp, axis=0), wage_std=np.std(vp, axis = 0),
                              searching=args.searching,
                              position_encode=args.position_encode,
                              auto_correlation=args.auto_correlation,
                              forget=args.forget,
                              T_train = T_train
                              )
    elif args.pricing_alg == 'PPO_MLP':
        controller = Platform(td, tt, args.num_zone, actor_lr=args.actor_lr, critic_lr=args.critic_lr, option='PPO_MLP',
                              device=args.device,
                              writer=writer, update_freq=args.frequency, veh_num=len(vp),
                              demand_mean=demand_mean, demand_std=demand_std,
                              wage_mean=np.mean(vp, axis=0), wage_std=np.std(vp, axis=0),
                              searching=args.searching,
                              position_encode=args.position_encode,
                              auto_correlation=args.auto_correlation,
                              forget=args.forget,
                              T_train = T_train
                              )
    elif args.pricing_alg == 'SAC_CNN':
        controller = Platform(td, tt, args.num_zone, actor_lr=args.actor_lr, critic_lr=args.critic_lr, option='SAC_CNN',
                              permutation=permutation, permutation2=permutation2, kernel_size=args.kernel_size,
                              stride=args.stride, pooling=args.pooling, device=args.device, writer=writer,
                              od_permutation=args.od_permutation, update_freq=args.frequency,
                              veh_num=len(vp), \
                              demand_mean=demand_mean, demand_std=demand_std,
                              wage_mean=np.mean(vp, axis=0), wage_std=np.std(vp, axis = 0),
                              searching=args.searching,
                              position_encode=args.position_encode,
                              auto_correlation=args.auto_correlation,
                              forget=args.forget,
                              T_train = T_train
                              )
    elif args.pricing_alg == 'SAC_MLP':
        controller = Platform(td, tt, args.num_zone, actor_lr=args.actor_lr, critic_lr=args.critic_lr, option='SAC_MLP',
                              device=args.device,
                              writer=writer, update_freq=args.frequency, veh_num=len(vp),
                              demand_mean=demand_mean, demand_std=demand_std,
                              wage_mean=np.mean(vp, axis=0), wage_std=np.std(vp, axis=0),
                              searching=args.searching,
                              position_encode=args.position_encode,
                              auto_correlation=args.auto_correlation,
                              forget=args.forget,
                              T_train = T_train
                              )
    elif args.pricing_alg == 'TD3_CNN':
        controller = Platform(td, tt, args.num_zone, actor_lr=args.actor_lr, critic_lr=args.critic_lr, option='TD3_CNN',
                              permutation=permutation, permutation2=permutation2, kernel_size=args.kernel_size,
                              stride=args.stride, pooling = args.pooling, device=args.device, writer=writer,
                              od_permutation=args.od_permutation, update_freq = args.frequency, veh_num = len(vp),\
                              demand_mean = demand_mean, demand_std = demand_std,
                              wage_mean=np.mean(vp, axis=0), wage_std=np.std(vp, axis=0),
                              searching = args.searching, policy_delay = args.policy_delay,
                              position_encode=args.position_encode,
                              auto_correlation=args.auto_correlation,
                              forget=args.forget,
                              T_train = T_train
                              )
    else:
        controller = Platform(td, tt, args.num_zone, actor_lr=args.actor_lr, critic_lr=args.critic_lr, device=args.device,
                              writer=writer, update_freq = args.frequency, veh_num= len(vp),
                              demand_mean = demand_mean, demand_std = demand_std,
                              wage_mean=np.mean(vp, axis=0), wage_std=np.std(vp, axis=0),
                              searching = args.searching, policy_delay = args.policy_delay,
                              position_encode=args.position_encode,
                              auto_correlation=args.auto_correlation,
                              forget=args.forget,
                              T_train = T_train
                              )

    env = build_train_env(td, tt, vp, args)

    if args.action_mode in ('joint', 'share'):
        # This separate runner leaves legacy replay and decision scheduling intact.
        from joint_training import train_joint, evaluate_joint
        controller = Platform(td, tt, args.num_zone, option=args.pricing_alg,
            actor_lr=args.actor_lr, critic_lr=args.critic_lr, device=args.device, writer=writer,
            update_freq=args.frequency, veh_num=len(vp), demand_mean=demand_mean,
            demand_std=demand_std, wage_mean=np.mean(vp), wage_std=np.std(vp),
            permutation=permutation, permutation2=permutation2, od_permutation=args.od_permutation,
            kernel_size=args.kernel_size, stride=args.stride, pooling=args.pooling,
            searching=args.searching, policy_delay=args.policy_delay, position_encode=args.position_encode,
            auto_correlation=args.auto_correlation, forget=args.forget, T_train=T_train,
            action_mode=args.action_mode, compensation_min=args.compensation_min, compensation_max=args.compensation_max,
            action_spec=getattr(args, 'action_spec', None), share_period=args.share_period,
            kappa_init=args.kappa_init, kappa_lr=args.kappa_lr)
        apply_learner_options(controller, args)
        controller.share_noise_scale = args.share_noise_scale
        controller.explore_noise_scale = args.explore_noise_scale
        controller.pricer.share_actor_lr_scale = args.share_actor_lr_scale
        if is_train_mode:
            start_sync = safe_cuda_synchronize(args.device)
            start_time, start_counter = datetime.now(), time.perf_counter()
            train_joint(env, controller, dd_train, writer, args, val_rates=dd_test)
            end_sync = safe_cuda_synchronize(args.device)
            runtime = build_runtime_info(args, start_time, datetime.now(), start_counter,
                                        time.perf_counter(), start_sync and end_sync)
            update_runtime_metadata(os.path.join(args.store_res_folder, 'metadata.json'), runtime)
            write_runtime_summary(args.store_res_folder, runtime, args)
            writer.close()
        else:
            evaluate_joint(env, controller, dd_train, dd_test, args)
        sys.exit(0)

    apply_learner_options(controller, args)

    # input: travel distance, travel time matrices, initial vehicle distribution
    # output: time step, profit, reposition cost
    if is_train_mode:
        if args.resume > 0:
            if args.verbose:
                print("Load model")
            print("Resume training from epoch " + str(args.resume))
            if args.device == 'cuda':
                controller.pricer.cuda()
            controller.pricer.load_weights(
                args.store_model_folder + "/", args.resume)
            controller.buffer.load(args.store_model_folder + "/", args.resume)
            if args.device == 'cuda':
                controller.pricer.cuda()

            # update the searching variance
            for i in range(args.resume):
                controller.decay_searching_variance()

        baseline = (1 - env.delta) * (env.alpha0 * data_loading.total_series(dd_train) + env.alpha1 * data_loading.weighted_series(
            dd_train, td) + env.beta1 * data_loading.weighted_series(dd_train, tt))
        start_sync = safe_cuda_synchronize(args.device)
        train_start_time = datetime.now()
        train_start_counter = time.perf_counter()
        args.train_timer_start = train_start_counter
        train(env, controller, dd_train, T_train, baseline, writer, args)
        end_sync = safe_cuda_synchronize(args.device)
        train_end_counter = time.perf_counter()
        train_end_time = datetime.now()
        runtime_info = build_runtime_info(
            args,
            train_start_time,
            train_end_time,
            train_start_counter,
            train_end_counter,
            start_sync and end_sync,
        )
        update_runtime_metadata(os.path.join(args.store_res_folder, "metadata.json"), runtime_info)
        write_runtime_summary(args.store_res_folder, runtime_info, args)
        # test(env, controller, dd_train, dd_test, T_test, args, 0)
    else:
        # load the model
        if args.verbose:
            print("Load model")
        if args.pricing_alg.startswith('TD3'):
            controller.pricer.load_weights(
                args.store_model_folder + "/", args.n_epochs)
            if args.device == 'cuda':
                controller.pricer.cuda()
        if args.pricing_alg.startswith('PPO'):
            controller.pricer.load_weights(
                args.store_model_folder + "/", args.n_epochs)
            controller.pricer.set_action_std(controller.min_action_std)
            if args.device == 'cuda':
                controller.pricer.cuda()
        if args.pricing_alg.startswith('SAC'):
            controller.pricer.load_weights(
                args.store_model_folder + "/", args.n_epochs)
            controller.pricer.set_action_std(controller.min_action_std)
            if args.device == 'cuda':
                controller.pricer.cuda()
        # run exp
        test_repeats = range(1, 6)
        if args.enable_visual_trace and args.trace_only and args.trace_test_k > 0:
            test_repeats = [args.trace_test_k]
        for k in test_repeats:
            test(env, controller, dd_train, dd_test, T_test, args, k)
    # collect result
    if is_train_mode:
        writer.close()
