"""Training and evaluation with aligned joint economic decisions."""
import contextlib
import copy
import hashlib
import json
import random
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import data_loading
from joint_checkpoint import load_checkpoint, save_checkpoint
from runner import (BR_LOG_COLUMNS, _accumulate_br_stats, _finalize_br_stats,
                    _prepare_demand_batch, _sample_poisson_counts, _zero_br_stats)
from sim import Environment
from process_audit import ProcessAuditRecorder
from visual_trace import TraceRecorder


ECONOMIC_TOTALS = ["driver_payment_total", "pickup_cost_total", "negative_margin_order_count", "negative_margin_total"]


def economic_metrics(env, action):
    audit = env.last_step_audit  # read-only access: get_last_step_audit() copies ~15 arrays (incl. 242 x 242 matrices) per minute
    result = {key: float(audit[key]) for key in ECONOMIC_TOTALS}
    result.update(compensation_mean=float(action.compensation.mean()),
                  compensation_min=float(action.compensation.min()), compensation_max=float(action.compensation.max()),
                  driver_income_proxy=float(env.avg_profit))
    if action.share is not None:
        result.update(share_mean=float(action.share.mean()), share_min=float(action.share.min()),
                      share_max=float(action.share.max()), reference_income=float(env.reference_income))
    return result


TRAIN_DEMAND_TAG, WARMUP_DEMAND_TAG = 0x23001, 0x23002   # --train_rng isolated: fixed labels of the demand streams


def demand_streams(seed, tag, epoch):
    """(potential-demand, rounding) generators that depend on (seed, tag, epoch) only.  Two streams, because the
    price-dependent rounding of the M0 passenger rule must not shift the later potential-demand draws."""
    return tuple(np.random.default_rng(np.random.SeedSequence([seed, tag, epoch, k])) for k in (1, 2))


class DemandDigest:
    """Total and SHA-256 of the per-minute per-OD potential demand of one epoch (draws no random numbers)."""

    def __init__(self):
        self.hash, self.total, self.minutes = hashlib.sha256(), 0, 0

    def add(self, potential):
        self.hash.update(np.ascontiguousarray(potential, dtype=np.int64).tobytes())
        self.total += int(np.sum(potential))
        self.minutes += 1

    def record(self, epoch):
        return dict(epoch=epoch, minutes=self.minutes, potential_total=self.total, sha256=self.hash.hexdigest())


def _advance(env, controller, rate, action, args, streams=None, digest=None):
    _, schedule = controller.batch_matching(np.sum(env.pass_count, axis=(0, 2)), env.veh_count)
    potential_rng, rounding_rng = streams or (None, None)
    potential = _sample_poisson_counts(rate, potential_rng)
    if digest is not None:
        digest.add(potential)
    demands = _prepare_demand_batch(potential[None], action.price, args, rounding_rng)[0]
    actual = env.apply_passenger_bounded_rationality(demands, action.price)
    return env.step(actual, schedule, action.price, action.compensation)


def _warmup(env, controller, rates, args, mode, streams=None):
    start = max(0, len(rates) - 1440)
    action = None
    for t in range(start, len(rates)):
        if action is None or t % args.frequency == 0:
            action = controller.update_action(env, t, mode, args.od_permutation)
        _advance(env, controller, rates[t], action, args, streams)


def prune_checkpoints(args, epoch, keep, protect=()):
    """Keep only the most recent `keep` epoch checkpoints (plus the epochs in `protect`)."""
    if not keep:
        return
    folder = Path(args.store_model_folder)
    for old in range(1, epoch - keep + 1):
        if old in protect:
            continue
        for path in list(folder.glob("*_{}.pkl".format(old))) + list(folder.glob("*_{}.json".format(old))) \
                + list(folder.glob("joint_checkpoint_{}.pt".format(old))):
            path.unlink()


def zero_actor_output(pricer):
    """Warm start (switch --residual_zero_init): zero the last actor layer so that the residual action equals the centre (p*, s*) at
    initialisation; the target actor is synchronised.  Default off (Glorot output, step-identical)."""
    last = pricer.actor.linears[-1]
    last.weight.data.zero_()
    last.bias.data.zero_()
    pricer.actor_target.load_state_dict(pricer.actor.state_dict())


@contextlib.contextmanager
def preserve_training_state(controller, args):
    """--train_rng isolated: validation must leave no trace on training.  Restores the global NumPy, Python and
    torch (+ CUDA) random states, the last action vector, the held share and the train/eval mode of all networks."""
    pricer = controller.pricer
    states = (np.random.get_state(), random.getstate(), torch.get_rng_state(),
              torch.cuda.get_rng_state_all() if str(args.device) == "cuda" else None)
    saved = {name: getattr(controller, name, None) for name in ("prices", "held_share")}
    modes = [(net, net.training) for net in (pricer.actor, pricer.actor_target, pricer.critic, pricer.critic_target)]
    try:
        yield
    finally:
        np.random.set_state(states[0])
        random.setstate(states[1])
        torch.set_rng_state(states[2])
        if states[3] is not None:
            torch.cuda.set_rng_state_all(states[3])
        for name, value in saved.items():
            setattr(controller, name, value)
        for net, training in modes:
            net.train(training)


def validate(env, controller, train_rates, test_rates, args):
    """Mean profit of the frozen policy over the validation days (3 by default, --validation_days N; checkpoint selection only)."""
    import evaluation as ev
    guard = preserve_training_state(controller, args) if getattr(args, "train_rng", "legacy") == "isolated" else contextlib.nullcontext()
    with guard:
        controller.pricer.eval()
        try:
            val_days, _ = ev.day_plan(len(test_rates))
            scores = ev.policy_day_scores(controller, args, env.travel_distance, env.travel_time, env.veh_profiles,
                                          train_rates, test_rates, ev.validation_seeds(getattr(args, 'validation_days', 3)), val_days,
                                          full_horizon=getattr(args, 'eval_full_horizon', False))
        finally:
            controller.pricer.actor.train()
            controller.pricer.critic.train()
    return float(np.mean([m["profit"] for m in scores]))


def _parameter_vector(module):
    return torch.cat([p.detach().cpu().reshape(-1) for p in module.parameters()])


def _open_epoch_log(path, resume):
    """One JSON line per epoch (1-based).  A new run starts empty; a resumed run keeps the epochs up to the checkpoint."""
    kept = []
    if resume and path.exists():
        kept = [line for line in path.read_text().splitlines() if json.loads(line)["epoch"] <= resume]
    path.write_text("".join(line + "\n" for line in kept))


def _append_line(path, record):
    with open(path, "a") as handle:
        handle.write(json.dumps(record) + "\n")


def update_stats_record(stats, epoch):
    """--log_update_stats: one line per epoch from the lists filled by TD3.update_policy."""
    from pricer import MAX_GRAD_NORM_CRITIC
    q = lambda values, p: float(np.percentile(values, p)) if values else None
    mean = lambda values: float(np.mean(values)) if values else None
    critic, actor, samples = stats["critic_norm"], stats["actor_norm"], stats["decision_samples"]
    return dict(epoch=epoch, critic_updates=len(critic), critic_norm_median=q(critic, 50), critic_norm_p95=q(critic, 95),
                critic_clip_fraction=mean([v > MAX_GRAD_NORM_CRITIC for v in critic]), q_gap_abs_mean=mean(stats["q_gap"]),
                actor_updates=len(actor), actor_norm_median=q(actor, 50), decision_samples_mean=mean(samples),
                empty_decision_batches=sum(v == 0 for v in samples) if samples else None)


def _empty_update_stats():
    return {key: [] for key in ("critic_norm", "q_gap", "actor_norm", "decision_samples")}


def train_joint(env, controller, rates, writer, args, val_rates=None):
    isolated = getattr(args, "train_rng", "legacy") == "isolated"
    digest_path = Path(args.store_res_folder) / "demand_digest.jsonl"
    stats_path = Path(args.store_res_folder) / "update_stats.jsonl"
    log_stats = getattr(args, "log_update_stats", False)
    if args.resume:
        load_checkpoint(controller, env, args, args.resume)
    else:
        controller.pricer.initialize(torch.Generator().manual_seed(args.seed))
        if getattr(args, "residual_zero_init", False):
            zero_actor_output(controller.pricer)
        if args.device == "cuda":
            controller.pricer.cuda()
        _warmup(env, controller, rates, args, "train",
                demand_streams(args.seed, WARMUP_DEMAND_TAG, 0) if isolated else None)
    _open_epoch_log(digest_path, args.resume)
    if log_stats:
        _open_epoch_log(stats_path, args.resume)
    controller.pricer.actor.train()
    controller.pricer.critic.train()
    if getattr(args, "replay_epochs", 10) != 10:   # round 11: replay capacity in epochs (default 10 = unchanged: 10 * T_train / frequency transitions)
        import collections
        cap = max(10, (int(args.replay_epochs) * len(rates)) // args.frequency)
        controller.buffer.memory = collections.deque(controller.buffer.memory, maxlen=cap); controller.buffer.size = cap
    history = []
    previous = Path(args.store_res_folder) / "train_log_{}.csv".format(args.resume)
    if args.resume and previous.exists():
        history = pd.read_csv(previous, float_precision="round_trip").to_dict("records")   # rewrite earlier rows exactly
    previous_elapsed = history[-1]["elapsed_seconds"] if history else 0.0
    start_clock = time.perf_counter()
    baseline = (1 - env.delta) * data_loading.weighted_series(rates, env.alpha0 + env.alpha1 * env.travel_distance
                    + env.beta1 * env.travel_time)
    diagnostics = []
    validation_path = Path(args.store_res_folder) / "validation_log.json"
    validation = json.loads(validation_path.read_text()) if args.resume and validation_path.exists() else []
    if isinstance(validation, dict):   # the file stores {"history": [...], "best_epoch": e}
        validation = validation["history"]
    if getattr(args, "validate_at_start", False) and not args.resume and val_rates is not None and not any(r["epoch"] == 0 for r in validation):
        save_checkpoint(controller, env, args, 0)   # round 18: the starting policy competes for the validation-selected checkpoint
        validation.append(dict(epoch=0, validation_profit=validate(env, controller, rates, val_rates, args)))
        validation_path.write_text(json.dumps(dict(history=validation, best_epoch=max(validation, key=lambda r: r["validation_profit"])["epoch"]), indent=1))
    for epoch in range(args.resume, args.n_epochs):
        epoch_clock = time.perf_counter()
        actor_before, critic_before = _parameter_vector(controller.pricer.actor), _parameter_vector(controller.pricer.critic)
        totals, br_totals = np.zeros(8), _zero_br_stats()
        active_total, learning_total = 0.0, 0.0
        economics = {key: 0.0 for key in ECONOMIC_TOTALS}
        compensation_sum, compensation_min, compensation_max = 0.0, float('inf'), 0.0
        share_sum, share_min, share_max = 0.0, float('inf'), 0.0
        state = image = action_tensor = None
        astat = dict(n=0, price=0.0, share=0.0, share_sq=0.0, share_cross_std=0.0) if getattr(args, 'log_action_stats', False) else None
        interval_reward = 0.0
        decision_t = 0
        streams = demand_streams(args.seed, TRAIN_DEMAND_TAG, epoch) if isolated else None
        digest = DemandDigest()
        if log_stats:
            controller.pricer.update_stats = _empty_update_stats()
        for t in range(len(rates)):
            absolute_t = epoch * len(rates) + t
            if t % args.frequency == 0:
                state, image = controller.observe(env, args.od_permutation, absolute_t)
                action = controller.update_action(env, absolute_t, "train", args.od_permutation)
                action_tensor = controller.prices.clone()
                decision_t, interval_reward = absolute_t, 0.0
            outcome = _advance(env, controller, rates[t], action, args, streams, digest)
            if astat is not None and getattr(action, "share", None) is not None:
                astat["n"] += 1
                astat["price"] = astat["price"] + np.asarray(action.price, dtype=float)
                astat["share"] = astat["share"] + np.asarray(action.share, dtype=float)
                astat["share_sq"] = astat["share_sq"] + np.asarray(action.share, dtype=float) ** 2
                astat["share_cross_std"] += float(np.std(action.share))
            current_economics = economic_metrics(env, action)
            for key in ECONOMIC_TOTALS:
                economics[key] += current_economics[key]
            compensation_sum += current_economics["compensation_mean"]
            compensation_min = min(compensation_min, current_economics["compensation_min"])
            compensation_max = max(compensation_max, current_economics["compensation_max"])
            if "share_mean" in current_economics:
                share_sum += current_economics["share_mean"]
                share_min = min(share_min, current_economics["share_min"])
                share_max = max(share_max, current_economics["share_max"])
            totals += np.asarray(outcome)
            active_total += env.active_veh
            _accumulate_br_stats(br_totals, env.get_last_step_stats())
            learning_reward = outcome[0] - outcome[1] - baseline[t]
            interval_reward += learning_reward
            learning_total += learning_reward
            last_step = t + 1 == len(rates)
            if (t + 1) % args.frequency == 0 or last_step:
                terminal = last_step and env.active_veh == 0
                if terminal:
                    env.reset()
                next_state, next_image = controller.observe(env, args.od_permutation, absolute_t + 1)
                controller.buffer.push(state, image, action_tensor, next_state, next_image,
                    interval_reward, decision_t, absolute_t + 1, terminal)
                if len(controller.buffer) >= args.batch_size:
                    controller.pricer.update_policy(args.batch_size, controller.buffer,
                        controller.pricer.critic_updates, update_freq=args.update_frequency)
        controller.decay_searching_variance()
        elapsed = previous_elapsed + time.perf_counter() - start_clock
        duration = time.perf_counter() - epoch_clock
        row = dict(zip(["income", "expense", "served", "left", "occu_mile", "occu_minute", "empty_mile", "empty_minute"], totals))
        row.update(epoch=epoch, reward=totals[0]-totals[1], learning_reward=learning_total,
                   act_veh=active_total/len(rates), elapsed_seconds=elapsed,
                   epoch_elapsed_seconds=duration, avg_epoch_seconds=elapsed/(epoch+1))
        row.update(_finalize_br_stats(br_totals))
        row.update(economics, compensation_mean=compensation_sum/len(rates),
                   compensation_min=compensation_min, compensation_max=compensation_max)
        if controller.action_spec.mode == "share":
            row.update(share_mean=share_sum/len(rates), share_min=share_min, share_max=share_max)
            if controller.pricer.kappa is not None:
                row.update(kappa=float(controller.pricer.kappa.value.detach()))
        if astat is not None and astat["n"]:
            n = astat["n"]
            mean_s = astat["share"] / n
            with open(Path(args.store_res_folder) / "action_stats.jsonl", "a") as handle:
                handle.write(json.dumps(dict(epoch=epoch + 1, price_by_zone=(astat["price"] / n).tolist(), share_by_zone=mean_s.tolist(),
                                             share_time_std_by_zone=np.sqrt(np.maximum(astat["share_sq"] / n - mean_s ** 2, 0.0)).tolist(),
                                             share_cross_zone_std=astat["share_cross_std"] / n)) + "\n")
        history.append(row)
        metrics = dict(controller.pricer.last_metrics)
        metrics.update(epoch=epoch, critic_updates=controller.pricer.critic_updates,
                       actor_updates=controller.pricer.update_time, replay_size=len(controller.buffer),
                       actor_parameter_change=float(torch.linalg.vector_norm(_parameter_vector(controller.pricer.actor)-actor_before)),
                       critic_parameter_change=float(torch.linalg.vector_norm(_parameter_vector(controller.pricer.critic)-critic_before)),
                       epsilon=controller.epsilon,
                       lookahead_minutes=controller.pricer.critic_target_tau * (controller.pricer.critic_updates
                                         - controller.pricer.critic_reset_updates) * args.frequency)
        _append_line(digest_path, digest.record(epoch + 1))
        if log_stats:
            _append_line(stats_path, update_stats_record(controller.pricer.update_stats, epoch + 1))
        diagnostics.append(metrics)
        if not all(np.isfinite(v) for v in metrics.values()):
            raise FloatingPointError("non-finite joint training diagnostic")
        if writer is not None:
            writer.add_scalar("Reward/train", row["reward"], epoch)
            writer.flush()
        print(json.dumps({"completed_epoch": epoch+1, "reward": row["reward"], **metrics}), flush=True)
        if torch.cuda.is_available() and str(args.device) == "cuda":
            row["cuda_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
        try:
            import resource
            row["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        except ImportError:
            pass
        every = int(getattr(args, "checkpoint_every", 1))   # round 11: NYC checkpoints hold the whole replay (10 epochs), so they are written every N epochs only
        saved = every <= 1 or (epoch + 1) % every == 0 or epoch + 1 == args.n_epochs
        if saved:
            save_checkpoint(controller, env, args, epoch+1)
        early = getattr(args, "val_early_every", 0) and epoch + 1 <= getattr(args, "val_early_until", 0) and (epoch + 1) % args.val_early_every == 0
        if val_rates is not None and ((args.val_every and (epoch + 1) % args.val_every == 0 and not (getattr(args, "val_early_every", 0) and epoch + 1 <= getattr(args, "val_early_until", 0))) or early):
            validation.append(dict(epoch=epoch + 1, validation_profit=validate(env, controller, rates, val_rates, args)))
            best = max(validation, key=lambda r: r["validation_profit"])
            validation_path.write_text(json.dumps(dict(history=validation, best_epoch=best["epoch"]), indent=1))
            validation = validation
        best_epoch = max(validation, key=lambda r: r["validation_profit"])["epoch"] if validation else None
        if saved:
            protect = [best_epoch]
            if getattr(args, "keep_best_nonzero", False):
                trained = [r for r in validation if r["epoch"] > 0]
                if trained:
                    protect.append(max(trained, key=lambda r: r["validation_profit"])["epoch"])
            prune_checkpoints(args, epoch + 1, args.keep_checkpoints, protect)
        pd.DataFrame(history).to_csv(Path(args.store_res_folder) / "train_log_{}.csv".format(epoch+1), index=False)
        (Path(args.store_res_folder) / "training_diagnostics_{}.json".format(epoch+1)).write_text(
            json.dumps(diagnostics, indent=2), encoding="utf-8")


def selected_epoch(args):
    if getattr(args, "eval_checkpoint", "last") == "best":
        for folder in (Path(args.store_res_folder), Path(str(args.store_res_folder).replace("/tests/", "/results/", 1))):
            path = folder / "validation_log.json"   # test mode stores its output under tests/, the validation log of the run is under results/
            if path.exists():
                return int(json.loads(path.read_text())["best_epoch"])
    return args.n_epochs


def crn_evaluate(env, controller, train_rates, test_rates, args):
    """Round 7: score the frozen policy on the 20 CRN test days of the static references (seeds 201-220); writes crn_test.json."""
    import evaluation as ev
    epoch = args.eval_epoch if args.eval_epoch else selected_epoch(args)
    load_checkpoint(controller, env, args, epoch, training=False)
    controller.pricer.eval()
    _, test_days = ev.day_plan(len(test_rates))
    suffix = ""
    ov = list(getattr(args, "eval_override", []) or [])
    shock = {}
    if getattr(args, "eval_demand_shock", None) is not None:
        shock["demand_scale"] = (lambda f: (lambda t: f if 240 <= t < 480 else 1.0))(float(args.eval_demand_shock))
    if getattr(args, "eval_driver_shock", None) is not None:
        shock["driver_shock"] = (240, float(args.eval_driver_shock))
    if getattr(args, "eval_timing", None) or getattr(args, "eval_kappa_mean", None) is not None or ov or shock:
        # round 9: the contract check above used the training configuration; the scoring environment may differ in the driver model
        args = copy.copy(args)
        if args.eval_timing:
            args.driver_decision_timing = args.eval_timing
        if args.eval_kappa_mean is not None:
            args.driver_kappa_mean = args.eval_kappa_mean
        for item in ov:   # round 11: generic configuration overrides of the scoring environment
            k, v = item.split("=", 1)
            old = getattr(args, k, None)
            setattr(args, k, type(old)(v) if isinstance(old, (int, float)) and not isinstance(old, bool) else v)
        suffix = "_" + (args.eval_tag or "override")
    scores = ev.policy_day_scores(controller, args, env.travel_distance, env.travel_time, env.veh_profiles,
                                  train_rates, test_rates, ev.TEST_SEEDS[:int(getattr(args, 'crn_days', 20))], test_days,
                                  full_horizon=getattr(args, 'eval_full_horizon', False), **shock)
    keys = ("profit", "orders", "driver_hourly", "mean_active", "take_rate", "low_supply_minutes", "mean_price", "mean_share", "driver_income", "consumer_surplus", "revenue", "online_vehicle_hours")   # round 17: last four added (additive)
    out = dict(epoch=int(epoch), seeds=list(ev.TEST_SEEDS[:int(getattr(args, 'crn_days', 20))]), profits=[float(m["profit"]) for m in scores],
               **{k: [float(m[k]) for m in scores] for k in keys if all(k in m for m in scores)},
               **{k: [list(m[k]) for m in scores] for k in ("share_period", "price_period", "price_zone_period") if all(k in m for m in scores)})
    path = Path(args.store_res_folder) / "crn_test_epoch{}{}.json".format(epoch, suffix)
    path.write_text(json.dumps(out, indent=1))
    return out


def evaluate_joint(env, controller, train_rates, test_rates, args):
    if getattr(args, "crn_test", False):
        return crn_evaluate(env, controller, train_rates, test_rates, args)
    load_checkpoint(controller, env, args, selected_epoch(args), training=False)
    controller.pricer.eval()
    repeats = [args.trace_test_k] if args.enable_visual_trace and args.trace_only and args.trace_test_k > 0 else range(1, 6)
    for repeat in repeats:
        seed = args.seed + repeat
        np.random.seed(seed)
        random.seed(seed)
        config = copy.copy(args)
        config.br_random_seed = (args.br_random_seed if args.br_random_seed is not None else args.seed) + repeat
        from evaluation import obs_bin_minutes
        current = Environment(env.travel_distance, env.travel_time, env.veh_profiles, env.num_zone,
                              frequency=obs_bin_minutes(args), br_config=config)
        controller.held_share = None
        _warmup(current, controller, train_rates, args, "test")
        rows = []
        action = None
        target = Path(args.store_res_folder) / "test_log_{}.csv".format(repeat)
        write_outputs = not args.trace_only or not target.exists()
        metadata_path = Path(args.store_res_folder) / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        metadata.update(evaluation_seed=seed, test_log=target.name, num_zone=current.num_zone,
                        frequency=args.frequency, action_space=controller.action_spec.metadata())
        with ExitStack() as stack:
            audit_recorder = trace_recorder = None
            if args.enable_process_audit and write_outputs:
                audit_recorder = ProcessAuditRecorder(args.store_res_folder, repeat, len(test_rates),
                    args.audit_random_sample_count, args.audit_sample_seed)
                stack.callback(audit_recorder.close)
            if args.enable_visual_trace and (args.trace_test_k <= 0 or repeat == args.trace_test_k):
                trace_path = Path(args.trace_dir) if args.trace_dir else Path(args.store_res_folder)/"visual_trace"/target.stem
                if args.trace_dir and args.trace_test_k <= 0:
                    trace_path /= target.stem
                trace_recorder = stack.enter_context(TraceRecorder(trace_path, metadata, args.trace_interval))
            for t in range(len(test_rates)):
                if action is None or t % args.frequency == 0:
                    action = controller.update_action(current, t, "test", args.od_permutation)
                # Held-out demand is an observed count array, matching the legacy evaluator.
                _, schedule = controller.batch_matching(np.sum(current.pass_count, axis=(0, 2)), current.veh_count)
                demand = _prepare_demand_batch(test_rates[t:t+1], action.price, args)[0]
                demand = current.apply_passenger_bounded_rationality(demand, action.price)
                outcome = current.step(demand, schedule, action.price, action.compensation)
                row = dict(zip(["profit", "expense", "served", "left", "occu_mile", "occu_minute", "empty_mile", "empty_minute"], outcome))
                row.update(t=t, policy=action.price.copy(), compensation_policy=action.compensation.copy(),
                           act_veh=current.active_veh, reward=outcome[0]-outcome[1],
                           price_mean=float(action.price.mean()), price_min=float(action.price.min()), price_max=float(action.price.max()))
                row.update(current.get_last_step_stats())
                row.update(economic_metrics(current, action))
                rows.append(row)
                metrics = {key: value for key, value in row.items() if key not in {"policy", "compensation_policy"}}
                if audit_recorder is not None:
                    audit_recorder.record_step(t, action.price, metrics, current)
                if trace_recorder is not None:
                    trace_recorder.record_step(t, action.price, metrics, current, action.compensation)
        if write_outputs:
            pd.DataFrame(rows).to_csv(target, index=False)
        print(json.dumps({"test_repeat": repeat, "steps": len(rows), "reward": sum(row["reward"] for row in rows)}), flush=True)
