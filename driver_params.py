"""Read NYC driver parameters from the line-B JSON (never hard-coded).

Only `scenarios_recommended` entries `main` and `sensitivity` are honoured.
`optional_pending_supervisor` (cancelled) and `optional_pending_implementation`
are deliberately ignored.  The top-level `Lambda.value` (2.62) is a literature
sensitivity value and is never used for the main scenario.
"""
import hashlib
import json
from pathlib import Path

DEFAULT_JSON = Path(__file__).resolve().parents[1] / "artifacts" / "nyc_driver_params" / "driver_params_nyc.json"
DRAFT_PREFIX = "taskB_draft"


def sensitivity_names(data):
    names = []
    for entry in data["scenarios_recommended"].get("sensitivity", []):
        key = [k for k in entry if k in ("theta_d", "Lambda")]
        if len(key) != 1:
            raise ValueError("sensitivity entry must override exactly one of theta_d, Lambda: {}".format(entry))
        names.append("{}={:g}".format(key[0], entry[key[0]]))
    return names


def load_driver_params(path=None, scenario="main"):
    path = Path(path) if path else DEFAULT_JSON
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    rec = data["scenarios_recommended"]
    alpha = float(data["alpha_per_min"]["value"])
    main = rec["main"]
    params = dict(theta_d=float(main["theta_d"]), Lambda=float(main["Lambda"]), alpha=alpha,
                  decision_period=int(data["decision_period_min"]))
    if scenario != "main":
        match = [e for e in rec.get("sensitivity", []) if scenario in
                 ["{}={:g}".format(k, e[k]) for k in ("theta_d", "Lambda") if k in e]]
        if len(match) != 1:
            raise ValueError("unknown scenario {!r}; choose main or one of {}".format(scenario, sensitivity_names(data)))
        for k in ("theta_d", "Lambda"):
            if k in match[0]:
                params[k if k == "theta_d" else "Lambda"] = float(match[0][k])
    if "kappa_delta" in main or "kappa_mean" in main:  # v2calib file: state-dependent decision parameters
        params.update(state_dependence=bool(main.get("state_dependence", True)),
                      kappa_mean=float(main.get("kappa_mean", 0.0)), kappa_delta=float(main.get("kappa_delta", 0.0)))
    params.update(scenario=scenario, status=str(data.get("status")), sha256=hashlib.sha256(raw).hexdigest(),
                  path=str(path))
    return params


def is_draft(params):
    status = str(params.get("status", ""))
    return status.startswith(DRAFT_PREFIX) or status.endswith("_draft")


def check_draft_guard(params, run_class, allow_draft):
    if is_draft(params) and run_class == "formal" and not allow_draft:
        raise ValueError("driver parameters have draft status {!r}; formal runs require "
                         "--allow_draft_driver_params".format(params["status"]))


def apply_to_args(args):
    """Override args with JSON driver parameters; returns the metadata dict or None."""
    path = getattr(args, "driver_params_json", None)
    scenario = getattr(args, "driver_params_scenario", None)
    if not path and not scenario:
        return None
    params = load_driver_params(path, scenario or "main")
    check_draft_guard(params, getattr(args, "run_class", "smoke"), getattr(args, "allow_draft_driver_params", False))
    args.beta_driver = params["theta_d"]
    args.loss_aversion = params["Lambda"]
    args.reference_alpha = params["alpha"]
    args.driver_decision_period = params["decision_period"]
    if params.get("state_dependence"):
        args.driver_state_dependence = True
        args.driver_kappa_mean = params["kappa_mean"]
        args.driver_kappa_delta = params["kappa_delta"]
    return params
