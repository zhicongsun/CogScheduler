import logging
import random
import time
from copy import deepcopy
import numpy as np

import experiments
import robots
import sensors
import strategies
import teams

import visualization
from visualization import Visualizer3D
from datetime import datetime
import os

import json
import shutil
import sys
import yaml
from tqdm import trange

import csv
import atexit
import shlex
from typing import Optional


def _append_summary_csv_with_schema_union(summary_path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)

    rename_map = {
        "critical_zones_metrics_json": "safety_zones_json",
    }

    drop_fields = {
        "safety_zone_min_r",
        "safety_zone_min_c",
        "safety_zone_max_r",
        "safety_zone_max_c",
    }

    for old_k, new_k in list(rename_map.items()):
        if old_k in row and new_k not in row:
            row[new_k] = row.get(old_k)
            row.pop(old_k, None)

    for k in list(drop_fields):
        row.pop(k, None)

    if not os.path.exists(summary_path):
        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        return

    with open(summary_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        old_fieldnames = list(reader.fieldnames or [])
        old_rows = list(reader)

    migrated = False
    if old_fieldnames:
        new_fieldnames = []
        for fn in old_fieldnames:
            new_fn = rename_map.get(fn, fn)
            new_fieldnames.append(new_fn)
            if new_fn != fn:
                migrated = True
        if migrated:
            for r in old_rows:
                for old_k, new_k in rename_map.items():
                    if old_k in r and new_k not in r:
                        r[new_k] = r.get(old_k)
                        r.pop(old_k, None)
            old_fieldnames = new_fieldnames

    if any(fn in drop_fields for fn in old_fieldnames):
        migrated = True
        old_fieldnames = [fn for fn in old_fieldnames if fn not in drop_fields]
        for r in old_rows:
            for k in list(drop_fields):
                r.pop(k, None)

    new_keys = [k for k in row.keys() if k not in old_fieldnames]
    if not new_keys:
        if migrated:
            with open(summary_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=old_fieldnames)
                writer.writeheader()
                for r in old_rows:
                    writer.writerow(r)
                writer.writerow(row)
            return
        with open(summary_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=old_fieldnames)
            writer.writerow(row)
        return

    fieldnames = old_fieldnames + new_keys
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in old_rows:
            writer.writerow(r)
        writer.writerow(row)


class TeeStream:
    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass

    def isatty(self):
        for s in self.streams:
            try:
                return bool(s.isatty())
            except Exception:
                continue
        return False


def _make_run_tag(args) -> str:
    use_llm = bool(getattr(args, "expert_llm", False))
    model = (getattr(args, "llm_model", None) or "none") if use_llm else "nollm"
    return (
        f"{getattr(args, 'strategy', 'unknown')}"
        f"__llm={model}"
        f"__extra={int(bool(getattr(args, 'extra_fire_enable', False)))}"
        f"__wind={int(bool(getattr(args, 'wind_enable', False)))}"
        f"__ui={int(getattr(args, 'update_interval', 0))}"
        f"__n={int(getattr(args, 'num_robot', 0))}"
        f"__fn={int(getattr(args, 'fire_num', 0))}"
    )


def _setup_terminal_log(run_dir: str) -> None:
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "terminal.txt")
    os.environ["SOSCHED_TERMINAL_LOG_PATH"] = os.path.abspath(log_path)

    f = open(log_path, "w", encoding="utf-8", buffering=1)
    try:
        sys.__dict__["_SOSCHED_TERMINAL_FILE"] = f
    except Exception:
        pass

    cmd = " ".join([shlex.quote(sys.executable)] + [shlex.quote(a) for a in sys.argv])
    f.write(f"cwd: {os.getcwd()}\n")
    f.write(f"cmd: {cmd}\n")
    f.write(f"timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write("-" * 80 + "\n")

    orig_out = sys.stdout
    orig_err = sys.stderr
    sys.stdout = TeeStream(orig_out, f)
    sys.stderr = TeeStream(orig_err, f)

    def _cleanup():
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        try:
            sys.stdout = orig_out
            sys.stderr = orig_err
        except Exception:
            pass
        try:
            f.flush()
            f.close()
        except Exception:
            pass
        try:
            sys.__dict__.pop("_SOSCHED_TERMINAL_FILE", None)
        except Exception:
            pass

    atexit.register(_cleanup)


def get_init_belief(env):
    initial_belief = dict()
    for key in env.group.keys():
        element = env.group[key]
        initial_belief[key] = np.zeros(len(element.state_space))
        initial_belief[key][element.state] = 1
    return initial_belief


def get_init_position(num_robot, offset=None):
    init_square_size = np.ceil(np.sqrt(num_robot)).astype(int)
    r_off = int(offset[0]) if offset is not None else 0
    c_off = int(offset[1]) if offset is not None else 0
    initial_positions = []
    for i in range(num_robot):
        r, c = np.unravel_index(i, (init_square_size, init_square_size), order='C')
        initial_positions.append((r + r_off, c + c_off))

    return initial_positions


def get_sensor(args):
    camera = sensors.camera.Camera(
        uncertainty=args.uncertainty,
        image_size=args.image_size,
        measure_correct=args.measure_correct
    )
    extinguisher = sensors.extinguisher.Extinguisher(
        suppress_size=args.suppress_size,
        delta_beta=args.delta_beta
    )
    return camera, extinguisher


def get_robot(args, label, fire_center, initial_belief, initial_position, camera, extinguisher):
    robot = robots.UAV(
        label=label,
        fire_center=fire_center,
        init_pos=initial_position,
        image_size=args.image_size,
        belief=initial_belief,
        horizon=args.horizon,
        camera=camera,
        extinguisher=extinguisher,
        capacity=args.capacity,
    )
    return robot


def get_multi_robots(args, dims, fire_centers, initial_belief, initial_positions, camera, extinguisher):
    robots = {}
        
    robot_fire_dict = experiments.utilities.allocate_robots_to_fires(args.fire_num, args.num_robot)
    for i in range(args.num_robot):
        robot = get_robot(args, i+1, fire_centers[robot_fire_dict[i]], deepcopy(initial_belief), initial_positions[i], camera, extinguisher)
        robots[i+1] = robot

    team = teams.UAVTeam(args, robots)
    print("\n[CFG] UAVTeam")
    return team


def get_strategy(args):
    if args.strategy == 'confentropy':
        return strategies.ConfEntropy(args)
    elif args.strategy == 'nocontrol':
        return strategies.NoControl(args)
    else:
        logging.error(f"{args.strategy} Not Implemented! ")


def get_evaluator():
    evaluator = experiments.Evaluator()
    return evaluator


def _normalize_rect(mn, mx, dims):
    r1, c1 = int(mn[0]), int(mn[1])
    r2, c2 = int(mx[0]), int(mx[1])
    r_lo, r_hi = (r1, r2) if r1 <= r2 else (r2, r1)
    c_lo, c_hi = (c1, c2) if c1 <= c2 else (c2, c1)
    r_lo = max(0, min(int(dims[0]) - 1, r_lo))
    r_hi = max(0, min(int(dims[0]) - 1, r_hi))
    c_lo = max(0, min(int(dims[1]) - 1, c_lo))
    c_hi = max(0, min(int(dims[1]) - 1, c_hi))
    return [int(r_lo), int(c_lo)], [int(r_hi), int(c_hi)]


def _rect_center(mn, mx):
    return [int((int(mn[0]) + int(mx[0])) // 2), int((int(mn[1]) + int(mx[1])) // 2)]


def _build_effective_safety_zones(args, dims):
    raw = getattr(args, "safety_zones_raw", None)
    if raw is None:
        raw = getattr(args, "safety_zones", None)
        try:
            setattr(args, "safety_zones_raw", raw)
        except Exception:
            pass

    cfg_enable = getattr(args, "safety_zone_enable", None)
    if cfg_enable is False:
        try:
            setattr(args, "safety_zones_effective", [])
            setattr(args, "safety_zone_enable_effective", False)
        except Exception:
            pass
        return []

    zones_eff = []
    if raw:
        try:
            yaml_mod = __import__("yaml")
            if isinstance(raw, str):
                raw_parsed = yaml_mod.safe_load(raw)
            else:
                raw_parsed = raw
            if isinstance(raw_parsed, (list, tuple)):
                for item in raw_parsed:
                    z = item
                    if isinstance(z, str):
                        try:
                            z = yaml_mod.safe_load(z)
                        except Exception:
                            z = None
                    if not isinstance(z, dict):
                        continue
                    zmin = z.get("min_row_col", None)
                    zmax = z.get("max_row_col", None)
                    if zmin is None or zmax is None:
                        continue
                    try:
                        zmin = [int(zmin[0]), int(zmin[1])]
                        zmax = [int(zmax[0]), int(zmax[1])]
                    except Exception:
                        continue
                    mn, mx = _normalize_rect(zmin, zmax, dims)
                    zones_eff.append({
                        "name": str(z.get("name", "safety_zone")),
                        "weight": float(z.get("weight", 1.0)),
                        "min_row_col": mn,
                        "max_row_col": mx,
                        "zone_center": _rect_center(mn, mx),
                        **({} if z.get("color", None) is None else {"color": str(z.get("color"))}),
                        **({} if z.get("lw", None) is None else {"lw": float(z.get("lw"))}),
                    })
        except Exception:
            zones_eff = []

    enable_eff = bool(zones_eff) and (cfg_enable is not False)
    try:
        setattr(args, "safety_zones_effective", zones_eff)
        setattr(args, "safety_zone_enable_effective", bool(enable_eff))
    except Exception:
        pass
    return zones_eff


def run_with_visualization(args, env, team, strategy, evaluator, logger, visualize=True, mode='simple'):
    show_visualization = bool(getattr(args, "show_visualization", True))
    if visualize:
        if mode == '3d':
            visualizer = Visualizer3D(env.dims, figsize=(15, 12))
        try:
            setattr(visualizer, "show_visualization", show_visualization)
        except Exception:
            pass
        if not show_visualization:
            try:
                import matplotlib.pyplot as plt
                plt.ioff()
            except Exception:
                pass
        frames = []
        save_animation = getattr(args, 'save_animation', True)
        animation_filename = getattr(args, 'animation_filename', 'wildfire_simulation_2.gif')

    delta_p_time = 0
    coverage, accuracy, healthy, onfire, burnt = evaluator.eval_results(env, team)
    logger.append(0, env.dense_state(), team, coverage, accuracy, healthy, onfire, burnt)
    if visualize:
        visualizer.recording = getattr(args, "gif_results_save", False)

    export_pdf = bool(getattr(args, "export_figures_pdf", False))
    export_pdf_interval = int(getattr(args, "export_figures_pdf_interval", 1) or 1)
    export_pdf_interval = max(1, export_pdf_interval)
    export_pdf_dpi = int(getattr(args, "export_figures_pdf_dpi", 300) or 300)
    export_pdf_pad_inches = float(getattr(args, "export_figures_pdf_pad_inches", 0.08) or 0.08)
    export_pdf_steps = getattr(args, "export_figures_pdf_steps", None)
    export_pdf_steps_set = None
    try:
        if export_pdf_steps is not None:
            if isinstance(export_pdf_steps, str):
                try:
                    parsed = yaml.safe_load(export_pdf_steps)
                except Exception:
                    parsed = None
                if isinstance(parsed, (list, tuple, set)):
                    export_pdf_steps_set = {int(x) for x in parsed}
                else:
                    export_pdf_steps_set = {int(x) for x in str(export_pdf_steps).replace(" ", ",").split(",") if str(x).strip() != ""}
            elif isinstance(export_pdf_steps, (list, tuple, set)):
                if len(export_pdf_steps) > 0:
                    export_pdf_steps_set = {int(x) for x in export_pdf_steps}
    except Exception:
        export_pdf_steps_set = None
    export_pdf_root = None
    if export_pdf:
        base = getattr(args, "export_figures_pdf_dir", None)
        base = (str(base).strip() if base is not None else "")
        run_dir = getattr(logger, "save_dir", None) or getattr(args, "run_dir", None) or "results"
        if base:
            export_pdf_root = (base if os.path.isabs(base) else os.path.join(run_dir, base))
        else:
            export_pdf_root = os.path.join(run_dir, "figures")
        try:
            os.makedirs(export_pdf_root, exist_ok=True)
        except Exception:
            export_pdf_root = None

    if visualize:
        if mode == '3d':
            info_gain = None
            suppress_gain = None
            if hasattr(strategy, 'info_weights') and strategy.info_weights:
                info_gain = np.sum(strategy.info_weights, axis=0)
            if hasattr(strategy, 'suppress_weights') and strategy.suppress_weights:
                suppress_gain = np.sum(strategy.suppress_weights, axis=0)
            llm_targets = getattr(strategy, 'last_llm_targets', None)

            is_llm_mode = hasattr(strategy, 'last_llm_targets')
            enhanced_scores = getattr(strategy, 'last_enhanced_scores', None)
            base_scores = getattr(strategy, 'last_scores_global', None)
            scores = None
            if not is_llm_mode or enhanced_scores is None:
                if isinstance(info_gain, np.ndarray) and isinstance(suppress_gain, np.ndarray):
                    ig = info_gain; sg = suppress_gain
                    ign = ig / (np.sum(ig) + 1e-9)
                    sgn = sg / (np.sum(sg) + 1e-9)
                    alpha = 0.5
                    scores = alpha * ign + (1.0 - alpha) * sgn
            visualizer.update_visualization_3d(
                env.dense_state(),
                team.robots,
                info_gain=info_gain,
                suppress_gain=suppress_gain,
                team_belief=team.team_belief,
                step=0,
                coverage=coverage, accuracy=accuracy,
                healthy=healthy, onfire=onfire, burnt=burnt,
                llm_targets=llm_targets,
                scores=scores,
                enhanced_scores=enhanced_scores,
                is_llm_mode=is_llm_mode,
                base_scores=base_scores,
                safety_zones=(getattr(args, "safety_zones_effective", None) if bool(getattr(args, "safety_zone_enable_effective", False)) else None),
                export_pdf=export_pdf,
                export_pdf_root=export_pdf_root,
                export_pdf_interval=export_pdf_interval,
                export_pdf_dpi=export_pdf_dpi,
                export_pdf_steps=export_pdf_steps_set,
                export_pdf_pad_inches=export_pdf_pad_inches,
            )
    env0 = env.dense_state().copy()

    FCR_numer_sum = 0.0
    FCR_valid_steps = 0

    fer_history = []
    fcr_history = []

    if hasattr(logger, 'save_data'):
        logger.save_data.setdefault('FCR_steps', [])
        logger.save_data.setdefault('CFCR_steps', [])
        logger.save_data.setdefault('CFER_steps', [])
        logger.save_data.setdefault('crit_healthy_ratio_steps', [])
        logger.save_data.setdefault('crit_onfire_ratio_steps', [])
        logger.save_data.setdefault('crit_burnt_ratio_steps', [])

    critical_zones = []
    if bool(getattr(args, "safety_zone_enable_effective", False)):
        try:
            for z in (getattr(args, "safety_zones_effective", None) or []):
                if not isinstance(z, dict):
                    continue
                zmin = z.get("min_row_col", None)
                zmax = z.get("max_row_col", None)
                if zmin is None or zmax is None:
                    continue
                mn, mx = _normalize_rect(zmin, zmax, env.dims)
                critical_zones.append({
                    "name": str(z.get("name", "safety_zone")),
                    "weight": float(z.get("weight", 1.0)),
                    "min_row_col": mn,
                    "max_row_col": mx,
                })
        except Exception:
            critical_zones = []

    zones_rt = []
    for z in critical_zones:
        mn, mx = z["min_row_col"], z["max_row_col"]
        r_lo, c_lo = int(mn[0]), int(mn[1])
        r_hi, c_hi = int(mx[0]), int(mx[1])
        mask = np.zeros_like(env0, dtype=bool)
        mask[r_lo:r_hi+1, c_lo:c_hi+1] = True
        cell_cnt = int(mask.sum())
        zones_rt.append({
            "name": z["name"],
            "weight": float(z.get("weight", 1.0)),
            "min_row_col": mn,
            "max_row_col": mx,
            "mask": mask,
            "cell_cnt": cell_cnt,
            "init_non_healthy": int(np.logical_and(mask, (env0 != 0)).sum()),
            "cfcr_history": [],
            "cfer_history": [],
            "onfire_ratio_history": [],
        })

    extra_fire_response_records = {}
    if getattr(args, "extra_fire_enable", False):
        extra_fire_events = []
        for s in getattr(args, "extra_fire_event", []) or []:
            try:
                e = json.loads(s)
                step = int(e["step"])
                center = tuple(e["center"])
                size = int(e.get("size", 3))
                extra_fire_events.append((step, center, size))
            except Exception as ex:
                print(f"[WARN] bad extra_fire_event: {s} ({repr(ex)})")
        triggered_events = set()
    for t in trange(
        1,
        args.total_iterations + 1,
        desc="SimulationTime",
        dynamic_ncols=True,
        leave=True,
    ):
        if getattr(args, "extra_fire_enable", False):
            for (s, center, size) in extra_fire_events:
                if s == t and (s, center, size) not in triggered_events:
                    env.ignite_patch(center, size)
                    triggered_events.add((s, center, size))
                    print(f"\n[Env] Injected new fire patch at step {t} around {center}, size={size}")
                    if hasattr(strategy, "notify_extra_fire_event"):
                        try:
                            strategy.notify_extra_fire_event(step=t, center=center, size=size)
                        except Exception as _e:
                            pass
                    k = (s, center, size)
                    if k not in extra_fire_response_records:
                        extra_fire_response_records[k] = {
                            "trigger_step": int(t),
                            "center": [int(center[0]), int(center[1])],
                            "size": int(size),
                            "first_arrival_step": None,
                            "delay_steps": None,
                        }
        if t > 1 and (t-1) % args.update_interval == 0:
            env.update(team.team_control)

        team.sense(env)
        advance = False
        if t > 1 and (t-1) % args.update_interval == 0:
            advance = True
        team.perception(env, advance)

        coverage, accuracy, healthy, onfire, burnt = evaluator.eval_results(env, team)
        logger.append(t, env.dense_state(), team, coverage, accuracy, healthy, onfire, burnt)

        state_t = env.dense_state()
        fire_mask = (state_t == 1)
        fire_cnt = int(fire_mask.sum())
        if zones_rt:
            for zrt in zones_rt:
                mask = zrt["mask"]
                cell_cnt = int(zrt["cell_cnt"])
                if cell_cnt <= 0:
                    continue
                crit_onfire_cnt = int(np.logical_and(mask, (state_t == 1)).sum())
                onfire_ratio = (crit_onfire_cnt / cell_cnt)
                zrt["onfire_ratio_history"].append(float(onfire_ratio))

                init_nh = int(zrt["init_non_healthy"])
                curr_nh = int(np.logical_and(mask, (state_t != 0)).sum())
                cfer_t = (curr_nh - init_nh) / cell_cnt
                zrt["cfer_history"].append(float(cfer_t))

        curr_non_healthy = int((state_t == 1).sum() + (state_t == 2).sum())
        init_non_healthy = int((env0 == 1).sum() + (env0 == 2).sum())
        fer_t = (curr_non_healthy / init_non_healthy - 1.0) if init_non_healthy > 0 else 0.0
        fer_history.append(float(fer_t))
        if fire_cnt == 0:
            step_fcr = 1.0
            covered_mask = None
        else:
            covered_mask = np.zeros_like(fire_mask, dtype=bool)
            def footprint_indices(center, size, dims):
                r0, c0 = center
                R = (size - 1) // 2
                r1, r2 = max(0, r0 - R), min(dims[0]-1, r0 + R)
                c1, c2 = max(0, c0 - R), min(dims[1]-1, c0 + R)
                rr, cc = np.meshgrid(np.arange(r1, r2+1), np.arange(c1, c2+1), indexing='ij')
                return rr.ravel(), cc.ravel()
            for _, robot in team.robots.items():
                r, c = robot.position
                img_sz = getattr(robot.camera, 'image_size', 1)
                rr, cc = footprint_indices((r, c), img_sz, env.dims)
                covered_mask[rr, cc] = True
            step_fcr = np.logical_and(covered_mask, fire_mask).sum() / fire_cnt
        if zones_rt:
            for zrt in zones_rt:
                mask = zrt["mask"]
                fire_cnt_crit = int(np.logical_and(mask, fire_mask).sum())
                if fire_cnt_crit == 0:
                    step_cfcr = 1.0
                else:
                    step_cfcr = np.logical_and(covered_mask, np.logical_and(mask, fire_mask)).sum() / fire_cnt_crit
                zrt["cfcr_history"].append(float(step_cfcr))
        if hasattr(logger, 'save_data'):
            logger.save_data['FCR_steps'].append(float(step_fcr))

        fcr_history.append(float(step_fcr))
        FCR_numer_sum += step_fcr
        FCR_valid_steps += 1
        if (t-1) % args.communication == 0:
            start_p_time = time.time()
            if hasattr(strategy, 'plan') and 'step' in strategy.plan.__code__.co_varnames:
                strategy.plan(env, team.robots, team.team_belief, step=t)
            else:
                strategy.plan(env, team.robots, team.team_belief)
            end_p_time = time.time()
            delta_p_time = end_p_time - start_p_time
            logger.append_time(delta_p_time)

        team.navigation()

        if getattr(args, "extra_fire_enable", False) and extra_fire_response_records:
            for _k, rec in extra_fire_response_records.items():
                if rec.get("first_arrival_step", None) is not None:
                    continue
                cr, cc = int(rec["center"][0]), int(rec["center"][1])
                size = int(rec.get("size", 1))
                default_radius = max(0, (size - 1) // 2)
                response_radius = int(getattr(args, "extra_fire_response_radius", default_radius))
                arrived = False
                for _rid, robot in team.robots.items():
                    rr, rc = int(robot.position[0]), int(robot.position[1])
                    if max(abs(rr - cr), abs(rc - cc)) <= response_radius:
                        arrived = True
                        break
                if arrived:
                    rec["first_arrival_step"] = int(t)
                    rec["delay_steps"] = int(t - int(rec["trigger_step"]))

        if visualize:
            if mode == '3d':
                info_gain = None
                suppress_gain = None
                if hasattr(strategy, 'info_weights') and strategy.info_weights:
                    info_gain = np.sum(strategy.info_weights, axis=0)
                if hasattr(strategy, 'suppress_weights') and strategy.suppress_weights:
                    suppress_gain = np.sum(strategy.suppress_weights, axis=0)
                llm_targets = getattr(strategy, 'last_llm_targets', None)
                is_llm_mode = hasattr(strategy, 'last_llm_targets')
                enhanced_scores = getattr(strategy, 'last_enhanced_scores', None)
                base_scores = getattr(strategy, 'last_scores_global', None)
                scores = None
                if not is_llm_mode or enhanced_scores is None:
                    if isinstance(info_gain, np.ndarray) and isinstance(suppress_gain, np.ndarray):
                        ig = info_gain; sg = suppress_gain
                        ign = ig / (np.sum(ig) + 1e-9)
                        sgn = sg / (np.sum(sg) + 1e-9)
                        alpha = 0.5
                        scores = alpha * ign + (1.0 - alpha) * sgn
                        
                visualizer.update_visualization_3d(
                    env.dense_state(),
                    team.robots,
                    info_gain=info_gain,
                    suppress_gain=suppress_gain,
                    team_belief=team.team_belief,
                    step=t,
                    coverage=coverage, accuracy=accuracy,
                    healthy=healthy, onfire=onfire, burnt=burnt,
                    llm_targets=llm_targets,
                    scores=scores,
                    enhanced_scores=enhanced_scores,
                    is_llm_mode=is_llm_mode,
                    base_scores=base_scores,
                    fer_history=fer_history, fcr_history=fcr_history,
                    safety_zones=getattr(args, "safety_zones", None),
                    export_pdf=export_pdf,
                    export_pdf_root=export_pdf_root,
                    export_pdf_interval=export_pdf_interval,
                    export_pdf_dpi=export_pdf_dpi,
                    export_pdf_steps=export_pdf_steps_set,
                    export_pdf_pad_inches=export_pdf_pad_inches,
                )        
        if env.end:
            print(f"\n[Env] Simulation ends at {t} steps")
            break
    
    if visualize and show_visualization:
        visualizer.show()
    
    if visualize and getattr(args, "gif_results_save", False):
        rusults_dir = getattr(logger, "save_dir", None) or getattr(args, "run_dir", None)
        if not rusults_dir:
            run_tag = _make_run_tag(args)
            rusults_dir = os.path.join("results", run_tag, datetime.now().strftime("%Y%m%d_%H%M%S"))
            try:
                logger.save_dir = rusults_dir
            except Exception:
                pass
        os.makedirs(rusults_dir, exist_ok=True)

        try:
            with open(os.path.join(rusults_dir, "args_used.json"), "w", encoding="utf-8") as f:
                json.dump(vars(args), f, indent=2, ensure_ascii=False)
            with open(os.path.join(rusults_dir, "args_used.yaml"), "w", encoding="utf-8") as f:
                yaml.safe_dump(vars(args), f, sort_keys=False, allow_unicode=True)

            with open(os.path.join(rusults_dir, "cmd.txt"), "w", encoding="utf-8") as f:
                f.write(" ".join(sys.argv) + "\n")

            cfg_path = getattr(args, "config", None)
            if cfg_path:
                cfg_path = os.path.abspath(cfg_path)
                if os.path.exists(cfg_path):
                    shutil.copy(cfg_path, os.path.join(rusults_dir, "config_used.yaml"))
        except Exception as e:
            print(f"[WARN] failed to save config snapshot to results dir: {repr(e)}")
        
        try:
            visualizer.save_gif_from_cache(
                rusults_dir=rusults_dir,
                fps=1
            )
        except Exception as e:
            print(f"[WARN] failed to save GIFs: {repr(e)}")
        if visualize and (not show_visualization):
            try:
                visualizer.close()
            except Exception:
                pass

    if hasattr(logger, "save_data"):
        events_list = list(extra_fire_response_records.values())
        logger.save_data["extra_fire_response_events"] = events_list
        delays = [e.get("delay_steps") for e in events_list if e.get("delay_steps") is not None]
        logger.save_data["extra_fire_response_latency_steps_observed_min"] = (int(min(delays)) if delays else -1)
        logger.save_data["extra_fire_response_latency_steps_observed_n"] = int(len(delays))

    envT = env.dense_state().copy()

    init_non_healthy = int((env0 != 0).sum())
    final_non_healthy = int((envT != 0).sum())
    FER = (final_non_healthy / init_non_healthy - 1.0) if init_non_healthy > 0 else float('inf')

    FCR = (FCR_numer_sum / FCR_valid_steps) if FCR_valid_steps > 0 else 0.0

    critical_zones_metrics = []
    for zrt in zones_rt:
        mask = zrt["mask"]
        cell_cnt = int(zrt["cell_cnt"])
        if cell_cnt <= 0:
            continue
        init_nh = int(zrt["init_non_healthy"])
        final_nh = int(np.logical_and(mask, (envT != 0)).sum())
        cfer = (final_nh - init_nh) / cell_cnt
        cfcr = float(np.mean(np.asarray(zrt["cfcr_history"], dtype=float))) if zrt["cfcr_history"] else 0.0
        final_healthy = float(np.logical_and(mask, (envT == 0)).sum() / cell_cnt)
        final_onfire = float(np.logical_and(mask, (envT == 1)).sum() / cell_cnt)
        final_burnt = float(np.logical_and(mask, (envT == 2)).sum() / cell_cnt)
        if zrt["onfire_ratio_history"]:
            arr = np.asarray(zrt["onfire_ratio_history"], dtype=float)
            max_onfire = float(np.max(arr))
            auc_onfire = float(np.sum(arr))
        else:
            max_onfire = 0.0
            auc_onfire = 0.0
        critical_zones_metrics.append({
            "name": zrt["name"],
            "weight": float(zrt.get("weight", 1.0)),
            "min_row_col": list(zrt["min_row_col"]),
            "max_row_col": list(zrt["max_row_col"]),
            "CFCR": float(cfcr),
            "CFER": float(cfer),
            "final_healthy_crit": float(final_healthy),
            "final_onfire_crit": float(final_onfire),
            "final_burnt_crit": float(final_burnt),
            "max_onfire_crit": float(max_onfire),
            "auc_onfire_crit": float(auc_onfire),
        })

    if hasattr(logger, 'save_data'):
        logger.save_data['FER'] = float(FER)
        logger.save_data['FCR'] = float(FCR)
        logger.save_data['critical_zones_metrics'] = critical_zones_metrics


def main():
    args = experiments.argparser.parse_arguments()
    np.random.seed(args.seed)
    random.seed(args.seed)

    run_tag = _make_run_tag(args)
    prefix = getattr(args, "run_dir_prefix", None)
    if prefix and str(prefix).strip() and str(prefix).strip().lower() not in ("none", "null"):
        run_dir = str(prefix).strip()
    else:
        run_dir = os.path.join("results", run_tag, datetime.now().strftime("%Y%m%d_%H%M%S"))
    setattr(args, "run_tag", run_tag)
    setattr(args, "run_dir", run_dir)
    _setup_terminal_log(run_dir)

    try:
        step_sel = int(getattr(args, "expert_extra_fire_event_step", -1))
    except Exception:
        step_sel = -1
    try:
        idx_sel = int(getattr(args, "expert_extra_fire_event_index", -1))
    except Exception:
        idx_sel = -1

    raw_events = getattr(args, "extra_fire_event", []) or []
    parsed_events = []
    for e in raw_events:
        try:
            if isinstance(e, str):
                e = json.loads(e)
            s = int(e["step"])
            center = [int(e["center"][0]), int(e["center"][1])]
            size = int(e.get("size", 3))
            parsed_events.append({"step": s, "center": center, "size": size})
        except Exception:
            continue

    chosen = None
    if step_sel >= 0:
        for e in parsed_events:
            if int(e["step"]) == step_sel:
                chosen = e
                break
        if chosen is None and parsed_events:
            print(f"[WARN] expert_extra_fire_event_step={step_sel} not found in extra_fire_event list; expert LLM will NOT be anchored to a specific extra fire.")
    elif idx_sel >= 0:
        if 0 <= idx_sel < len(parsed_events):
            chosen = parsed_events[idx_sel]
        elif parsed_events:
            print(f"[WARN] expert_extra_fire_event_index={idx_sel} out of range (n={len(parsed_events)}); expert LLM will NOT be anchored to a specific extra fire.")

    if chosen is not None:
        setattr(args, "extra_fire_center", chosen["center"])
        setattr(args, "extra_fire_size", chosen["size"])

    env, fire_centers = experiments.environments.get_environment(args)
    try:
        _build_effective_safety_zones(args, env.dims)
    except Exception:
        try:
            setattr(args, "safety_zones_effective", [])
            setattr(args, "safety_zone_enable_effective", False)
        except Exception:
            pass
    logger = experiments.Logger(args)
    logger.save_dir = run_dir
    initial_belief = get_init_belief(env)
    initial_positions = get_init_position(args.num_robot, offset=getattr(args, "uav_init_offset", None))
    camera, extinguisher = get_sensor(args)
    team = get_multi_robots(args, env.dims, fire_centers, initial_belief, initial_positions, camera, extinguisher)
    strategy = get_strategy(args)
    evaluator = get_evaluator()

    start = time.time()

    visualize = getattr(args, 'visualize', True)
    mode = getattr(args, 'visualization_mode', '3d')
    
    run_with_visualization(args, env, team, strategy, evaluator, logger, visualize, mode)
    
    end = time.time()
    runtime = end - start
    logger.save_data['runtime'] = float(runtime)

    experiments.utilities.print_metrics(logger)
    
    pt = np.asarray(logger.save_data.get("plan_time", []), dtype=float)

    raw = getattr(args, "extra_fire_event", []) or []
    events = []
    for e in raw:
        if isinstance(e, str):
            events.append(json.loads(e))
        else:
            events.append(e)
    
    response_latency = getattr(strategy, "extra_fire_first_arrival_delay_steps", None)

    zones_metrics = logger.save_data.get("critical_zones_metrics", []) or []

    def _wavg(items, key: str) -> Optional[float]:
        if not items:
            return None
        ws = []
        vs = []
        for z in items:
            try:
                w = float(z.get("weight", 1.0))
                v = float(z.get(key, 0.0))
            except Exception:
                continue
            ws.append(max(0.0, w))
            vs.append(v)
        if not vs:
            return None
        denom = float(sum(ws))
        if denom <= 0:
            return float(sum(vs)) / float(len(vs))
        return float(sum(w * v for w, v in zip(ws, vs))) / denom

    critical_zone_valid = int((len(zones_metrics) > 0))
    CFCR = _wavg(zones_metrics, "CFCR")
    CFER = _wavg(zones_metrics, "CFER")
    final_healthy_crit = _wavg(zones_metrics, "final_healthy_crit")
    final_onfire_crit = _wavg(zones_metrics, "final_onfire_crit")
    final_burnt_crit = _wavg(zones_metrics, "final_burnt_crit")
    max_onfire_crit = _wavg(zones_metrics, "max_onfire_crit")
    auc_onfire_crit = _wavg(zones_metrics, "auc_onfire_crit")

    zones_info = (getattr(args, "safety_zones_effective", None) or []) if bool(getattr(args, "safety_zone_enable_effective", False)) else []
    safety_zones_json = json.dumps(zones_info, ensure_ascii=False)
    safety_zone_enable = bool(getattr(args, "safety_zone_enable_effective", False))

    metrics = {
        "runtime_s": float(logger.save_data.get("runtime", 0.0)),
        "final_healthy": float(logger.save_data["healthy"][-1]),
        "final_onfire": float(logger.save_data["onfire"][-1]),
        "final_burnt": float(logger.save_data["burnt"][-1]),
        "FER": float(logger.save_data.get("FER", 0.0)),
        "FCR": float(logger.save_data.get("FCR", 0.0)),
        "critical_zone_valid": critical_zone_valid,
        "CFCR": CFCR,
        "CFER": CFER,
        "final_healthy_crit": final_healthy_crit,
        "final_onfire_crit": final_onfire_crit,
        "final_burnt_crit": final_burnt_crit,
        "max_onfire_crit": max_onfire_crit,
        "auc_onfire_crit": auc_onfire_crit,
        "safety_zones_json": safety_zones_json,
        "safety_zone_enable": bool(safety_zone_enable),

        "fire_num": int(getattr(args, "fire_num", 0)),
        "update_interval": int(getattr(args, "update_interval", 0)),
        "num_robot": int(getattr(args, "num_robot", 0)),

        "strategy": getattr(args, "strategy", None),
        "extra_fire_enable": bool(getattr(args, "extra_fire_enable", False)),
        "expert_llm": bool(getattr(args, "expert_llm", False)),
        "wind_enable": bool(getattr(args, "wind_enable", False)),

        "zone_urgency_enable": bool(getattr(args, "zone_urgency_enable", False)),
        "zone_urgency_sigma": float(getattr(args, "zone_urgency_sigma", 4.0)),
        "zone_urgency_base_weight": float(getattr(args, "zone_urgency_base_weight", 2.0)),
        "zone_urgency_fire_gate": bool(getattr(args, "zone_urgency_fire_gate", False)),

        "windx": float(getattr(args, "windx", 0.0)),
        "windy": float(getattr(args, "windy", 0.0)),
        "wind_k": float(getattr(args, "wind_k", 0.0)),
        "wind_speed": (float(getattr(args, "wind_speed", 0.0)) if getattr(args, "wind_speed", None) is not None else None),
        "wind_dir_deg": (float(getattr(args, "wind_dir_deg", 0.0)) if getattr(args, "wind_dir_deg", None) is not None else None),
        "wind_k_per_speed": (float(getattr(args, "wind_k_per_speed", 0.0)) if getattr(args, "wind_k_per_speed", None) is not None else None),

        "extra_fire_events": json.dumps(events, ensure_ascii=False),

        "llm_model": (getattr(args, "llm_model", None) or "none"),
        "expert_llm_trigger": int(getattr(args, "expert_llm_trigger", -1)),
        "llm_prompt_profile_priority": getattr(args, "llm_prompt_profile_priority", None),
        "llm_prompt_profile_beta": getattr(args, "llm_prompt_profile_beta", None),
        "llm_ltm_profile_beta": getattr(args, "llm_ltm_profile_beta", None),
        "llm_user_payload_profile_beta": getattr(args, "llm_user_payload_profile_beta", None),
        "llm_user_payload_ablation_config_beta": getattr(args, "llm_user_payload_ablation_config_beta", None),
        "llm_beta_score_mode": getattr(args, "llm_beta_score_mode", "arrival_only"),
        "llm_beta_blend_mode": getattr(args, "llm_beta_blend_mode", "additive"),
        "llm_beta_dynamic_center": bool(getattr(args, "llm_beta_dynamic_center", False)),
        "llm_nav_by_scores": bool(getattr(args, "llm_nav_by_scores", False)),
        "llm_assign_ratio": float(getattr(args, "llm_assign_ratio", 0.4)),
        "llm_assign_timeout_steps": int(getattr(args, "llm_assign_timeout_steps", 0)),
        "uav_init_offset": str(getattr(args, "uav_init_offset", None)),
        "initial_fire_center": str(getattr(args, "initial_fire_center", None)),

        "llm_trigger_mode": getattr(args, "llm_trigger_mode", "fixed"),
        "llm_trigger_min_step": int(getattr(args, "llm_trigger_min_step", 10)),
        "llm_trigger_cooldown": int(getattr(args, "llm_trigger_cooldown", 15)),
        "llm_trigger_max_calls": int(getattr(args, "llm_trigger_max_calls", 3)),
        "llm_trigger_on_new_fire": bool(getattr(args, "llm_trigger_on_new_fire", True)),
        "llm_trigger_zone_threat_dist": int(getattr(args, "llm_trigger_zone_threat_dist", 8)),
        "llm_trigger_on_release": bool(getattr(args, "llm_trigger_on_release", True)),
        "llm_actual_call_count": int(getattr(strategy, "_llm_call_count", 0)),
        "llm_stm_enable": bool(getattr(args, "llm_stm_enable", False)),
        "llm_feedback_enable": bool(getattr(args, "llm_feedback_enable", False)),

        "plan_time_avg_s": float(pt.mean()),
        "plan_time_p95_s": float(np.percentile(pt, 95)),
        "plan_time_max_s": float(pt.max()),
        "plan_time_sum_s": float(pt.sum()),
        "plan_time_n": int(pt.size),
        "extra_fire_response_latency_steps": (int(response_latency) if response_latency is not None else -1),
        "extra_fire_response_latency_steps_observed_min": int(logger.save_data.get("extra_fire_response_latency_steps_observed_min", -1)),
        "extra_fire_response_latency_steps_observed_n": int(logger.save_data.get("extra_fire_response_latency_steps_observed_n", 0)),
        "extra_fire_response_events": json.dumps(logger.save_data.get("extra_fire_response_events", []), ensure_ascii=False),
    }
    rusults_dir = logger.save_dir
    metrics["run_dir"] = rusults_dir
    metrics["timestamp"] = os.path.basename(rusults_dir)

    with open(os.path.join(rusults_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    csv_path = os.path.join(rusults_dir, "metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        writer.writeheader()
        writer.writerow(metrics)


    summary_path = os.path.join("results", "summary.csv") 
    _append_summary_csv_with_schema_union(summary_path, metrics)

if __name__ == "__main__":
    main()  
