import networkx as nx
import numpy as np
from operator import itemgetter
import scipy.ndimage as sn
import scipy.stats as ss
from copy import deepcopy
from collections import defaultdict

from experiments import utilities, environments
from objectives import objective
from models import bayesian
from .base_strategy import BaseStrategy
import scipy.stats as ss
from .llm_assistant import LLMWildfireAssistant


class ConfEntropy(BaseStrategy):
    def __init__(self, args) -> None:
        super().__init__(args)
        self.confidence = np.zeros((self.dimension, self.dimension))
        self.omega = [[[] for _ in range(self.dimension)] for _ in range(self.dimension)]
        self.sigma_omega = 1

        self.extra_fire_enable = getattr(args, "extra_fire_enable", False)
        self.extra_fire_center = tuple(getattr(args, "extra_fire_center", [])) or None
        self.extra_fire_size = getattr(args, "extra_fire_size", None)

        self.zone_urgency_enable = bool(getattr(args, "zone_urgency_enable", False))
        self.zone_urgency_fire_gate = bool(getattr(args, "zone_urgency_fire_gate", False))
        self._zone_urgency_map = None

        self.llm_beta_enable = bool(getattr(args, "llm_beta_enable", False))
        self.llm_beta_max = float(getattr(args, "llm_beta_max", 1.0))
        self.llm_beta_sigma = float(getattr(args, "llm_beta_sigma", 2.0))
        self.llm_beta_gamma = float(getattr(args, "llm_beta_gamma", 0.5))
        self.extra_fire_beta_llm = 0.0
        self.llm_beta_score_mode = str(getattr(args, "llm_beta_score_mode", "arrival_only"))
        self.llm_beta_blend_mode = str(getattr(args, "llm_beta_blend_mode", "additive"))
        self.llm_beta_dynamic_center = bool(getattr(args, "llm_beta_dynamic_center", False))
        self.llm_nav_by_scores = bool(getattr(args, "llm_nav_by_scores", False))
        self.llm_assign_timeout_steps = int(getattr(args, "llm_assign_timeout_steps", 0))
        self._llm_assign_ratio = float(getattr(args, "llm_assign_ratio", 0.4))
        self.last_scores_global = None
        self.last_enhanced_scores = None

        self.extra_fire_candidates = []


        self.expert_llm_trigger = getattr(args, "expert_llm_trigger", 10000)
        self.use_expert_llm = getattr(args, "expert_llm", False)
        if self.use_expert_llm:
            self.llm = LLMWildfireAssistant(
                use_llm=True,
                model_name=getattr(args, "llm_model", "gpt-4o-mini"),
                temperature=getattr(args, "llm_temperature", 0.3),
                max_tokens=getattr(args, "llm_max_tokens", 600),
                api_key=getattr(args, "llm_api_key", None),
                api_base=getattr(args, "llm_api_base", None),
                debug=bool(getattr(args, "llm_debug", False)),
                prompt_profile_priority=getattr(args, "llm_prompt_profile_priority", None),
                prompt_profile_beta=getattr(args, "llm_prompt_profile_beta", None),
                prompt_dir="prompts",
                user_payload_profile_beta=getattr(args, "llm_user_payload_profile_beta", None),
                user_payload_ablation_config_beta=getattr(args, "llm_user_payload_ablation_config_beta", None),
                retry_on_empty=bool(getattr(args, "llm_retry_on_empty", True)),
                max_retries=int(getattr(args, "llm_max_retries", 1)),
                replay_file=getattr(args, "llm_replay_file", None),
            )
        else:
            self.llm = None
        
        self._plan_step = 0

        self._extra_fire_active = False
        self._llm_has_triggered = False
        self._extra_fire_assigned = set()
        self._extra_fire_trigger_step = getattr(args, "expert_llm_trigger", 0)
        self._extra_fire_hold_steps = getattr(args, "extra_fire_hold_steps", 1)

        self.llm_trigger_mode = str(getattr(args, "llm_trigger_mode", "fixed"))
        self.llm_trigger_min_step = int(getattr(args, "llm_trigger_min_step", 10))
        self.llm_trigger_cooldown = int(getattr(args, "llm_trigger_cooldown", 15))
        self.llm_trigger_max_calls = int(getattr(args, "llm_trigger_max_calls", 3))
        self.llm_trigger_on_new_fire = bool(getattr(args, "llm_trigger_on_new_fire", True))
        self.llm_trigger_zone_threat_dist = int(getattr(args, "llm_trigger_zone_threat_dist", 8))
        self.llm_trigger_on_release = bool(getattr(args, "llm_trigger_on_release", True))
        self._last_llm_trigger_step = None
        self._llm_call_count = 0
        self._unprocessed_fire_candidates = False

        self.llm_stm_enable = bool(getattr(args, "llm_stm_enable", False))
        self.llm_feedback_enable = bool(getattr(args, "llm_feedback_enable", False))
        self._cognitive_memory = []

        self._extra_fire_first_arrival_step = None
        self.extra_fire_first_arrival_delay_steps = None
        self._extra_fire_start_step_sim = None
        self._extra_fire_first_arrival_step_sim = None


    def notify_extra_fire_event(self, step, center, size):
        try:
            e = {"step": int(step), "center": [int(center[0]), int(center[1])], "size": int(size)}
            self.extra_fire_candidates.append(e)
            self._unprocessed_fire_candidates = True
        except Exception:
            return

    def _should_release_extra_task(self, env,robot, current_step):
        dr = abs(robot.position[0] - self.extra_fire_center[0])
        dc = abs(robot.position[1] - self.extra_fire_center[1])
        near_enough = max(dr, dc) <= self._extra_fire_completion_radius

        long_enough = (current_step - self._extra_fire_start_step) >= self._extra_fire_hold_steps

        target_patch = env.dense_state()[
            max(0, self.extra_fire_center[0]-1):self.extra_fire_center[0]+2,
            max(0, self.extra_fire_center[1]-1):self.extra_fire_center[1]+2,
        ]
        no_fire = np.count_nonzero(target_patch == 1) == 0

        return (near_enough and long_enough) or no_fire
        
    def _build_zone_urgency_map(self):
        args = getattr(self, "args", None)
        dim = self.dimension
        sigma = float(getattr(args, "zone_urgency_sigma", 4.0)) if args else 4.0
        base_w = float(getattr(args, "zone_urgency_base_weight", 2.0)) if args else 2.0

        urgency = np.zeros((dim, dim), dtype=float)

        zones = (getattr(args, "safety_zones_effective", None) or []) if args else []
        zone_enabled = bool(getattr(args, "safety_zone_enable_effective", False)) if args else False
        if not zone_enabled or not zones:
            self._zone_urgency_map = np.ones((dim, dim), dtype=float)
            return

        for z in zones:
            if not isinstance(z, dict):
                continue
            zmin = z.get("min_row_col", None)
            zmax = z.get("max_row_col", None)
            if zmin is None or zmax is None:
                continue
            r_lo, c_lo = int(zmin[0]), int(zmin[1])
            r_hi, c_hi = int(zmax[0]), int(zmax[1])
            r_lo, r_hi = max(0, min(r_lo, dim - 1)), max(0, min(r_hi, dim - 1))
            c_lo, c_hi = max(0, min(c_lo, dim - 1)), max(0, min(c_hi, dim - 1))
            w = float(z.get("weight", 1.0))

            mask = np.zeros((dim, dim), dtype=float)
            mask[r_lo:r_hi + 1, c_lo:c_hi + 1] = 1.0
            blob = sn.filters.gaussian_filter(mask, sigma=sigma)
            m = float(blob.max())
            if m > 1e-12:
                blob /= m
            urgency += base_w * w * blob

        self._zone_urgency_map = 1.0 + urgency

    def _get_zone_urgency(self, suppress_gain=None):
        if self._zone_urgency_map is None:
            self._build_zone_urgency_map()
        if self.zone_urgency_fire_gate and suppress_gain is not None:
            sg = np.asarray(suppress_gain, dtype=float)
            fire_mask = (sg > 1e-9).astype(float)
            fire_mask = sn.filters.maximum_filter(fire_mask, size=3)
            return 1.0 + (self._zone_urgency_map - 1.0) * fire_mask
        return self._zone_urgency_map

    def _record_stm_outcome(self, env, current_step, reason):
        if not self._cognitive_memory:
            return
        last = self._cognitive_memory[-1]
        if last.get("outcome") is not None:
            return
        last["outcome"] = {
            "release_step": int(current_step),
            "release_reason": reason,
            "steps_elapsed": int(current_step) - int(last["trigger_step"]),
            "zone_status_at_release": self._compute_zone_snapshot(env),
        }

    def _compute_zone_snapshot(self, env):
        state = env.dense_state()
        args = getattr(self, "args", None)
        zone_enabled = bool(getattr(args, "safety_zone_enable_effective", False)) if args else False
        zones = (getattr(args, "safety_zones_effective", None) or []) if args else []
        if not zone_enabled or not zones:
            return []
        snapshots = []
        for z in zones:
            if not isinstance(z, dict):
                continue
            zmin, zmax = z.get("min_row_col"), z.get("max_row_col")
            if not zmin or not zmax:
                continue
            r_lo = min(int(zmin[0]), int(zmax[0]))
            r_hi = max(int(zmin[0]), int(zmax[0]))
            c_lo = min(int(zmin[1]), int(zmax[1]))
            c_hi = max(int(zmin[1]), int(zmax[1]))
            r_hi = min(r_hi, state.shape[0] - 1)
            c_hi = min(c_hi, state.shape[1] - 1)
            patch = state[r_lo:r_hi + 1, c_lo:c_hi + 1]
            total = max(int(patch.size), 1)
            snapshots.append({
                "name": str(z.get("name", "zone")),
                "n_cells": total,
                "n_healthy": int((patch == 0).sum()),
                "n_onfire": int((patch == 1).sum()),
                "n_burnt": int((patch == 2).sum()),
                "onfire_ratio": round(float((patch == 1).sum()) / total, 3),
                "damaged_ratio": round(float((patch != 0).sum()) / total, 3),
            })
        return snapshots

    def _min_fire_to_zone_dist(self, suppress_gain):
        args = getattr(self, "args", None)
        zone_enabled = bool(getattr(args, "safety_zone_enable_effective", False)) if args else False
        zones = (getattr(args, "safety_zones_effective", None) or []) if args else []
        if not zone_enabled or not zones:
            return None
        sg = np.asarray(suppress_gain, dtype=float)
        front_rows, front_cols = np.where(sg > 1e-9)
        if front_rows.size == 0:
            return None

        zone_rects = []
        for z in zones:
            if not isinstance(z, dict):
                continue
            zmin = z.get("min_row_col")
            zmax = z.get("max_row_col")
            if zmin is None or zmax is None:
                continue
            r_lo, c_lo = int(zmin[0]), int(zmin[1])
            r_hi, c_hi = int(zmax[0]), int(zmax[1])
            if r_lo > r_hi:
                r_lo, r_hi = r_hi, r_lo
            if c_lo > c_hi:
                c_lo, c_hi = c_hi, c_lo
            zone_rects.append((r_lo, c_lo, r_hi, c_hi))
        if not zone_rects:
            return None

        global_min = float("inf")
        for i in range(front_rows.size):
            r, c = int(front_rows[i]), int(front_cols[i])
            for (r_lo, c_lo, r_hi, c_hi) in zone_rects:
                dr = 0 if (r_lo <= r <= r_hi) else min(abs(r - r_lo), abs(r - r_hi))
                dc = 0 if (c_lo <= c <= c_hi) else min(abs(c - c_lo), abs(c - c_hi))
                d = max(dr, dc)
                if d < global_min:
                    global_min = d
            if global_min == 0:
                break
        return int(global_min)

    def _should_trigger_llm(self, env, current_step, suppress_gain):
        if not self.use_expert_llm or self.llm is None or not self.extra_fire_enable:
            return False
        if not (self.extra_fire_center is not None or len(self.extra_fire_candidates) > 0):
            return False
        
        if self.llm_trigger_mode == "fixed":
            return (not self._llm_has_triggered
                    and not self._extra_fire_active
                    and current_step > int(self.expert_llm_trigger))

        if current_step < self.llm_trigger_min_step:
            return False
        if (self._last_llm_trigger_step is not None
                and current_step - self._last_llm_trigger_step < self.llm_trigger_cooldown):
            return False
        if self.llm_trigger_max_calls > 0 and self._llm_call_count >= self.llm_trigger_max_calls:
            return False
        if self._extra_fire_active and self._extra_fire_assigned:
            return False

        if self.llm_trigger_on_new_fire and self._unprocessed_fire_candidates:
            return True
        if self.llm_trigger_zone_threat_dist > 0 and suppress_gain is not None:
            d = self._min_fire_to_zone_dist(suppress_gain)
            if d is not None and d < self.llm_trigger_zone_threat_dist:
                return True
        if (self.llm_trigger_on_release
                and self._llm_has_triggered
                and not self._extra_fire_active):
            return True

        return False

    def _find_most_threatening_fire_front(self, suppress_gain, env):
        args = getattr(self, "args", None)
        zone_enabled = bool(getattr(args, "safety_zone_enable_effective", False)) if args else False
        zones = (getattr(args, "safety_zones_effective", None) or []) if args else []
        if not zone_enabled or not zones:
            return None

        sg = np.asarray(suppress_gain, dtype=float)
        threshold = 1e-9
        front_rows, front_cols = np.where(sg > threshold)
        if front_rows.size == 0:
            return None

        zone_rects = []
        for z in zones:
            if not isinstance(z, dict):
                continue
            zmin = z.get("min_row_col")
            zmax = z.get("max_row_col")
            if zmin is None or zmax is None:
                continue
            r_lo, c_lo = int(zmin[0]), int(zmin[1])
            r_hi, c_hi = int(zmax[0]), int(zmax[1])
            if r_lo > r_hi:
                r_lo, r_hi = r_hi, r_lo
            if c_lo > c_hi:
                c_lo, c_hi = c_hi, c_lo
            zone_rects.append((r_lo, c_lo, r_hi, c_hi, float(z.get("weight", 1.0))))

        if not zone_rects:
            return None

        best_r, best_c = None, None
        best_score = (-1e30,)

        for i in range(front_rows.size):
            r, c = int(front_rows[i]), int(front_cols[i])
            min_dist = float("inf")
            for (r_lo, c_lo, r_hi, c_hi, w) in zone_rects:
                dr = 0 if (r_lo <= r <= r_hi) else min(abs(r - r_lo), abs(r - r_hi))
                dc = 0 if (c_lo <= c <= c_hi) else min(abs(c - c_lo), abs(c - c_hi))
                d = max(dr, dc) / max(w, 0.01)
                if d < min_dist:
                    min_dist = d
            candidate = (-min_dist, float(sg[r, c]))
            if candidate > best_score:
                best_score = candidate
                best_r, best_c = r, c

        return (best_r, best_c) if best_r is not None else None

    def _compute_beta_blob(self, shape, suppress_gain=None, env=None):
        if (not self.use_expert_llm or not self.llm_beta_enable
                or not self._llm_has_triggered or self.extra_fire_center is None):
            return None

        center = self.extra_fire_center
        if self.llm_beta_dynamic_center and suppress_gain is not None:
            dyn = self._find_most_threatening_fire_front(suppress_gain, env)
            if dyn is not None:
                center = dyn

        blob = np.zeros(shape, dtype=float)
        er, ec = center
        if 0 <= er < shape[0] and 0 <= ec < shape[1]:
            blob[er, ec] = 1.0
            blob = sn.filters.gaussian_filter(blob, sigma=self.llm_beta_sigma)
            m = float(blob.max())
            if m > 1e-12:
                blob /= m
            return (1.0 + float(self.extra_fire_beta_llm)) * float(self.llm_beta_gamma) * blob
        return None

    def plan(self, env, robots, team_belief, step=None):
        predicted_belief = deepcopy(team_belief)
        belief_updates = int(self.horizon//self.update_interval)
        for _ in range(belief_updates):
            predicted_belief = self.filter.update_belief(env.group, predicted_belief, True,
                                                         dict(), self.measure_correct, self.threshold)

        information_gain = objective.compute_entropy(predicted_belief, self.dimension)
        suppress_gain = objective.compute_suppress_gain(predicted_belief, self.dimension)

        self.update_confidence(robots, team_belief)

        self.info_weights = [np.zeros((self.dimension, self.dimension)) for _ in range(self.num_robot)]
        self.suppress_weights = [np.zeros((self.dimension, self.dimension)) for _ in range(self.num_robot)]

        self._plan_step += 1
        current_step = int(step) if step is not None else int(self._plan_step)
        if self._should_trigger_llm(env, current_step, suppress_gain):
            priority_ids = set()
            robot_snapshot = []
            for rid, robot in robots.items():
                robot_snapshot.append({
                    "id": int(rid),
                    "position": [int(robot.position[0]), int(robot.position[1])],
                    "suppressant_left": float(getattr(robot, "capacity", 0)),
                    "suppressant_max": float(getattr(robot, "max_capacity", 0)),
                })
            fire_state = env.dense_state()
            fire_stats = {
                "active_fires": int((fire_state == 1).sum()),
                "burnt_cells": int((fire_state == 2).sum()),
                "step": getattr(env, "iter", None)
            }
            if self.extra_fire_center is None and not (self.llm_beta_enable and len(self.extra_fire_candidates) > 0):
                raise RuntimeError(
                    "[LLM] missing extra_fire_center under fail-fast policy. "
                    "Set expert_extra_fire_event_index/step (or extra_fire_center), "
                    "or enable llm_beta_enable with non-empty extra_fire_candidates."
                )
            try:
                if self.llm_beta_enable and self.extra_fire_candidates:
                    args = getattr(self, "args", None)

                    def _chebyshev(a, b):
                        return int(max(abs(int(a[0]) - int(b[0])), abs(int(a[1]) - int(b[1]))))

                    def _bearing8(dr, dc):
                        dr = float(dr); dc = float(dc)
                        if abs(dr) < 1e-12 and abs(dc) < 1e-12:
                            return "C"
                        vert = "N" if dr > 0 else ("S" if dr < 0 else "")
                        horiz = "E" if dc > 0 else ("W" if dc < 0 else "")
                        if abs(dr) > 2.0 * abs(dc):
                            return vert or ("E" if dc > 0 else "W")
                        if abs(dc) > 2.0 * abs(dr):
                            return horiz or ("N" if dr > 0 else "S")
                        return f"{vert}{horiz}" if (vert or horiz) else "C"

                    def _bucket_distance_cells(d):
                        if d is None:
                            return None
                        d = float(d)
                        if d < 3:
                            return "very_close"
                        if d < 8:
                            return "close"
                        if d < 15:
                            return "medium"
                        return "far"

                    def _bucket_angle_deg(a):
                        if a is None:
                            return None
                        a = float(a)
                        if a <= 30:
                            return "aligned"
                        if a <= 60:
                            return "semi_aligned"
                        if a <= 120:
                            return "crosswind"
                        return "opposed"

                    def _bucket_alignment_cos(c):
                        if c is None:
                            return None
                        c = float(c)
                        if c >= 0.8:
                            return "strong_downwind"
                        if c >= 0.5:
                            return "downwind"
                        if c > -0.5:
                            return "crosswind"
                        if c > -0.8:
                            return "upwind"
                        return "strong_upwind"

                    def _wind_strength_level(w_norm_val, wind_k_val):
                        try:
                            w_norm_val = float(w_norm_val)
                        except Exception:
                            w_norm_val = 0.0
                        try:
                            wind_k_val = float(wind_k_val)
                        except Exception:
                            wind_k_val = 0.0
                        eff = abs(wind_k_val) * w_norm_val
                        if eff < 0.2:
                            return "calm"
                        if eff < 0.8:
                            return "breeze"
                        if eff < 1.5:
                            return "windy"
                        return "strong_wind"

                    def _threat_relation(is_downwind, is_upwind, crosswind_offset, downwind_proj, cheb_dist):
                        d_tag = _bucket_distance_cells(cheb_dist)
                        on_path = None
                        if crosswind_offset is not None and cheb_dist is not None:
                            try:
                                on_path = (float(crosswind_offset) <= max(1.5, 0.35 * float(cheb_dist)))
                            except Exception:
                                on_path = None

                        if bool(is_downwind):
                            suffix = ""
                            if downwind_proj is not None and float(downwind_proj) < 0:
                                suffix = "_proj_neg"
                            if on_path is True:
                                return f"downwind_{d_tag}_on_path{suffix}"
                            if on_path is False:
                                return f"downwind_{d_tag}_off_path{suffix}"
                            return f"downwind_{d_tag}{suffix}"
                        if bool(is_upwind):
                            return f"upwind_{d_tag}"
                        if on_path is True:
                            return f"crosswind_{d_tag}_on_path"
                        if on_path is False:
                            return f"crosswind_{d_tag}_off_path"
                        return f"crosswind_{d_tag}"

                    def _dist_to_rect_chebyshev(p, mn, mx):
                        pr, pc = int(p[0]), int(p[1])
                        r1, c1 = int(mn[0]), int(mn[1])
                        r2, c2 = int(mx[0]), int(mx[1])
                        rlo, rhi = (r1, r2) if r1 <= r2 else (r2, r1)
                        clo, chi = (c1, c2) if c1 <= c2 else (c2, c1)
                        dr = 0 if (rlo <= pr <= rhi) else min(abs(pr - rlo), abs(pr - rhi))
                        dc = 0 if (clo <= pc <= chi) else min(abs(pc - clo), abs(pc - chi))
                        return int(max(dr, dc))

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

                    safety_zones = []
                    safety_zone_enable_eff = bool(getattr(args, "safety_zone_enable_effective", False)) if args is not None else False
                    if safety_zone_enable_eff:
                        raw_eff = getattr(args, "safety_zones_effective", None) if args is not None else None
                        if isinstance(raw_eff, (list, tuple)):
                            for z in raw_eff:
                                if not isinstance(z, dict):
                                    continue
                                zmin = z.get("min_row_col", None)
                                zmax = z.get("max_row_col", None)
                                if zmin is None or zmax is None:
                                    continue
                                mn, mx = _normalize_rect(zmin, zmax, env.dims)
                                zcenter = z.get("zone_center", None)
                                if not (isinstance(zcenter, (list, tuple)) and len(zcenter) >= 2):
                                    zcenter = _rect_center(mn, mx)
                                safety_zones.append({
                                    "name": str(z.get("name", "safety_zone")),
                                    "weight": float(z.get("weight", 1.0)),
                                    "min_row_col": mn,
                                    "max_row_col": mx,
                                    "zone_center": [int(zcenter[0]), int(zcenter[1])],
                                })

                    wind_enable = bool(getattr(args, "wind_enable", False)) if args is not None else False
                    windx = None
                    windy = None
                    wind_k_val = None
                    w = None
                    w_norm = 0.0
                    w_hat = np.array([0.0, 0.0], dtype=float)
                    wind_bearing_8 = None
                    wind_strength_level = None
                    if wind_enable:
                        windx = float(getattr(args, "windx", 0.0)) if args is not None else 0.0
                        windy = float(getattr(args, "windy", 0.0)) if args is not None else 0.0
                        wind_k_val = float(getattr(args, "wind_k", 0.0)) if args is not None else 0.0
                        w = np.array([windx, windy], dtype=float)
                        w_norm = float(np.linalg.norm(w))
                        w_hat = (w / (w_norm + 1e-12)) if w_norm > 1e-12 else np.array([0.0, 0.0], dtype=float)
                        wind_bearing_8 = _bearing8(w_hat[0], w_hat[1]) if w_norm > 1e-12 else "CALM"
                        wind_strength_level = _wind_strength_level(w_norm, wind_k_val)

                    events_sem = []
                    for e in self.extra_fire_candidates:
                        center = e.get("center", None)
                        if not center or len(center) < 2:
                            continue
                        erc = [int(center[0]), int(center[1])]
                        ev = {
                            "step": int(e.get("step", -1)),
                            "center": erc,
                            "size": int(e.get("size", 3)),
                        }
                        if safety_zones:
                            zlist = []
                            for z in safety_zones:
                                zmin = z["min_row_col"]; zmax = z["max_row_col"]
                                zcenter = _rect_center(zmin, zmax)
                                dist_to_zone = _dist_to_rect_chebyshev(erc, zmin, zmax)
                                dr = int(zcenter[0]) - int(erc[0])
                                dc = int(zcenter[1]) - int(erc[1])
                                delta = np.array([float(dr), float(dc)], dtype=float)
                                d_norm = float(np.linalg.norm(delta))
                                delta_hat = (delta / (d_norm + 1e-12)) if d_norm > 1e-12 else np.array([0.0, 0.0], dtype=float)

                                rel = {
                                    "zone_name": str(z.get("name", "safety_zone")),
                                    "dist_to_zone_boundary_chebyshev": int(dist_to_zone),
                                    "zone_distance_level": _bucket_distance_cells(dist_to_zone),
                                    "zone_bearing_8": _bearing8(dr, dc),
                                }

                                if wind_enable and (w_norm > 1e-12) and (d_norm > 1e-12):
                                    cosv = float(np.clip(np.dot(w_hat, delta_hat), -1.0, 1.0))
                                    wind_alignment_cos = round(cosv, 2)
                                    wind_to_zone_angle_deg = round(float(np.degrees(np.arccos(cosv))), 2)
                                    proj = float(np.dot(delta, w_hat))
                                    wind_rel_downwind_projection_cells = round(proj, 2)
                                    perp2 = float(max(d_norm * d_norm - proj * proj, 0.0))
                                    wind_rel_crosswind_offset_cells = round(float(np.sqrt(perp2)), 2)
                                    theta_thresh_cos = 0.5
                                    wind_rel_is_zone_downwind = bool(cosv >= theta_thresh_cos)
                                    wind_rel_is_zone_upwind = bool(cosv <= -theta_thresh_cos)

                                    wind_rel_threat_relation = _threat_relation(
                                        is_downwind=wind_rel_is_zone_downwind,
                                        is_upwind=wind_rel_is_zone_upwind,
                                        crosswind_offset=wind_rel_crosswind_offset_cells,
                                        downwind_proj=wind_rel_downwind_projection_cells,
                                        cheb_dist=dist_to_zone,
                                    )

                                    rel.update({
                                        "wind_rel_alignment_cos": wind_alignment_cos,
                                        "wind_rel_to_zone_angle_deg": wind_to_zone_angle_deg,
                                        "wind_rel_downwind_projection_cells": wind_rel_downwind_projection_cells,
                                        "wind_rel_crosswind_offset_cells": wind_rel_crosswind_offset_cells,
                                        "wind_rel_is_zone_downwind": wind_rel_is_zone_downwind,
                                        "wind_rel_is_zone_upwind": wind_rel_is_zone_upwind,
                                        "wind_rel_alignment_level": _bucket_alignment_cos(wind_alignment_cos),
                                        "wind_rel_angle_level": _bucket_angle_deg(wind_to_zone_angle_deg),
                                        "wind_rel_threat_relation": wind_rel_threat_relation,
                                    })

                                zlist.append(rel)
                            ev["event_zone_relations"] = zlist
                            _min_dist = int(min(zv["dist_to_zone_boundary_chebyshev"] for zv in zlist))
                            ev["min_dist_to_zone_boundary_chebyshev"] = _min_dist
                            ev["min_dist_to_zone_level"] = _bucket_distance_cells(_min_dist)
                        events_sem.append(ev)

                    grid_axes_convention = {
                        "pos_format": "[row, col]",
                        "viz_axes": "x=col, y=row (origin='lower')",
                    }
                    if wind_enable:
                        grid_axes_convention["wind_vector"] = "[windx(row), windy(col)] (fire spreads more easily along +wind direction)"

                    fire_semantics = {
                        "grid_axes_convention": grid_axes_convention,
                        "wind_enable": wind_enable,
                        "safety_zones": safety_zones,
                        "candidate_fire_events_enriched": events_sem,
                    }
                    if wind_enable:
                        fire_semantics["wind"] = {
                            "windx": float(windx),
                            "windy": float(windy),
                            "wind_k": float(wind_k_val),
                            "wind_bearing_8": wind_bearing_8,
                            "wind_strength_level": wind_strength_level,
                        }

                    if self.llm_stm_enable and self._cognitive_memory:
                        fire_semantics["short_term_memory"] = [
                            {k: v for k, v in rec.items()}
                            for rec in self._cognitive_memory
                        ]
                    if self.llm_feedback_enable:
                        fire_semantics["current_zone_status"] = self._compute_zone_snapshot(env)

                    long_term_memory = None
                    try:
                        ltm_profile = getattr(args, "llm_ltm_profile_beta", None) if args is not None else None
                        if ltm_profile is not None:
                            p = str(ltm_profile).strip()
                        else:
                            p = ""
                        if p and p.lower() not in ("null", "none", "false", "0"):
                            import os as _os
                            cand_paths = []
                            if (_os.path.sep in p) or p.endswith(".yaml") or p.endswith(".yml") or p.endswith(".json"):
                                cand_paths.append(p)
                            else:
                                base = _os.path.join(_os.getcwd(), "prompts")
                                cand_paths.append(_os.path.join(base, f"{p}.yaml"))
                                cand_paths.append(_os.path.join(base, f"{p}.yml"))
                                cand_paths.append(_os.path.join(base, f"{p}.json"))

                            path = None
                            for cp in cand_paths:
                                try:
                                    ap = _os.path.abspath(cp)
                                    if _os.path.exists(ap):
                                        path = ap
                                        break
                                except Exception:
                                    continue
                            if path is not None:
                                if path.endswith(".json"):
                                    import json as _json
                                    with open(path, "r", encoding="utf-8") as f:
                                        data = _json.load(f)
                                else:
                                    yaml_mod = __import__("yaml")
                                    with open(path, "r", encoding="utf-8") as f:
                                        data = yaml_mod.safe_load(f)
                                if isinstance(data, dict):
                                    long_term_memory = data.get("long_term_memory", data)
                                    if isinstance(long_term_memory, dict):
                                        long_term_memory.setdefault("_ltm_profile", p)
                    except Exception:
                        long_term_memory = None
                    beta_rsp = self.llm.suggest_extra_fire_beta(
                        robots=robot_snapshot,
                        fire_semantics=fire_semantics,
                        long_term_memory=long_term_memory,
                        beta_max=self.llm_beta_max,
                    )
                    if isinstance(beta_rsp, list):
                        beta_rsp = beta_rsp[0] if beta_rsp else {}
                    candidates = fire_semantics.get("candidate_fire_events_enriched") or fire_semantics.get("extra_fire_events_enriched") or self.extra_fire_candidates
                    idx = int(beta_rsp.get("chosen_event_index", 0))
                    idx = max(0, min(idx, len(candidates) - 1))
                    chosen = candidates[idx]
                    self.extra_fire_center = tuple(chosen["center"])
                    self.extra_fire_size = int(chosen.get("size", 3))
                    self.extra_fire_beta_llm = float(beta_rsp.get("beta_llm", 0.0))
                    msg = (
                        f"\n[LLM] beta_llm={self.extra_fire_beta_llm:.3f}, "
                        f"chosen extra fire idx={idx}, center={self.extra_fire_center}, size={self.extra_fire_size}"
                    )
                    try:
                        from tqdm import tqdm
                        tqdm.write(msg)
                    except Exception:
                        print(msg)
                else:
                    self.extra_fire_beta_llm = 0.0

                llm_choice = self.llm.suggest_priority_locations(
                    extra_fire_center=self.extra_fire_center,
                    robots=robot_snapshot,
                    fire_stats=fire_stats,
                    top_k=min(10, max(1, int(self._llm_assign_ratio * len(robot_snapshot))))
                )
                if llm_choice:
                    self._extra_fire_active = True
                    self._llm_has_triggered = True
                    self._extra_fire_assigned = set(llm_choice)
                    self._extra_fire_start_step = self._plan_step
                    self._extra_fire_first_arrival_step = None
                    self.extra_fire_first_arrival_delay_steps = None
                    self._extra_fire_start_step_sim = current_step
                    self._extra_fire_first_arrival_step_sim = None
                    self._extra_fire_hold_steps = 1
                    self._extra_fire_completion_radius = 3
                    self._last_llm_trigger_step = current_step
                    self._llm_call_count += 1
                    self._unprocessed_fire_candidates = False
                    if self.llm_stm_enable or self.llm_feedback_enable:
                        self._cognitive_memory.append({
                            "call_index": self._llm_call_count,
                            "trigger_step": int(current_step),
                            "chosen_center": list(self.extra_fire_center),
                            "beta_llm": round(float(self.extra_fire_beta_llm), 3),
                            "n_assigned": len(self._extra_fire_assigned),
                            "assigned_ids": sorted(self._extra_fire_assigned),
                            "zone_status_at_trigger": self._compute_zone_snapshot(env),
                            "outcome": None,
                        })
                try:
                    from tqdm import tqdm
                    tqdm.write("\n[LLM] Used")
                except Exception:
                    print("\n[LLM] Used")
                priority_ids = set(llm_choice)
                if priority_ids:
                    msg = f"[LLM] recommended UAVs to handle extra fire, ids: {sorted(priority_ids)}"
                    try:
                        from tqdm import tqdm
                        tqdm.write(msg)
                    except Exception:
                        print(msg)
            except Exception as e:
                msg = f"\n[LLM] expert failed to allocate UAVs: {repr(e)}"
                try:
                    from tqdm import tqdm
                    tqdm.write(msg)
                except Exception:
                    print(msg)
                self._llm_call_count += 1
                self._last_llm_trigger_step = current_step
            if self.extra_fire_center is None:
                raise RuntimeError(
                    "[LLM] extra_fire_center is still None after expert LLM stage (fail-fast). "
                    "Please set expert_extra_fire_event_index/step, or ensure llm_beta_enable can select a candidate event."
                )
            er, ec = self.extra_fire_center
            probs = np.zeros(3)
            probs[1] = 1.0
            team_belief[(er, ec)] = probs

        if (self.llm_beta_score_mode == "sustained_assign"
                and self._extra_fire_active
                and self.extra_fire_center is not None):
            _fs = env.dense_state()
            _er, _ec = self.extra_fire_center
            if 0 <= _er < _fs.shape[0] and 0 <= _ec < _fs.shape[1] and _fs[_er, _ec] != 1:
                if self.llm_stm_enable or self.llm_feedback_enable:
                    self._record_stm_outcome(env, current_step, "fire_suppressed")
                self._extra_fire_assigned.clear()
                self._extra_fire_active = False
                try:
                    from tqdm import tqdm
                    tqdm.write("[sustained_assign] fire at center suppressed – releasing all assigned UAVs")
                except Exception:
                    print("[sustained_assign] fire at center suppressed – releasing all assigned UAVs")

        if (self.llm_assign_timeout_steps > 0
                and self._extra_fire_active
                and self._extra_fire_start_step is not None
                and self._extra_fire_assigned):
            elapsed = self._plan_step - self._extra_fire_start_step
            if elapsed > self.llm_assign_timeout_steps:
                msg = (f"\n[LLM timeout] {elapsed} steps since assignment "
                       f"(limit={self.llm_assign_timeout_steps}) – releasing "
                       f"{len(self._extra_fire_assigned)} assigned UAVs")
                try:
                    from tqdm import tqdm
                    tqdm.write(msg)
                except Exception:
                    print(msg)
                if self.llm_stm_enable or self.llm_feedback_enable:
                    self._record_stm_outcome(env, current_step, "timeout")
                self._extra_fire_assigned.clear()
                self._extra_fire_active = False

        for ridx, (rid, robot) in enumerate(robots.items()):
            if self._extra_fire_active and rid in self._extra_fire_assigned:
                robot.reached_extra_fire = False
                r0, c0 = robot.position
                half_row = (robot.camera.image_size-1)//2
                half_col = (robot.camera.image_size-1)//2
                er, ec = self.extra_fire_center
                for ri, dr in enumerate(np.arange(-half_row, half_row+1, 1)):
                    for ci, dc in enumerate(np.arange(-half_col, half_col+1, 1)):
                        r = r0 + dr
                        c = c0 + dc
                        if 0 <= r < env.dense_state().shape[0] and 0 <= c < env.dense_state().shape[1]:
                            if r == er and c == ec:
                                robot.reached_extra_fire = True
                if robot.reached_extra_fire:
                    if self._extra_fire_first_arrival_step is None:
                        self._extra_fire_first_arrival_step = self._plan_step
                        self.extra_fire_first_arrival_delay_steps = int(
                            self._extra_fire_first_arrival_step - self._extra_fire_start_step
                        )
                    if self._extra_fire_first_arrival_step_sim is None and self._extra_fire_start_step_sim is not None:
                        self._extra_fire_first_arrival_step_sim = current_step
                        self.extra_fire_first_arrival_delay_steps = int(
                            self._extra_fire_first_arrival_step_sim - self._extra_fire_start_step_sim
                        )
                    if self.llm_beta_score_mode != "sustained_assign":
                        self._extra_fire_assigned.discard(rid)
                        if not self._extra_fire_assigned:
                            if self.llm_stm_enable or self.llm_feedback_enable:
                                self._record_stm_outcome(env, current_step, "all_arrived")
                            self._extra_fire_active = False
                    if not getattr(robot, '_reported_extra_arrival', False):
                        robot._reported_extra_arrival = True
                        msg = f"\n[LLM UAV] UAV {rid} reached extra fire (mode={self.llm_beta_score_mode})"
                        try:
                            from tqdm import tqdm
                            tqdm.write(msg)
                        except Exception:
                            print(msg)
                    suppress_weights = sn.filters.convolve(suppress_gain,
                                                        np.ones((self.suppress_size, self.suppress_size)),
                                                        mode='constant', cval=0)
                    info_weights = sn.filters.convolve(information_gain,
                                                    np.ones((self.image_size, self.image_size)),
                                                    mode='constant', cval=0)
                    norm_info_weights = info_weights / np.sum(info_weights)
                    norm_suppress_weights = suppress_weights / np.sum(suppress_weights)
                    if self.zone_urgency_enable:
                        scores = self.confidence * norm_suppress_weights * self._get_zone_urgency(suppress_gain) + (1 - self.confidence) * norm_info_weights
                    else:
                        scores = self.confidence * norm_suppress_weights + (1 - self.confidence) * norm_info_weights
                    self.last_scores_global = scores.copy()
                    _blob = self._compute_beta_blob(scores.shape, suppress_gain=suppress_gain, env=env)
                    if _blob is not None:
                        if self.llm_beta_blend_mode == "multiplicative":
                            scores = scores * (1.0 + _blob)
                        else:
                            scores = scores + _blob
                    self.last_enhanced_scores = scores
                    robot_path = self.graph_search(robot.position, robot.horizon, scores)
                    shape = env.dense_state().shape
                    discount = 0.8
                    for idx, location in enumerate(robot_path[::-1]):
                        supp_half_row = (self.suppress_size-1)//2
                        supp_half_col = (self.suppress_size-1)//2
                        for ri, dr in enumerate(np.arange(-supp_half_row, supp_half_row+1, 1)):
                            for ci, dc in enumerate(np.arange(-supp_half_col, supp_half_col+1, 1)):
                                r = location[0] + dr
                                c = location[1] + dc
                                if 0 <= r < shape[0] and 0 <= c < shape[1]:
                                    suppress_gain[r, c] *= pow(discount, idx+1)
                        info_half_row = (self.image_size-1)//2
                        info_half_col = (self.image_size-1)//2
                        for ri, dr in enumerate(np.arange(-info_half_row, info_half_row+1, 1)):
                            for ci, dc in enumerate(np.arange(-info_half_col, info_half_col+1, 1)):
                                r = location[0] + dr
                                c = location[1] + dc
                                if 0 <= r < shape[0] and 0 <= c < shape[1]:
                                    information_gain[r, c] *= pow(discount, idx+1)
                    robot.plan = robot_path[1:]
                    self.info_weights[ridx] = norm_info_weights
                    self.suppress_weights[ridx] = norm_suppress_weights
                else:
                    if self.llm_nav_by_scores:
                        suppress_weights = sn.filters.convolve(suppress_gain,
                                                            np.ones((self.suppress_size, self.suppress_size)),
                                                            mode='constant', cval=0)
                        info_weights = sn.filters.convolve(information_gain,
                                                        np.ones((self.image_size, self.image_size)),
                                                        mode='constant', cval=0)
                        norm_info_weights = info_weights / np.sum(info_weights)
                        norm_suppress_weights = suppress_weights / np.sum(suppress_weights)
                        if self.zone_urgency_enable:
                            scores = self.confidence * norm_suppress_weights * self._get_zone_urgency(suppress_gain) + (1 - self.confidence) * norm_info_weights
                        else:
                            scores = self.confidence * norm_suppress_weights + (1 - self.confidence) * norm_info_weights
                        self.last_scores_global = scores.copy()
                        _blob = self._compute_beta_blob(scores.shape, suppress_gain=suppress_gain, env=env)
                        if _blob is not None:
                            if self.llm_beta_blend_mode == "multiplicative":
                                scores = scores * (1.0 + _blob)
                            else:
                                scores = scores + _blob
                        self.last_enhanced_scores = scores
                        robot_path = self.graph_search(robot.position, robot.horizon, scores)
                        shape = env.dense_state().shape
                        discount = 0.8
                        for idx, location in enumerate(robot_path[::-1]):
                            supp_half_row = (self.suppress_size-1)//2
                            supp_half_col = (self.suppress_size-1)//2
                            for ri, dr in enumerate(np.arange(-supp_half_row, supp_half_row+1, 1)):
                                for ci, dc in enumerate(np.arange(-supp_half_col, supp_half_col+1, 1)):
                                    r = location[0] + dr
                                    c = location[1] + dc
                                    if 0 <= r < shape[0] and 0 <= c < shape[1]:
                                        suppress_gain[r, c] *= pow(discount, idx+1)
                            info_half_row = (self.image_size-1)//2
                            info_half_col = (self.image_size-1)//2
                            for ri, dr in enumerate(np.arange(-info_half_row, info_half_row+1, 1)):
                                for ci, dc in enumerate(np.arange(-supp_half_col, supp_half_col+1, 1)):
                                    r = location[0] + dr
                                    c = location[1] + dc
                                    if 0 <= r < shape[0] and 0 <= c < shape[1]:
                                        information_gain[r, c] *= pow(discount, idx+1)
                        robot.plan = robot_path[1:]
                        self.info_weights[ridx] = norm_info_weights
                        self.suppress_weights[ridx] = norm_suppress_weights
                    else:
                        robot.fire_center = self.extra_fire_center
                        distances = []
                        for (dr, dc) in self.movements:
                            if (dr, dc) == (0, 0):
                                continue
                            new_position = (robot.position[0] + dr, robot.position[1] + dc)
                            dist = np.linalg.norm(np.array(new_position) - np.array(robot.fire_center))
                            if 0 <= new_position[0] < self.dimension and 0 <= new_position[1] < self.dimension:
                                distances.append((new_position, dist))
                        next_position, _ = min(distances, key=lambda x: x[1])
                        robot.plan = [next_position]
            else:
                if robot.reached_fire:
                    suppress_weights = sn.filters.convolve(
                        suppress_gain,
                        np.ones((self.suppress_size, self.suppress_size)),
                        mode='constant',
                        cval=0,
                    )
                    info_weights = sn.filters.convolve(
                        information_gain,
                        np.ones((self.image_size, self.image_size)),
                        mode='constant',
                        cval=0,
                    )
                    norm_info_weights = info_weights / np.sum(info_weights)
                    norm_suppress_weights = suppress_weights / np.sum(suppress_weights)
                    if self.zone_urgency_enable:
                        scores = self.confidence * norm_suppress_weights * self._get_zone_urgency(suppress_gain) + (1 - self.confidence) * norm_info_weights
                    else:
                        scores = self.confidence * norm_suppress_weights + (1 - self.confidence) * norm_info_weights
                    self.last_scores_global = scores.copy()
                    _blob = None
                    if self.llm_beta_score_mode == "global_beta":
                        _blob = self._compute_beta_blob(scores.shape, suppress_gain=suppress_gain, env=env)
                        if _blob is not None:
                            if self.llm_beta_blend_mode == "multiplicative":
                                scores = scores * (1.0 + _blob)
                            else:
                                scores = scores + _blob
                    self.last_enhanced_scores = scores
                    robot_path = self.graph_search(robot.position, robot.horizon, scores)
                    shape = env.dense_state().shape
                    discount = 0.8
                    for idx, location in enumerate(robot_path[::-1]):
                        supp_half_row = (self.suppress_size - 1) // 2
                        supp_half_col = (self.suppress_size - 1) // 2
                        for ri, dr in enumerate(np.arange(-supp_half_row, supp_half_row + 1, 1)):
                            for ci, dc in enumerate(np.arange(-supp_half_col, supp_half_col + 1, 1)):
                                r = location[0] + dr
                                c = location[1] + dc
                                if 0 <= r < shape[0] and 0 <= c < shape[1]:
                                    suppress_gain[r, c] *= pow(discount, idx + 1)
                        info_half_row = (self.image_size - 1) // 2
                        info_half_col = (self.image_size - 1) // 2
                        for ri, dr in enumerate(np.arange(-info_half_row, info_half_row + 1, 1)):
                            for ci, dc in enumerate(np.arange(-info_half_col, info_half_col + 1, 1)):
                                r = location[0] + dr
                                c = location[1] + dc
                                if 0 <= r < shape[0] and 0 <= c < shape[1]:
                                    information_gain[r, c] *= pow(discount, idx + 1)
                    robot.plan = robot_path[1:]
                    self.info_weights[ridx] = norm_info_weights
                    self.suppress_weights[ridx] = norm_suppress_weights
                else:
                    distances = []
                    for (dr, dc) in self.movements:
                        if (dr, dc) == (0, 0):
                            continue
                        new_position = (robot.position[0] + dr, robot.position[1] + dc)
                        dist = np.linalg.norm(np.array(new_position) - np.array(robot.fire_center))
                        if 0 <= new_position[0] < self.dimension and 0 <= new_position[1] < self.dimension:
                            distances.append((new_position, dist))
                    next_position, _ = min(distances, key=lambda x: x[1])
                    robot.plan = [next_position]

        if self._extra_fire_active and len(self._extra_fire_assigned) == 0:
            self._extra_fire_active = False

    def update_confidence(self, robots, team_belief):
        for i in range(self.confidence.shape[0]):
            for j in range(self.confidence.shape[1]):
                for robot in robots.values():
                    dist2robot = self.get_chebyshev_dist((i, j), robot.position)
                    self.omega[i][j].append(ss.norm.pdf(dist2robot, loc=0, scale=1))

                while len(self.omega[i][j]) > 50:
                    self.omega[i][j].pop(0)

                self.confidence[i][j] = 1 - np.exp(-np.sum(self.omega[i][j]) / (ss.entropy(team_belief[(i, j)]) + 0.1))

        self.confidence = np.clip(self.confidence, 0, 1)

    def get_chebyshev_dist(self, position1, position2):
        return max(abs(position1[0] - position2[0]), abs(position1[1] - position2[1]))
