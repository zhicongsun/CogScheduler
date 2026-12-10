import os, json
import copy, re
import openai

class LLMWildfireAssistant:
    def __init__(self, use_llm=False, model_name="gpt-4o-mini", temperature=0.3, max_tokens=600,
                 api_key=None, api_base=None, debug=False,
                 prompt_profile_priority=None, prompt_profile_beta=None, prompt_dir="prompts",
                 user_payload_profile_beta=None, user_payload_ablation_config_beta=None,
                 retry_on_empty=True, max_retries=1, replay_file=None):
        self.use_llm = use_llm
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.debug = bool(debug)
        self.retry_on_empty = bool(retry_on_empty)
        self.max_retries = int(max_retries)
        self.prompt_dir = str(prompt_dir or "prompts")
        self.prompt_profile_priority = prompt_profile_priority
        self.prompt_profile_beta = prompt_profile_beta
        self.user_payload_profile_beta = (str(user_payload_profile_beta).strip() if user_payload_profile_beta is not None else None)
        self.user_payload_ablation_config_beta = (str(user_payload_ablation_config_beta).strip() if user_payload_ablation_config_beta is not None else None)
        self._system_prompt_overrides = {}
        self._user_payload_ablation_cfg_beta = None

        key = os.getenv("OPENAI_API_KEY") or api_key
        base = os.getenv("OPENAI_API_BASE") or api_base or "https://api.openai.com/v1"

        if not self.use_llm:
            raise RuntimeError("[LLM] use_llm is False; mock mode has been removed.")

        self._replay = None
        if replay_file:
            with open(replay_file, "r", encoding="utf-8") as f:
                self._replay = {k: list(v) for k, v in json.load(f).items()}
        elif not key:
            raise RuntimeError("[LLM] OPENAI_API_KEY is required; mock mode has been removed.")

        openai.api_key = key
        openai.api_base = base
        print("[LLM] model_name:", self.model_name)

        try:
            sp = self._load_system_prompt_profile(self.prompt_profile_priority)
            if sp:
                self._system_prompt_overrides["suggest_priority_locations"] = sp
        except Exception:
            pass
        try:
            sp = self._load_system_prompt_profile(self.prompt_profile_beta)
            if sp:
                self._system_prompt_overrides["suggest_extra_fire_beta"] = sp
        except Exception:
            pass

        try:
            self._user_payload_ablation_cfg_beta = self._load_user_payload_ablation_config(self.user_payload_ablation_config_beta)
        except Exception:
            self._user_payload_ablation_cfg_beta = None

    def _load_system_prompt_profile(self, profile):
        if profile is None:
            return None
        try:
            p = str(profile).strip()
        except Exception:
            return None
        if not p:
            return None

        cand_paths = []
        if (os.path.sep in p) or p.endswith(".yaml") or p.endswith(".yml") or p.endswith(".json"):
            cand_paths.append(p)
        else:
            base = os.path.join(os.getcwd(), self.prompt_dir)
            cand_paths.append(os.path.join(base, f"{p}.yaml"))
            cand_paths.append(os.path.join(base, f"{p}.yml"))
            cand_paths.append(os.path.join(base, f"{p}.json"))

        path = None
        for cp in cand_paths:
            try:
                ap = os.path.abspath(cp)
                if os.path.exists(ap):
                    path = ap
                    break
            except Exception:
                continue
        if path is None:
            try:
                self._append_terminal_log_file_only(f"[LLM WARN] prompt profile not found: {p}\n")
            except Exception:
                pass
            return None

        data = None
        try:
            if path.endswith(".json"):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                yaml_mod = __import__("yaml")
                with open(path, "r", encoding="utf-8") as f:
                    data = yaml_mod.safe_load(f)
        except Exception:
            data = None
        if not isinstance(data, dict):
            return None

        sp = data.get("system_prompt", None)
        if not isinstance(sp, str) or (not sp.strip()):
            return None
        sp = sp.strip()

        pid = data.get("id", None)
        if isinstance(pid, str) and pid.strip() and (os.path.basename(path).split(".")[0] != pid.strip()):
            try:
                self._append_terminal_log_file_only(f"[LLM WARN] prompt profile id mismatch: file={path}, id={pid}\n")
            except Exception:
                pass

        try:
            self._append_terminal_log_file_only(f"[LLM] loaded prompt profile: {path}\n")
        except Exception:
            pass
        return sp

    def _load_user_payload_ablation_config(self, config_path_or_id):
        if config_path_or_id is None:
            return None
        try:
            p = str(config_path_or_id).strip()
        except Exception:
            return None
        if not p:
            return None

        cand_paths = []
        if (os.path.sep in p) or p.endswith(".yaml") or p.endswith(".yml") or p.endswith(".json"):
            cand_paths.append(p)
        else:
            base = os.path.join(os.getcwd(), self.prompt_dir)
            cand_paths.append(os.path.join(base, f"{p}.yaml"))
            cand_paths.append(os.path.join(base, f"{p}.yml"))
            cand_paths.append(os.path.join(base, f"{p}.json"))

        path = None
        for cp in cand_paths:
            try:
                ap = os.path.abspath(cp)
                if os.path.exists(ap):
                    path = ap
                    break
            except Exception:
                continue
        if path is None:
            try:
                self._append_terminal_log_file_only(f"[LLM WARN] user-payload ablation config not found: {p}\n")
            except Exception:
                pass
            return None

        data = None
        try:
            if path.endswith(".json"):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                yaml_mod = __import__("yaml")
                with open(path, "r", encoding="utf-8") as f:
                    data = yaml_mod.safe_load(f)
        except Exception:
            data = None
        if not isinstance(data, dict):
            return None

        if not isinstance(data.get("profiles", None), dict):
            return None
        if not isinstance(data.get("defaults", None), dict):
            data["defaults"] = {}

        try:
            self._append_terminal_log_file_only(f"[LLM] loaded user-payload ablation config: {path}\n")
        except Exception:
            pass
        data["_path"] = path
        return data

    def _deep_merge_dict(self, base: dict, override: dict) -> dict:
        out = copy.deepcopy(base) if isinstance(base, dict) else {}
        if not isinstance(override, dict):
            return out
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(out.get(k, None), dict):
                out[k] = self._deep_merge_dict(out.get(k, {}), v)
            else:
                out[k] = copy.deepcopy(v)
        return out

    def _filter_dict_keys(self, d: dict, include_keys=None, drop_keys_regex=None) -> dict:
        if not isinstance(d, dict):
            return d
        out = dict(d)
        if include_keys is not None:
            try:
                keep = set(include_keys)
            except Exception:
                keep = set()
            out = {k: v for k, v in out.items() if k in keep}
        if drop_keys_regex:
            pats = []
            for pat in drop_keys_regex:
                try:
                    pats.append(re.compile(str(pat)))
                except Exception:
                    continue
            if pats:
                out = {k: v for k, v in out.items() if not any(rx.search(str(k)) for rx in pats)}
        return out

    def _apply_user_payload_profile_beta(self, payload: dict) -> dict:
        profile = self.user_payload_profile_beta
        cfg = self._user_payload_ablation_cfg_beta
        if not profile:
            return payload
        if cfg is None:
            return payload
        try:
            profs = cfg.get("profiles", {}) or {}
            defaults = cfg.get("defaults", {}) or {}
            prof_cfg = profs.get(profile, None)
            if prof_cfg is None:
                if profile != "full":
                    return payload
                prof_cfg = {}
            merged = self._deep_merge_dict(defaults, prof_cfg)
        except Exception:
            return payload

        p2 = copy.deepcopy(payload)

        top_inc = (merged.get("payload", {}) or {}).get("include_top_keys", None)
        if top_inc is not None:
            p2 = self._filter_dict_keys(p2, include_keys=top_inc)

        fs_cfg = merged.get("fire_semantics", None)
        if fs_cfg is None:
            return p2
        fs = p2.get("fire_semantics", None)
        if not isinstance(fs, dict):
            return p2

        fs_inc = fs_cfg.get("include_keys", None)
        fs = self._filter_dict_keys(fs, include_keys=fs_inc)

        if "wind" in fs and isinstance(fs.get("wind", None), dict):
            wcfg = fs_cfg.get("wind", {}) or {}
            fs["wind"] = self._filter_dict_keys(fs["wind"], include_keys=wcfg.get("include_keys", None), drop_keys_regex=wcfg.get("drop_keys_regex", None))

        if "safety_zones" in fs and isinstance(fs.get("safety_zones", None), list):
            zcfg = fs_cfg.get("safety_zones", {}) or {}
            z_inc = zcfg.get("include_keys", None)
            z_drop = zcfg.get("drop_keys_regex", None)
            new_zs = []
            for z in fs["safety_zones"]:
                if not isinstance(z, dict):
                    continue
                new_zs.append(self._filter_dict_keys(z, include_keys=z_inc, drop_keys_regex=z_drop))
            fs["safety_zones"] = new_zs

        ev_list_key = None
        if "candidate_fire_events_enriched" in fs and isinstance(fs.get("candidate_fire_events_enriched", None), list):
            ev_list_key = "candidate_fire_events_enriched"
        elif "extra_fire_events_enriched" in fs and isinstance(fs.get("extra_fire_events_enriched", None), list):
            ev_list_key = "extra_fire_events_enriched"

        if ev_list_key is not None:
            ecfg = fs_cfg.get("event", {}) or {}
            e_inc = ecfg.get("include_keys", None)
            e_drop = ecfg.get("drop_keys_regex", None)
            rel_cfg = fs_cfg.get("event_zone_relations", fs_cfg.get("critical_zones", {})) or {}
            rel_inc = rel_cfg.get("include_keys", None)
            rel_drop = rel_cfg.get("drop_keys_regex", None)

            new_events = []
            for ev in fs[ev_list_key]:
                if not isinstance(ev, dict):
                    continue
                ev2 = self._filter_dict_keys(ev, include_keys=e_inc, drop_keys_regex=e_drop)

                rel_key = "event_zone_relations" if "event_zone_relations" in ev2 else ("critical_zones" if "critical_zones" in ev2 else None)
                if rel_key and isinstance(ev2.get(rel_key, None), list):
                    rels2 = []
                    for rel in ev2[rel_key]:
                        if not isinstance(rel, dict):
                            continue
                        rel2 = self._filter_dict_keys(rel, include_keys=rel_inc, drop_keys_regex=rel_drop)
                        rels2.append(rel2)
                    ev2["event_zone_relations"] = rels2
                    if rel_key != "event_zone_relations":
                        ev2.pop(rel_key, None)

                new_events.append(ev2)

            fs["candidate_fire_events_enriched"] = new_events
            if ev_list_key != "candidate_fire_events_enriched":
                fs.pop(ev_list_key, None)

        p2["fire_semantics"] = fs
        return p2

    def _apply_user_payload_profile_priority(self, payload: dict) -> dict:
        profile = self.user_payload_profile_beta
        cfg = self._user_payload_ablation_cfg_beta
        if not profile or cfg is None:
            return payload
        try:
            profs = cfg.get("profiles", {}) or {}
            defaults = cfg.get("defaults", {}) or {}
            prof_cfg = profs.get(profile, None)
            if prof_cfg is None:
                if profile != "full":
                    return payload
                prof_cfg = {}
            merged = self._deep_merge_dict(defaults, prof_cfg)
        except Exception:
            return payload

        pl_cfg = merged.get("priority_locations", None)
        if pl_cfg is None:
            return payload

        p2 = copy.deepcopy(payload)

        top_inc = pl_cfg.get("include_top_keys", None)
        if top_inc is not None:
            p2 = self._filter_dict_keys(p2, include_keys=top_inc)

        uav_cfg = pl_cfg.get("uav_item", None)
        if uav_cfg is not None and "uav_status" in p2 and isinstance(p2.get("uav_status"), list):
            u_inc = uav_cfg.get("include_keys", None)
            u_drop = uav_cfg.get("drop_keys_regex", None)
            p2["uav_status"] = [
                self._filter_dict_keys(u, include_keys=u_inc, drop_keys_regex=u_drop)
                for u in p2["uav_status"] if isinstance(u, dict)
            ]

        return p2

    def _get_system_prompt(self, key: str, default_prompt: str) -> str:
        try:
            ov = self._system_prompt_overrides.get(str(key), None)
            if isinstance(ov, str) and ov.strip():
                return ov
        except Exception:
            pass
        return default_prompt

    def _append_terminal_log_file_only(self, text: str) -> None:
        try:
            try:
                import sys as _sys
                fh = _sys.__dict__.get("_SOSCHED_TERMINAL_FILE", None)
            except Exception:
                fh = None
            if fh is not None:
                fh.write(text)
                if not text.endswith("\n"):
                    fh.write("\n")
                try:
                    fh.flush()
                except Exception:
                    pass
                return

            path = os.getenv("SOSCHED_TERMINAL_LOG_PATH", "").strip()
            if not path:
                return
            with open(path, "a", encoding="utf-8", buffering=1) as f:
                f.write(text)
                if not text.endswith("\n"):
                    f.write("\n")
                try:
                    f.flush()
                except Exception:
                    pass
        except Exception:
            return

    def _complete(self, kind: str, system_prompt: str, user_prompt: str):
        if self._replay is not None:
            queue = self._replay.get(kind)
            if not queue:
                raise RuntimeError(f"[LLM] replay file has no more replies for {kind}")
            return queue.pop(0)
        rsp = openai.ChatCompletion.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return rsp["choices"][0]["message"]["content"]

    def _dbg_print(self, title: str, content: str, head: int = 1200) -> None:
        if not self.debug:
            return
        try:
            full = content if isinstance(content, str) else str(content)
            full = full.strip()

            block_full = f"\n[LLM DEBUG] {title}:\n{full}\n"

            lower = str(title).lower()
            if (".system_prompt" in lower) or (".user_prompt" in lower) or (".extracted_json" in lower):
                self._append_terminal_log_file_only(block_full)
                return

            if ".raw_response" in lower:
                s = full
                if len(s) > head:
                    s = s[:head] + "\n...(truncated)..."
                sep = "=" * 88
                block_console = f"\n{sep}\n[LLM DEBUG] {title}\n{sep}\n{s}\n{sep}\n"
                try:
                    from tqdm import tqdm
                    tqdm.write(block_console)
                except Exception:
                    print(block_console)
                return

            self._append_terminal_log_file_only(block_full)
            s = full
            if len(s) > head:
                s = s[:head] + "\n...(truncated)..."
            sep = "-" * 88
            block_console = f"\n{sep}\n[LLM DEBUG] {title}\n{sep}\n{s}\n{sep}\n"
            try:
                from tqdm import tqdm
                tqdm.write(block_console)
            except Exception:
                print(block_console)
        except Exception:
            return

    def _extract_json(self, text, expect_type=None):
        if not isinstance(text, str):
            return text

        t = text.strip()
        if t.startswith("```"):
            end_fence = t.find("```", 3)
            if end_fence > 3:
                t = t[3:end_fence].strip()
            else:
                t = t.strip("`").strip()
            if t.lower().startswith("json"):
                t = t[4:].strip()

        try:
            json.loads(t)
            return t
        except (json.JSONDecodeError, ValueError):
            pass

        decoder = json.JSONDecoder()

        if expect_type == "array":
            for i, ch in enumerate(t):
                if ch == '[':
                    try:
                        obj, _ = decoder.raw_decode(t, i)
                        return json.dumps(obj)
                    except (json.JSONDecodeError, ValueError):
                        continue
            for i, ch in enumerate(t):
                if ch == '{':
                    try:
                        obj, _ = decoder.raw_decode(t, i)
                        return json.dumps(obj)
                    except (json.JSONDecodeError, ValueError):
                        continue
        elif expect_type == "object":
            for i, ch in enumerate(t):
                if ch == '{':
                    try:
                        obj, _ = decoder.raw_decode(t, i)
                        return json.dumps(obj)
                    except (json.JSONDecodeError, ValueError):
                        continue
            for i, ch in enumerate(t):
                if ch == '[':
                    try:
                        obj, _ = decoder.raw_decode(t, i)
                        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                            return json.dumps(obj)
                    except (json.JSONDecodeError, ValueError):
                        continue
        else:
            for i, ch in enumerate(t):
                if ch == '{':
                    try:
                        obj, _ = decoder.raw_decode(t, i)
                        return json.dumps(obj)
                    except (json.JSONDecodeError, ValueError):
                        continue
            for i, ch in enumerate(t):
                if ch == '[':
                    try:
                        obj, _ = decoder.raw_decode(t, i)
                        return json.dumps(obj)
                    except (json.JSONDecodeError, ValueError):
                        continue

        idx_m = re.search(r'"chosen_event_index"\s*:\s*(\d+)', t)
        beta_m = re.search(r'"beta_llm"\s*:\s*([\d.]+)', t)
        if idx_m or beta_m:
            idx = int(idx_m.group(1)) if idx_m else 0
            beta = float(beta_m.group(1)) if beta_m else 0.0
            fallback = {"chosen_event_index": idx, "beta_llm": beta}
            try:
                from tqdm import tqdm
                tqdm.write(f"[LLM] _extract_json fallback: regex recovered {fallback}")
            except Exception:
                print(f"[LLM] _extract_json fallback: regex recovered {fallback}")
            return json.dumps(fallback)

        return t

    def suggest_priority_locations(self, extra_fire_center, robots, fire_stats, top_k=3):
        if not self.use_llm:
            raise RuntimeError("[LLM] cannot call suggest_priority_locations when use_llm=False")

        extra = list(map(int, extra_fire_center))
        system_prompt_default = (
            "You are a UAV mission planner assisting wildfire containment.\n"
            "Given the current extra fire center and each UAV's status (location, remaining suppressant capacity), "
            "recommend which UAVs should redeploy to this new target. Consider:\n"
            "- closer distance to the target is better;\n"
            "- UAVs with more suppressant should be prioritized;\n"
            "- spread the assignments if multiple UAVs are needed.\n"
            "You MUST output the JSON array of UAV ids as the VERY FIRST content of your response, e.g. [1, 3]. You may optionally explain after the JSON."
        )
        system_prompt = self._get_system_prompt("suggest_priority_locations", system_prompt_default)
        payload = {
            "extra_fire_center": extra,
            "fire_statistics": fire_stats,
            "uav_status": robots,
            "max_uavs": top_k,
        }
        payload = self._apply_user_payload_profile_priority(payload)
        user_prompt = json.dumps(payload, ensure_ascii=False)
        user_prompt += "\nRespond with the JSON array first, then explain if needed."
        self._dbg_print("suggest_priority_locations.system_prompt", system_prompt)
        self._dbg_print("suggest_priority_locations.user_prompt", user_prompt)

        attempts = 1 + (self.max_retries if self.retry_on_empty else 0)
        last_err = None
        for attempt in range(attempts):
            try:
                txt = self._complete("suggest_priority_locations", system_prompt, user_prompt)
                if txt is None:
                    if attempt < attempts - 1:
                        self._dbg_print("suggest_priority_locations.retry",
                                        f"empty content, retrying ({attempt+1}/{attempts-1})")
                        continue
                    raise RuntimeError("[LLM] model returned empty content (None)")
                txt = txt.strip()
                self._dbg_print("suggest_priority_locations.raw_response", txt)
                extracted = self._extract_json(txt, expect_type="array")
                self._dbg_print("suggest_priority_locations.extracted_json", extracted)
                robot_ids = json.loads(extracted)
                return [int(r) for r in robot_ids]
            except Exception as e:
                last_err = e
                if attempt < attempts - 1:
                    self._dbg_print("suggest_priority_locations.retry",
                                    f"{repr(e)}, retrying ({attempt+1}/{attempts-1})")
                    continue
                raise RuntimeError(f"[LLM] suggest_priority_locations parse failed: {repr(last_err)}")

    def suggest_extra_fire_beta(self, extra_fire_events=None, robots=None, fire_semantics=None, long_term_memory=None, beta_max=1.0):
        if not self.use_llm:
            raise RuntimeError("[LLM] use_llm=False; cannot call suggest_extra_fire_beta")

        fire_semantics = fire_semantics or {}
        robots = robots or []

        if not isinstance(fire_semantics, dict):
            raise TypeError("fire_semantics must be a dict")
        if "candidate_fire_events_enriched" not in fire_semantics:
            if "extra_fire_events_enriched" in fire_semantics:
                fire_semantics = dict(fire_semantics)
                fire_semantics["candidate_fire_events_enriched"] = fire_semantics.pop("extra_fire_events_enriched")
            else:
                if extra_fire_events is None:
                    raise ValueError("fire_semantics.candidate_fire_events_enriched is missing and extra_fire_events is None")
                fire_semantics = dict(fire_semantics)
                fire_semantics["candidate_fire_events_enriched"] = extra_fire_events
        else:
            if "extra_fire_events_enriched" in fire_semantics:
                fire_semantics = dict(fire_semantics)
                fire_semantics.pop("extra_fire_events_enriched", None)

        system_prompt_default = (
            "You are a wildfire risk analyst and UAV mission planner.\n"
            "Task: Given multiple newly-ignited fire events, UAV status, and scene semantics, select the MOST urgent "
            "event and output a semantic priority multiplier beta_llm.\n"
            "\n"
            "How beta_llm is used:\n"
            "- The scheduler builds a spatial weight around the chosen event and scales it by (1 + beta_llm).\n"
            "- When llm_beta_blend_mode is multiplicative, base scores are multiplied by (1 + weight).\n"
            "- When llm_beta_blend_mode is additive, the weight is added to the base scores.\n"
            f"- beta_llm must be a NUMBER in [0, {float(beta_max)}]. Larger = more urgent.\n"
            "\n"
            "chosen_event_index MUST be a 0-based index into fire_semantics.candidate_fire_events_enriched.\n"
            "\n"
            "CRITICAL OUTPUT RULE: You MUST output the JSON object as the VERY FIRST content of your response.\n"
            "You may optionally explain your reasoning AFTER the JSON.\n"
            "\n"
            "Output format:\n"
            "{\n"
            "  \"chosen_event_index\": <int>,\n"
            "  \"beta_llm\": <float>,\n"
            "  \"event_scores\": [{\"index\": <int>, \"risk\": <float>, \"top_reasons\": [<str>, ...]}, ...],\n"
            "  \"risk_factors\": [<str>, ...],\n"
            "  \"confidence\": <float>\n"
            "}\n"
        )
        system_prompt = self._get_system_prompt("suggest_extra_fire_beta", system_prompt_default)

        payload = {
            "uav_status": robots,
            "fire_semantics": fire_semantics,
            "long_term_memory": long_term_memory,
            "beta_max": float(beta_max),
        }
        payload = self._apply_user_payload_profile_beta(payload)
        user_prompt = json.dumps(payload, ensure_ascii=False)
        user_prompt += "\nRespond with the JSON object first, then explain if needed."
        self._dbg_print("suggest_extra_fire_beta.system_prompt", system_prompt)
        self._dbg_print("suggest_extra_fire_beta.user_prompt", user_prompt)

        attempts = 1 + (self.max_retries if self.retry_on_empty else 0)
        last_err = None
        for attempt in range(attempts):
            try:
                txt = self._complete("suggest_extra_fire_beta", system_prompt, user_prompt)
                if txt is None:
                    if attempt < attempts - 1:
                        self._dbg_print("suggest_extra_fire_beta.retry",
                                        f"empty content, retrying ({attempt+1}/{attempts-1})")
                        continue
                    raise RuntimeError("[LLM] model returned empty content (None)")
                txt = txt.strip()
                self._dbg_print("suggest_extra_fire_beta.raw_response", txt)
                obj_txt = self._extract_json(txt, expect_type="object")
                self._dbg_print("suggest_extra_fire_beta.extracted_json", obj_txt)
                obj = json.loads(obj_txt)
                if isinstance(obj, list):
                    obj = obj[0] if obj else {}

                idx = int(obj.get("chosen_event_index", 0))
                beta = float(obj.get("beta_llm", 0.0))
                if beta < 0:
                    beta = 0.0
                if beta > float(beta_max):
                    beta = float(beta_max)
                return {"chosen_event_index": idx, "beta_llm": beta}
            except Exception as e:
                last_err = e
                if attempt < attempts - 1:
                    self._dbg_print("suggest_extra_fire_beta.retry",
                                    f"{repr(e)}, retrying ({attempt+1}/{attempts-1})")
                    continue
                raise RuntimeError(f"[LLM] suggest_extra_fire_beta failed: {repr(last_err)}")
