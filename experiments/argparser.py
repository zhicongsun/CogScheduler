import configargparse
import yaml
import os


def str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("true", "1", "yes", "y")

def optional_str2bool(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    try:
        s = str(v).strip().lower()
    except Exception:
        return None
    if s in ("", "none", "null", "auto"):
        return None
    return bool(str2bool(s))

def parse_arguments(verbose=False):
    parser = configargparse.ArgParser(
        config_file_parser_class=configargparse.YAMLConfigFileParser
    )
    parser.add_argument("--config",
                        required=False,
                        is_config_file=True,
                        default='./simulations/configs/default_run.yaml',
                        help="Configuration file path.")
    parser.add_argument("--strategy",
                        type=str,
                        default="MSCIDC",
                        help="Sampling strategy.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--verbose",
                        type=str2bool,
                        default=False,
                        help="Printing details.")
    parser.add_argument("--env",
                        type=int,
                        default=1,
                        help="Simulator selection, 1=grid, 2=cell.")
    parser.add_argument("--dimension",
                        type=int,
                        default=25,
                        help="Environment dimension.")
    parser.add_argument("--ros_cv",
                        type=float,
                        default=0.5,
                        help="Rate of Spread.")
    parser.add_argument("--fire_size",
                        type=int,
                        default=4,
                        help="Initial fire area dimension.")
    parser.add_argument("--fire_num",
                        type=int,
                        default=1,
                        help="Initial fire number.")
    parser.add_argument("--windx",
                        type=float,
                        default=0.5,
                        help="Wind magnitude in x-aixs direction.")
    parser.add_argument("--windy",
                        type=float,
                        default=0.5,
                        help="Wind magnitude in y-aixs direction.")
    parser.add_argument("--wind_speed",
                        type=float,
                        default=None,
                        help="Wind speed magnitude (used with wind_dir_deg).")
    parser.add_argument("--wind_dir_deg",
                        type=float,
                        default=None,
                        help="Wind direction in degrees: 0=+x(col+), 90=+y(row+). Used with wind_speed.")
    parser.add_argument("--wind_enable",
                        type=str2bool,
                        default=False,
                        help="Whether or not enable wind.")
    parser.add_argument("--wind_k",
                        type=float,
                        default=0.6,
                        help="Wind influence strength. If wind_speed is provided, effective strength = wind_k * wind_speed.")
    parser.add_argument("--update_interval",
                        type=int,
                        default=2,
                        help="Simulation update interval.")
    parser.add_argument("--update_minutes",
                        type=int,
                        default=4,
                        help="minutes per update")
    parser.add_argument("--total_iterations",
                        type=int,
                        default=100,
                        help="Simulation time limits in seconds.")
    parser.add_argument("--alpha",
                        type=float,
                        default=0.2763,
                        help="Fire model parameter.")
    parser.add_argument("--beta",
                        type=float,
                        default=0.90483,
                        help="Fire model parameter.")
    parser.add_argument("--delta_beta",
                        type=float,
                        default=0.15/0.2763,
                        help="Fire suppression ability.")
    parser.add_argument("--num_robot",
                        type=int,
                        default=1,
                        help="Number of robots.")
    parser.add_argument("--horizon",
                        type=int,
                        default=8,
                        help="Planning horizon of robot.")
    parser.add_argument("--communication",
                        type=int,
                        default=1,
                        help="Communication interval.")
    parser.add_argument("--image_size",
                        type=int,
                        default=3,
                        help="Field of view of camera.")
    parser.add_argument("--suppress_size",
                        type=int,
                        default=3,
                        help="Field of view of fire extinguisher.")
    parser.add_argument("--uncertainty",
                        type=str2bool,
                        default=True,
                        help="Whether or not observe the true state.")
    parser.add_argument("--suppress",
                        action='store_true',
                        help="Whether or not suppress the fire.")
    parser.add_argument("--control_rate",
                        type=float,
                        default=10.0,
                        help="Control update rate.")
    parser.add_argument("--sensing_rate",
                        type=float,
                        default=10.0,
                        help="Sensing data update rate.")
    parser.add_argument("--measure_correct",
                        type=float,
                        default=0.95,
                        help="Probability of correct measurement for camera observation model.")
    parser.add_argument("--threshold",
                        type=float,
                        default=1e-100,
                        help="The minimum non-zero probability for belief update.")
    parser.add_argument("--weight",
                        type=float,
                        default=0.1,
                        help="The weight coefficient for mix strategy.")
    parser.add_argument("--capacity",
                        type=int,
                        default=16,
                        help="Fire suppress capacity for each robot.")
    parser.add_argument("--filter_alpha",
                        type=float,
                        default=0.2763,
                        help="Fire model parameter for filter.")
    parser.add_argument("--filter_beta",
                        type=float,
                        default=0.90483,
                        help="Fire model parameter for filter.")
    parser.add_argument('--movements', type=list, default=[(-1, -1), (-1, 0), (-1, 1), (0, -1),
                        (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)], required=False, help='Movements choice.')
    parser.add_argument("--run_dir_prefix",
                        type=str,
                        default=None,
                        help="If set, use this path as the run directory instead of the default results folder.")
    parser.add_argument("--save_dir",
                        type=str,
                        default="./simulations/output/confentropy/",
                        help="Directory for logs.")
    parser.add_argument("--visualize",
                        type=str2bool,
                        default=True,
                        help="Whether to enable visualization")
    parser.add_argument("--show_visualization",
                        type=str2bool,
                        default=True,
                        help="Whether to show visualization windows. If False, still renders offscreen for saving GIFs.")

    parser.add_argument("--visualization_mode",
                    type=str,
                    default="3d",
                    choices=["3d"],
                    help="Visualization mode (only 3d is available).")
    parser.add_argument("--save_animation",
                        type=str2bool,
                        default=False,
                        help="Whether to save the animation")
    parser.add_argument("--animation_filename",
                        type=str,
                        default="wildfire_simulation.gif",
                        help="Animation file name")

    parser.add_argument("--export_figures_pdf",
                        type=str2bool,
                        default=False,
                        help="Export paper-quality figures (PDF) for each step into run_dir/figures/...")
    parser.add_argument("--export_figures_pdf_dir",
                        type=str,
                        default=None,
                        help="Optional export root dir. If relative, it will be placed under run_dir. Default: <run_dir>/figures")
    parser.add_argument("--export_figures_pdf_interval",
                        type=int,
                        default=1,
                        help="Export every N steps. 1=every step.")
    parser.add_argument("--export_figures_pdf_steps",
                        nargs="*",
                        type=int,
                        default=None,
                        help="Optional explicit step indices to export (e.g. 0 2 19). If set, overrides interval.")
    parser.add_argument("--export_figures_pdf_dpi",
                        type=int,
                        default=300,
                        help="DPI for rasterized artists inside PDF (e.g. imshow heatmaps).")
    parser.add_argument("--export_figures_pdf_pad_inches",
                        type=float,
                        default=0.08,
                        help="Padding (in inches) added around exported PDFs to avoid tight bbox truncation.")

    parser.add_argument("--llm_model", type=str, default="gpt-4", help="LLM model name")
    parser.add_argument("--llm_temperature", type=float, default=0.3, help="LLM sampling temperature")
    parser.add_argument("--llm_max_tokens", type=int, default=800, help="LLM max tokens")
    parser.add_argument("--llm_api_key", type=str, default=None, help="LLM API key (can also be set in the config file)")
    parser.add_argument("--llm_api_base", type=str, default=None, help="LLM API base URL (can also be set in the config file)")
    parser.add_argument("--llm_debug", type=str2bool, default=False, help="Print LLM inputs/outputs for debugging")
    parser.add_argument("--llm_replay_file", type=str, default=None,
                        help="JSON file of recorded LLM replies; if set, no API call is made and the replies are used in order.")
    parser.add_argument("--llm_retry_on_empty", type=str2bool, default=True,
                        help="Retry LLM API call when model returns empty content (None). Default True.")
    parser.add_argument("--llm_max_retries", type=int, default=1,
                        help="Max number of retries per LLM call when retry_on_empty is True. Default 1.")
    parser.add_argument("--llm_prompt_profile_priority",
                        type=str,
                        default=None,
                        help="System prompt profile id/path for suggest_priority_locations (e.g. suggest_priority_locations_default).")
    parser.add_argument("--llm_prompt_profile_beta",
                        type=str,
                        default=None,
                        help="System prompt profile id/path for suggest_extra_fire_beta (e.g. suggest_extra_fire_beta_default).")
    parser.add_argument("--llm_ltm_profile_beta",
                        type=str,
                        default=None,
                        help="Long-term memory (LTM) profile id/path for suggest_extra_fire_beta. Loaded as YAML/JSON and passed as a top-level payload field.")
    parser.add_argument("--llm_user_payload_profile_beta",
                        type=str,
                        default=None,
                        help="User-payload profile id for suggest_extra_fire_beta (for example, full).")
    parser.add_argument("--llm_user_payload_ablation_config_beta",
                        type=str,
                        default="prompts/user_prompt_ablation_beta.yaml",
                        help="YAML/JSON path or id for user-payload ablation config (default: prompts/user_prompt_ablation_beta.yaml).")

    parser.add_argument("--extra_fire_enable", type=str2bool, default=False,
                        help="Whether to add new fire points during the run")
    parser.add_argument(
        "--extra_fire_event",
        action="append",
        default=[],
        help='Extra fire event as JSON string, e.g. \'{"step":10,"center":[40,40],"size":3}\' (can be repeated).'
    )
    parser.add_argument("--gif_results_save",
                        type=str2bool,
                        default=True,
                        help="Whether to export GIF results at the end of the simulation")
    parser.add_argument("--expert_llm",
                        type=str2bool,
                        default=False,
                        help="Whether to use the expert LLM to assign UAVs to emergent fires")
    parser.add_argument("--expert_llm_trigger",
                        type=int,
                        default=15,
                        help="Call the expert LLM only after the simulation step exceeds this value; 0 means always available")

    parser.add_argument("--expert_extra_fire_event_step",
                        type=int,
                        default=-1,
                        help="If >=0, expert LLM will respond to the extra_fire_event whose step equals this value.")
    parser.add_argument("--expert_extra_fire_event_index",
                        type=int,
                        default=-1,
                        help="If >=0 and step is not set, expert LLM will respond to extra_fire_event at this index (0-based) in args.extra_fire_event list.")

    parser.add_argument("--llm_beta_enable",
                        type=str2bool,
                        default=False,
                        help="Enable LLM semantic risk multiplier beta_llm for prioritizing extra fires.")
    parser.add_argument("--llm_beta_max",
                        type=float,
                        default=1.0,
                        help="Upper bound for beta_llm suggested by LLM (beta_llm in [0, llm_beta_max]).")
    parser.add_argument("--llm_beta_sigma",
                        type=float,
                        default=2.0,
                        help="Gaussian sigma for extra-fire utility blob U_extra around extra_fire_center.")
    parser.add_argument("--llm_beta_gamma",
                        type=float,
                        default=0.5,
                        help="Base weight for U_extra before applying (1+beta_llm) multiplier.")
    parser.add_argument("--llm_beta_score_mode",
                        type=str,
                        default="arrival_only",
                        choices=["arrival_only", "global_beta", "sustained_assign"],
                        help="Beta scoring mode: "
                             "arrival_only = beta applied only at UAV arrival step (default); "
                             "global_beta = beta blob added to ALL UAVs every step; "
                             "sustained_assign = assigned UAVs keep beta until fire suppressed.")
    parser.add_argument("--llm_beta_blend_mode",
                        type=str,
                        default="additive",
                        choices=["additive", "multiplicative"],
                        help="How the beta weight is combined with base scores: "
                             "additive = scores + weight; "
                             "multiplicative = scores * (1 + weight).")
    parser.add_argument("--llm_beta_dynamic_center",
                        type=lambda x: str(x).lower() in ("true", "1", "yes"),
                        default=False,
                        help="Shift the beta weight to the fire-front cell closest to a safety zone. "
                             "If false, keep the reported event center.")
    parser.add_argument("--llm_nav_by_scores",
                        type=lambda x: str(x).lower() in ("true", "1", "yes"),
                        default=False,
                        help="LLM-assigned UAVs plan with the score field from the start. "
                             "If false, they fly directly toward the extra-fire center.")

    parser.add_argument("--zone_urgency_enable",
                        type=str2bool,
                        default=False,
                        help="Enable safety-zone-aware scoring: multiply scores by a zone urgency map so UAVs prioritize fire near safety zones.")
    parser.add_argument("--zone_urgency_sigma",
                        type=float,
                        default=4.0,
                        help="Gaussian sigma controlling how far the zone urgency influence extends beyond zone boundaries (in grid cells).")
    parser.add_argument("--zone_urgency_base_weight",
                        type=float,
                        default=2.0,
                        help="Peak urgency weight added inside safety zones. Final map = 1 + base_weight * zone_weight * gaussian_blob.")
    parser.add_argument("--zone_urgency_fire_gate",
                        type=lambda x: str(x).lower() in ("true", "1", "yes"),
                        default=False,
                        help="Apply zone urgency only where a fire front is present.")
    parser.add_argument("--llm_assign_ratio",
                        type=float,
                        default=0.4,
                        help="Fraction of total UAVs that LLM can assign to extra fire. "
                             "top_k = min(10, int(ratio * num_robot)). Default 0.4.")
    parser.add_argument("--llm_assign_timeout_steps",
                        type=int,
                        default=0,
                        help="Release LLM-assigned UAVs after this many planning steps if they have not reached the extra-fire center. 0 disables the limit.")

    parser.add_argument("--llm_trigger_mode",
                        type=str,
                        default="fixed",
                        choices=["fixed", "smart"],
                        help="fixed = call the LLM once at the configured step; smart = event-driven calls with a cooldown.")
    parser.add_argument("--llm_trigger_min_step",
                        type=int, default=10,
                        help="Smart mode: earliest simulation step at which LLM can trigger.")
    parser.add_argument("--llm_trigger_cooldown",
                        type=int, default=15,
                        help="Smart mode: minimum steps between consecutive LLM triggers.")
    parser.add_argument("--llm_trigger_max_calls",
                        type=int, default=3,
                        help="Smart mode: max LLM calls per simulation. 0 = unlimited.")
    parser.add_argument("--llm_trigger_on_new_fire",
                        type=lambda x: str(x).lower() in ("true", "1", "yes"),
                        default=True,
                        help="Smart mode: trigger when new extra fire candidate appears.")
    parser.add_argument("--llm_trigger_zone_threat_dist",
                        type=int, default=8,
                        help="Smart mode: trigger when fire front is within N cells of safety zone. 0 = disabled.")
    parser.add_argument("--llm_trigger_on_release",
                        type=lambda x: str(x).lower() in ("true", "1", "yes"),
                        default=True,
                        help="Smart mode: re-trigger after all assigned UAVs are released.")

    parser.add_argument("--llm_stm_enable",
                        type=lambda x: str(x).lower() in ("true", "1", "yes"),
                        default=False,
                        help="Include recent decision outcomes in later LLM calls.")
    parser.add_argument("--llm_feedback_enable",
                        type=lambda x: str(x).lower() in ("true", "1", "yes"),
                        default=False,
                        help="Include the current safety-zone status in the LLM call.")

    parser.add_argument("--initial_fire_center",
                        nargs=2, type=int, default=None, metavar=("ROW", "COL"),
                        help="Initial fire center as ROW COL. If omitted, use the grid center.")

    parser.add_argument("--uav_init_offset",
                        nargs=2, type=int, default=None, metavar=("ROW", "COL"),
                        help="Shift the UAV initial position grid by [ROW, COL]. "
                             "Default None = start at top-left corner (0,0). "
                             "E.g. --uav_init_offset 10 10 starts UAVs near (10,10).")

    parser.add_argument(
        "--safety_zone_enable",
        type=optional_str2bool,
        default=None,
        help="Tri-state enable for safety_zones: true/false/null(auto). If false, safety_zones will be ignored everywhere.",
    )
    parser.add_argument(
        "--safety_zones",
        nargs="*",
        default=None,
        type=(lambda v: v),
        help="YAML-only list of safety zones, each with {name, weight, min_row_col:[r,c], max_row_col:[r,c], ...}.",
    )
    args = parser.parse_args()

    try:
        setattr(args, "safety_zones_raw", getattr(args, "safety_zones", None))
        setattr(args, "safety_zones_effective", None)
        setattr(args, "safety_zone_enable_effective", None)
    except Exception:
        pass

    def _is_missing(v):
        if v is None:
            return True
        try:
            s = str(v).strip()
        except Exception:
            return True
        return (s == "") or (s.lower() == "null") or (s.lower() == "none")

    try:
        if _is_missing(getattr(args, "llm_api_key", None)) or _is_missing(getattr(args, "llm_api_base", None)):
            secret_path = os.path.abspath(os.path.join(os.getcwd(), "simulations", "configs", "llm_api_configs.yaml"))
            if os.path.exists(secret_path):
                with open(secret_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                if isinstance(data, dict):
                    if _is_missing(getattr(args, "llm_api_key", None)):
                        k = data.get("llm_api_key", None)
                        if not _is_missing(k):
                            setattr(args, "llm_api_key", str(k).strip())
                    if _is_missing(getattr(args, "llm_api_base", None)):
                        b = data.get("llm_api_base", None)
                        if not _is_missing(b):
                            setattr(args, "llm_api_base", str(b).strip())
    except Exception:
        pass

    if args.verbose:
        print(parser.format_values())

    args.save_name = f'SEED_{args.seed}_E{args.env}_D{args.dimension}_FS{args.fire_size}_FN{args.fire_num}_UI{args.update_interval}_UM{args.update_minutes}_I{args.image_size}_S{args.suppress_size}_N{args.num_robot}_C{args.capacity}_A{args.alpha:.2f}'
        
    return args
