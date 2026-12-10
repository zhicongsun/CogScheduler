<div align="center">

<h1>CogScheduler</h1>

<h3>Agentic LLM-in-the-Loop Multi-UAV Scheduling for Critical Infrastructure Protection in Wildfires</h3>

<b>IEEE Transactions on Automation Science and Engineering (T-ASE), 2026</b>

<a href="https://zhicongsun.github.io/">Zhicong Sun</a><sup>1,2</sup> &nbsp;·&nbsp; <a href="https://github.com/zhicongsun/CogScheduler">Jacqueline T. Y. Lo</a><sup>1*</sup> &nbsp;·&nbsp; <a href="https://github.com/zhicongsun/CogScheduler">Jinxing Hu</a><sup>3*</sup><br>
<sup>1</sup>The Hong Kong Polytechnic University &nbsp;·&nbsp; <sup>2</sup>DISC Lab, Nanyang Technological University &nbsp;·&nbsp; <sup>3</sup>Shenzhen Institutes of Advanced Technology, CAS

<p><a href="https://zhicongsun.github.io/cogscheduler"><b>Project Page</b></a> &nbsp;·&nbsp; <a href="https://zhicongsun.github.io/projects/cogscheduler/paper.pdf"><b>Paper</b></a> &nbsp;·&nbsp; <b>Python 3.10+</b> &nbsp;·&nbsp; <a href="LICENSE"><b>MIT License</b></a></p>

</div>

**CogScheduler** is a neuro-symbolic scheduling framework for multi-UAV wildfire suppression at the wildland–urban interface (WUI). Upon cognitive triggers, a Cognitive Commander UAV runs a closed-loop **Perceive–Think–Act–Reflect** cycle that encodes emergent wildfire and infrastructure relations into a **Semantic-Topo-Metric Representation (STMR)** and converts LLM reasoning into **bounded utility modulation** over a mathematical scheduler rather than direct motion commands. This repository contains the WUI wildfire simulator, the scheduling strategies, the 3D visualizer, and recorded LLM replies for deterministic reproduction of the paper's tables.

<div align="center">
  <img src="assets/overview.png" alt="" width="100%">
  <p><sub><b>Framework overview.</b> The Cognitive Commander UAV (CC-UAV) runs an event-triggered Perceive–Think–Act–Reflect loop over tactical UAVs in the WUI environment. See the <a href="https://zhicongsun.github.io/cogscheduler">Project Page</a> for an interactive video walkthrough.</sub></p>
</div>

## Repository Structure

```text
.
├── main.py                  # Simulation entry point and metric aggregation
├── experiments/             # CLI parser, scenario builder, evaluator, and logger
├── models/                  # Bayesian belief filter for fire state estimation
├── objectives/              # Information entropy and suppression-gain objectives
├── prompts/                 # System prompt, LTM, and payload profile YAMLs
├── replay/                  # Recorded LLM replies for deterministic table reproduction
├── robots/                  # UAV state and kinematics wrapper
├── sensors/                 # Camera observation and extinguisher suppression models
├── simulations/configs/     # Scenario YAML configs and API key template
├── simulators/              # Lattice/urban wildfire cellular automata with wind
├── strategies/              # ConfEntropy cognitive scheduler and LLM assistant
├── teams/                   # Multi-UAV sensing, perception, and navigation loop
└── visualization/           # Offscreen 3D renderer and GIF/PDF exporter
```

## 1. Install

Python 3.10 or newer with `tkinter` (tested with 3.11).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All commands below are run from the repository root.

## 2. Run

### 2.1 Set the LLM API key

The default configuration calls an LLM (any OpenAI-compatible endpoint). Put the key in a git-ignored file:

```bash
cp simulations/configs/llm_api_configs.example.yaml simulations/configs/llm_api_configs.yaml
```

Edit `simulations/configs/llm_api_configs.yaml`:

```yaml
llm_api_key: "sk-..."
llm_api_base: "https://api.openai.com/v1"
```

The environment variables `OPENAI_API_KEY` and `OPENAI_API_BASE` take precedence over this file. The model is set by `llm_model` in the configuration (default `openai/gpt-4`).

### 2.2 Start a run

```bash
python main.py
```

This reads `simulations/configs/default_run.yaml`: 14 UAVs, a safety zone, an emergent second fire and wind, with the LLM cognitive layer on, at the fast fire spread speed (`update_interval: 3`). It renders in 3D offscreen (no window opens) and writes GIFs into the results folder. A run takes a few minutes plus the LLM latency.

Useful variants:

```bash
python main.py --expert_llm false                              # no LLM, no API key needed
python main.py --visualize False                               # fastest: no rendering, no GIFs, metrics only
python main.py --seed 12 --num_robot 10 --update_interval 5    # change scenario parameters
python main.py --help                                          # all options
```

Any value in the YAML file can be overridden on the command line with `--name value`. To use another configuration file, copy `default_run.yaml` and pass `--config path/to/file.yaml`. `--update_interval` sets the fire spread speed (smaller is faster).

> [!NOTE]
> The 3D renderer is the only renderer and the one that writes the GIFs. `--visualize False` turns rendering and GIF writing off. The renderer draws offscreen but still creates a hidden Tk window to read the screen size, so rendering needs a display; on a headless server, use `--visualize False`.

Reference output of `python main.py` (one run, seed 11, `openai/gpt-4`, temperature 0.1):

```text
FER: 44.400
FCR: 0.086
  CFCR: 0.554
  CFER: 0.926
```

LLM replies change with the model version and with sampling randomness, so a live run can differ from this one and from the numbers in the paper's Table II.

## 3. Results

Every run creates its own folder:

```text
results/<run_tag>/<timestamp>/
  metrics.json, metrics.csv   final metrics and the settings of the run
  terminal.txt                full console output, including the launch command
```

With GIF saving on (the default), the folder also holds the GIFs (`env3d.gif`, `belief.gif`, `fcr.gif`, `fer.gif`, ...), `cmd.txt`, `config_used.yaml`, and `args_used.json` / `args_used.yaml`. `results/summary.csv` gets one new row per run.

> [!WARNING]
> The `args_used.json` and `args_used.yaml` snapshots contain your `llm_api_key`: remove it before sharing a `results/` folder.

Main metrics:

| Metric | Scope | Direction | Description |
| :--- | :--- | :---: | :--- |
| `FCR` | Global | ↑ Higher is better | Average fraction of burning cells inside at least one UAV's sensing footprint over the run. |
| `FER` | Global | ↓ Lower is better | Relative increase of non-healthy cells (burning or burnt) from start to end. |
| `CFCR` | Safety zones | ↑ Higher is better | Fire Coverage Ratio restricted to the safety zones. |
| `CFER` | Safety zones | ↓ Lower is better | Net increase of non-healthy cells in a safety zone divided by the zone's size. |

## 4. Replay recorded LLM replies

`--llm_replay_file replay/<name>.json` reads the LLM replies recorded in a run from the file instead of calling the API, so no API key is needed. Everything else is unchanged. Every command below uses:

```bash
OPT="--visualize False"
```

Each replay file belongs to one configuration and one set of options, as listed below. Runs without an LLM are listed too; they need no replay file.

### 4.1 Table II — Fire Spread Speeds (`default_run.yaml`)

```bash
python main.py --llm_replay_file replay/t2_fast.json $OPT --update_interval 3
python main.py --llm_replay_file replay/t2_mod.json  $OPT --update_interval 5
python main.py --llm_replay_file replay/t2_slow.json $OPT --update_interval 7

for u in 3 5 7; do
  python main.py --expert_llm false $OPT --update_interval $u
  python main.py --expert_llm false --zone_urgency_enable false $OPT --update_interval $u
done
```

The loop reproduces **SOS+ZoneUrg** and **SOScheduler**.

### 4.2 Table IV — Payload and STMR Ablation (`payload_ablation.yaml`)

```bash
for r in full wo_wind wo_zone wo_uav wo_domain wo_sem wo_topo wo_metric; do
  python main.py --config simulations/configs/payload_ablation.yaml --llm_replay_file replay/t4_$r.json $OPT
done
python main.py --config simulations/configs/payload_ablation.yaml --expert_llm false $OPT
```

| Replay / Variant | Paper Row | Description |
| :--- | :--- | :--- |
| `full` | Full (Ours) | Full payload with STMR and domain context |
| `wo_wind` | w/o Wind | Ablate wind topology |
| `wo_zone` | w/o Zone | Ablate safety-zone context |
| `wo_uav` | w/o UAV | Ablate UAV status |
| `wo_domain` | w/o Domain | Ablate domain knowledge |
| `wo_sem` | w/o Semantic | Ablate STMR semantic labels |
| `wo_topo` | w/o Topological | Ablate STMR topological relations |
| `wo_metric` | w/o Metric | Ablate STMR metric fields |
| `--expert_llm false` | w/o LLM | Cognitive LLM layer disabled |

### 4.3 Table V — Agent Architecture Ablation (`default_run.yaml`, moderate spread)

```bash
python main.py --llm_replay_file replay/t2_mod.json $OPT --update_interval 5                                                                         # Full
python main.py --zone_urgency_enable false --llm_replay_file replay/t5_wo_perceive.json $OPT --update_interval 5                                     # w/o Perceive
python main.py --expert_llm false $OPT --update_interval 5                                                                                           # w/o Think
python main.py --llm_beta_enable false --llm_assign_ratio 0 --llm_replay_file replay/t5_wo_act.json $OPT --update_interval 5                         # w/o Act
python main.py --llm_trigger_mode fixed --llm_stm_enable false --llm_feedback_enable false --llm_replay_file replay/t5_wo_reflect.json $OPT --update_interval 5  # w/o Reflect
```

### 4.4 Table VI — Multiplicative vs. Additive Modulation (`bound_invert.yaml`, seeds 11–20)

```bash
for s in 11 12 13 14 15 16 17 18 19 20; do
  for m in multiplicative additive; do
    python main.py --config simulations/configs/bound_invert.yaml --llm_beta_blend_mode $m --seed $s --llm_replay_file replay/t6_${m}_seed$s.json $OPT
  done
done
```

Each run prints `FER`, `FCR`, `CFCR` and `CFER` at its end. A replay file holds the replies of one recorded run, and the metrics it prints are those of that run.

## 5. License and citation

This repository is released under the MIT License, see [LICENSE](LICENSE).

The paper has been accepted by *IEEE Transactions on Automation Science and Engineering* (T-ASE). The author-accepted manuscript is available [here (PDF)](https://zhicongsun.github.io/projects/cogscheduler/paper.pdf), and an interactive video walkthrough is available on the [Project Page](https://zhicongsun.github.io/cogscheduler). If you use this code, please cite:

```bibtex
@article{sun2026cogscheduler,
  author={Sun, Zhicong and Lo, Jacqueline T. Y. and Hu, Jinxing},
  title={CogScheduler: Agentic LLM-in-the-Loop Multi-UAV Scheduling for Critical Infrastructure Protection in Wildfires},
  journal={IEEE Transactions on Automation Science and Engineering},
  year={2026},
  note={Accepted}}
```

The simulator, the UAV and team models, and the scheduling backbone are derived from [SOScheduler](https://github.com/Goolo2/SOScheduler).
