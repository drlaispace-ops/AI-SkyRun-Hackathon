# AI SkyRun — organizer kit

Grid-world RL hackathon kit: seeded forest MDP, A* oracle, reference tabular
Q-learning with potential-based shaping, an APF baseline, a `V(s)` visualiser, a
scoring harness on hidden seeds, and a student scaffold.

Pure Python + NumPy + Matplotlib. The core is **tabular** — no neural nets, no GPU.
A 3000-episode training run takes ~0.2 s; the full test suite ~11 s.

## Tiers

Each tier is self-contained (code, tests, reports, `CONCEPT.md`):

| Folder | Track | Stack |
|---|---|---|
| [`tier_d/`](tier_d/) | the base **2D** competition kit described below: grid MDP, A* oracle, tabular Q-learning, APF foil, scoring, scaffold | main venv |
| [`tier_a/`](tier_a/) | research: 6DOF attitude control along a reference path — ends in the measured fixed-thrust physics veto | main venv (+optional torch) |
| [`tier_b/`](tier_b/) | research: CTBR pirouette in gym-pybullet-drones, PPO vs SAC | conda env `drones` |

---

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Verify: `python -c "import numpy, matplotlib; print('ok')"`

## Run

### Core

```bash
pytest                                        # 125 tests
pytest tier_d/tests/test_invariants.py -v            # the six invariants alone

python -m tier_d.scoring.precompute                  # L* + feasibility cache (offline)
python -m tier_d.scoring.harness                     # leaderboard on HIDDEN seeds
python -m tier_d.scoring.harness --public            # self-check on PUBLIC seeds
python -m tier_d.agent.qlearning --seed 0 --trees 16 --episodes 3000
```

### Visualisation & demos

```bash
python -m tier_d.viz.report                          # all figures + GIFs -> tier_d/reports/
python -m tier_d.viz.report --fast                   # skip the animations
python -m tier_d.viz.training_film --seed 0          # mp4 + gif, one frame per 10 episodes
python -m tier_d.viz.export_runs                     # train 10 maps -> tier_d/reports/runs.json
python -m tier_d.viz.build_lab                       # -> tier_d/reports/lab.html (interactive)
```

### Experiments (wind & ablations)

```bash
python tier_d/experiments/compare_wind.py --seed 0  # deterministic vs 5% wind gusts
python tier_d/experiments/compare_wind.py --seed 0 --wind-prob 0.10
```

`training_film` needs `ffmpeg` for the MP4; pass `--no-gif` to skip the slow GIF.
`build_lab` inflates its data in-browser with `DecompressionStream`, so it needs a
2023-or-later browser.

Open `tier_d/viz/field_scanner.html` in a browser for the Tier 0 APF demo. Its forest is
bit-identical to Python's (`tier_d/tests/test_js_parity.py` enforces it; needs `node`).

## Layout

| Path | What |
|---|---|
| `tier_d/env/` | `constants.py` (all geometry), `forest.py` (mulberry32), `occupancy.py` (the one collision test), `gridworld.py` (the MDP), `lidar.py` |
| `tier_d/oracle/` | `astar.py` (L*, feasibility), `value_iteration.py` (navigation function, V*) |
| `tier_d/agent/` | `shaping.py`, `qlearning.py` — the reference agent |
| `tier_d/apf/` | `field.py`, `residual.py`, `compare.py`, `gain_sweep.py` — the discarded track, kept as a foil |
| `tier_d/viz/` | figures, animations, Field Scanner, artifact builder |
| `tier_d/scoring/` | `seeds.py`, `precompute.py`, `harness.py` |
| `tier_d/scaffold/` | `starter.ipynb` (two `# TODO` holes), `README.md` (Ukrainian methodology) |
| `tier_d/webots/` | `bridge.py` — policy→waypoint, no simulator import |
| `tier_d/reports/` | generated: figures, GIFs, `facts.json`, `leaderboard.csv`, `report.md`, `artifact.html`, `runs.json`, `lab.html`, `training_seed0.mp4` |

## Read first

**For teams:**
- `tier_d/scaffold/README.md` — RL concepts, the two invariants teams must respect
- `tier_d/scaffold/GAMEPLAY_GUIDE.md` — diagnostic checklist, Tier 1–3 approaches, FAQ
- `tier_d/scaffold/validate_team.py` — self-check on PUBLIC_SEEDS before final

**For organizers:**
- `CLAUDE.md` — the six correctness invariants and phase gating
- `tier_d/LAUNCH.md` — pre-event checklist, merge-freeze, hidden seeds discipline
- `tier_d/ORGANIZERS_GUIDE.md` — 3-day schedule, judging rubric, troubleshooting
- `tier_d/reports/report.md` — validation summary: what was checked, what passed

## Not done

**Phase 7 (Webots) is not verified end-to-end** — Webots is not installed on this
machine. `tier_d/webots/bridge.py` contains the policy→waypoint logic and is unit-tested
without importing the simulator; the 3D flight is rendered in Matplotlib instead.
Writing the `.wbt` world and the controller is the remaining work.

**Phase 8 (packaging)** — versions are not frozen and no local pip mirror exists.
Run `pip freeze > requirements.lock` only after a successful M4 dry-run.

Before the event: move `HIDDEN_SEEDS` out of `tier_d/scoring/seeds.py` into a file that
is not distributed to teams.
