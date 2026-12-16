# Deep RL Elevator Dispatcher

ECE 1508 reinforcement learning project comparing five ways to dispatch elevators in a ten-floor building. Three baselines (Random, Nearest Car, and Collective Control) and two learned policies (Deep Q-Network, DQN, and Proximal Policy Optimization, PPO) respond to the same passenger demand in MetaGym's LiftSim. The benchmark measures passenger time, energy use, and abandoned trips.

## Run the example

From the repository root, create a Python 3.11 virtual environment and run one episode. LiftSim, the traffic data, and the trained weights are included in the checkout.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python test_individual_agents.py
```

On Windows, use `py -3.11 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell.

The example runs Nearest Car with four elevators and no animation window. One mixed-traffic episode covers three simulated hours, moving from Uppeak to Interfloor to Downpeak. At the end, the script prints the path to a one-row CSV under `project/results/nearest_car/config_4_elevators_mixed/`. To see how the configuration, checkpoint, and episode length are passed to the simulator, start with [test_individual_agents.py](test_individual_agents.py).

## Compare policies on the same traffic

These commands run DQN and PPO on the same four-elevator Uppeak episode. Each loads the fleet's saved Interfloor weights, uses passenger seed 2000, and writes its own CSV and plot.

```bash
python test_individual_agents.py --agent DQN --traffic uppeak --elevators 4
python test_individual_agents.py --agent PPO --traffic uppeak --elevators 4
```

| Example option | Choices |
| --- | --- |
| `--agent` | `random`, `nearest_car` (default), `collective_control`, `DQN`, `PPO` |
| `--traffic` | `mixed` (three hours, default), `uppeak`, `interfloor`, `downpeak` (one hour each) |
| `--elevators` | `4` (default), `6`, `8` |
| `--render` | Open the live animation on a graphical display. The renderer also writes frames to `image_buffer/` and GIFs to `animation_buffer/`. |

You can also call the same example from Python to inspect an episode directly.

```python
from test_individual_agents import run_example

episode = run_example(agent="PPO", traffic="uppeak", elevators=4)[0]
print(episode["total_waiting_time"], episode["total_energy_consumed"])
```

## Run the benchmark

To compare **all five agents using saved weights**, run ten Uppeak episodes per agent with four elevators. This writes a comparison plot and skips video generation.

```bash
python main.py --all --traffic uppeak --elevators 4 --no-video
```

To **train new DQN and PPO policies**, run the full benchmark. It trains on Interfloor traffic for each fleet size and evaluates the agents on Interfloor, Uppeak, and Downpeak.

```bash
python main.py --all --no-video
```

## Read the results

Each CSV contains one row per episode, with total reward, passenger time, energy consumed, and counts of passengers generated, delivered, and abandoned. LiftSim's `total_waiting_time` sums seconds spent both waiting on floors and riding in cars.

Across the ten archived four-elevator Uppeak episodes, PPO averaged 30,409 passenger-seconds per episode and Nearest Car averaged 34,990. PPO also used more energy, averaging 9.13 million simulator energy units per episode against 7.63 million for Nearest Car. [PPO episode data](project/results/PPO/config_4_elevators_uppeak) · [Nearest Car episode data](project/results/nearest_car/config_4_elevators_uppeak)

| Repository contents | Location |
| --- | --- |
| Dispatch algorithms | [Agents](project/agents) |
| Simulator and scenario definitions | [LiftSim](metagym/liftsim) · [Building configurations](project/config) · [Passenger flows](project/passenger_flows) |
| Benchmark runners | [Standard benchmark](main.py) · [Mixed-traffic runner](main_mixed.py) |
| Saved DQN and PPO weights for 4, 6, and 8 elevators | [Interfloor checkpoints](project/checkpoints/interfloor-z89vuq9w) |
| Episode data and recorded runs | [Results](project/results) · [Simulation videos](project/videos) |
| Fleet comparison plots | [Interfloor](project/plots/interfloor-8wh0hzw5/agent_comparison_by_elevator_count.png) · [Uppeak](project/plots/interfloor-8wh0hzw5/uppeak/agent_comparison_by_elevator_count.png) · [Downpeak](project/plots/interfloor-8wh0hzw5/downpeak/agent_comparison_by_elevator_count.png) |
