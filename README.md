# Deep RL Elevator Dispatcher

For our ECE 1508 project, we used MetaGym's LiftSim to test which elevator to send when a passenger calls. We compared two reinforcement learning agents (DQN and PPO) with three baselines (Random, Nearest Car, and Collective Control) in a ten-floor building.

## Setup

From the repository root, create a Python 3.11 environment and install the dependencies. The simulator, passenger data, and trained models are included.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell.

## Run one episode

```bash
python test_individual_agents.py
```

This runs Nearest Car with four elevators. The three-hour simulation starts with Uppeak traffic, switches to Interfloor, and ends with Downpeak. The script prints the path to the results CSV when it finishes. [Example code](test_individual_agents.py)

To try the trained agents on the same passenger arrivals, run each one with the same traffic pattern and fleet size. Both commands below use the saved four-elevator weights and seed 2000.

```bash
python test_individual_agents.py --agent DQN --traffic uppeak --elevators 4
python test_individual_agents.py --agent PPO --traffic uppeak --elevators 4
```

Choose 4, 6, or 8 elevators. Use `--help` for the agent and traffic options, or add `--render` to watch the elevators.

In Python, `run_example` returns the same episode data that the script writes to CSV.

```python
from test_individual_agents import run_example

episode = run_example(agent="PPO", traffic="uppeak", elevators=4)[0]
print(episode["total_waiting_time"], episode["total_energy_consumed"])
```

## Compare all five agents

To evaluate the saved models, run ten Uppeak episodes per agent with four elevators.

```bash
python main.py --all --traffic uppeak --elevators 4 --no-video
```

To train DQN and PPO from scratch, run the full benchmark. It trains on Interfloor traffic and evaluates all three fleet sizes on Interfloor, Uppeak, and Downpeak traffic.

```bash
python main.py --all --no-video
```

## Results

Each CSV has one row per episode. It records reward, energy use, passenger time, and how many passengers were generated, delivered, or abandoned. LiftSim's `total_waiting_time` includes time spent waiting on a floor and riding in a car. [Episode results](project/results)

The table shows the mean per episode across ten Uppeak runs with four elevators. PPO had the lowest total passenger time and used the most energy.

| Agent | Total passenger time (passenger-seconds) | Energy (simulator units) |
| --- | ---: | ---: |
| [Random](project/results/random/config_4_elevators_uppeak) | 65,830 | 5,853,215 |
| [Nearest Car](project/results/nearest_car/config_4_elevators_uppeak) | 34,990 | 7,628,720 |
| [Collective Control](project/results/collective_control/config_4_elevators_uppeak) | 35,553 | 7,335,932 |
| [DQN](project/results/DQN/config_4_elevators_uppeak) | 35,564 | 7,339,675 |
| [PPO](project/results/PPO/config_4_elevators_uppeak) | 30,409 | 9,126,113 |

The repository also includes [agent implementations](project/agents), [trained weights](project/checkpoints/interfloor-z89vuq9w), [comparison plots](project/plots/interfloor-8wh0hzw5), and [simulation videos](project/videos).
