# MetaGym Environment

[LiftSim](metagym/liftsim)：Simulator for Evelvator Dispatching (Sep, 2019)

## PPO elevator dispatch agent

The PPO contribution lives in `project/agents/ppo_agent.py` and is intended to be used with the shared LiftSim environment and evaluation framework on this branch.

Requires NumPy and PyTorch, in addition to the shared LiftSim dependencies.

```python
from project.agents.ppo_agent import PPOAgent

# env is the existing LiftSim instance from the shared framework.
agent = PPOAgent(env)
agent.fit(total_episodes=24, episode_steps=7200, demo_episodes=0)

observation = env.reset()
agent.reset()
action = agent.act(observation)
```

To reuse trained weights, call `agent.save("ppo.pt")` after training and initialize with `PPOAgent(env, checkpoint="ppo.pt")` for evaluation. The shared framework owns environment configuration, rendering, evaluation and metrics.
