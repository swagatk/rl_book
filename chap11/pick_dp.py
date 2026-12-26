from diffusion import DiffusionAgent, RecedingRunner
from experts import PickExpert, collect, evaluate, make_env
from sac_utils import seed_everything

env = make_env("FetchPickAndPlace-v4")
demos = collect(env, PickExpert(pauses=True), n_demos=50)
seed_everything(0)
agent = DiffusionAgent(n_states=28, n_actions=4, batch=64)
agent.set_data(demos)
agent.fit(20_000)
for name, n_sample, eta in [("DDPM, 50 steps", 50, 1.0),
                            ("DDIM, 10 steps", 10, 0.0)]:
  agent.set_sampler(n_sample, eta)
  for n_execute in [20, 10]:
    result = evaluate(env, RecedingRunner(agent, n_execute))
    print(f"{name}, {n_execute} actions executed: "
          f"success rate {result['success_rate']:.2f}")
