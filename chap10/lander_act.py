from act import ACTAgent, Runner
from experts import LanderExpert, collect, evaluate, make_env
from sac_utils import seed_everything

env = make_env("LunarLander-v3")
demos = collect(env, LanderExpert(), n_demos=50)
for chunk in [1, 20]:
  seed_everything(0)
  agent = ACTAgent(n_states=8, n_actions=2, chunk=chunk, cvae=False)
  agent.set_data(demos)
  agent.fit(5000)
  result = evaluate(env, Runner(agent))
  print(f"chunk size {chunk:2d}: mean return "
        f"{result['mean_return']:6.1f}, "
        f"solved {result['success_rate']:.0%}")
