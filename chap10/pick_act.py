from act import ACTAgent, Runner
from experts import PickExpert, collect, evaluate, make_env
from sac_utils import seed_everything

env = make_env("FetchPickAndPlace-v4")
demos = collect(env, PickExpert(pauses=True), n_demos=50)
for cvae in [False, True]:
  seed_everything(0)
  agent = ACTAgent(n_states=28, n_actions=4, chunk=20, cvae=cvae)
  agent.set_data(demos)
  l1, kl = agent.fit(5000)[-200:].mean(axis=0)
  print(f"--- CVAE: {cvae}, L1 loss {l1:.3f}, KL {kl:.2f}")
  for name, runner in [
      ("whole chunks", Runner(agent)),
      ("temporal ensemble", Runner(agent, ensemble=True))]:
    result = evaluate(env, runner)
    print(f"{name:18s} success rate {result['success_rate']:.2f}")
