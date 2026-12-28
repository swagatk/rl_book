"""
The Chapter 12 experiments. Every run repeats stage 1 and the questions
to the human with its training seed, so all methods with the same seed and
number of questions use the same start policy and the same answers.
"""
N_DEMOS, SEEDS, N_EVAL = 100, 5, 100
N_PAIRS, ROUNDS = 500, 3
SHORT = 0.97                 # other discount factor for PPO
# (method, number of compared pairs, beta)
RUNS = ([("PPO", N_PAIRS, b) for b in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)]
        + [("DPO", N_PAIRS, b) for b in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)]
        + [("PPO", n, b) for n in (100, 2000) for b in (0.0, 0.1, 0.3)]
        + [("DPO", n, b) for n in (100, 2000) for b in (0.03, 0.1, 0.3)]
        # new questions about the improved policy after every round
        + [("PPO, rounds", N_PAIRS, b) for b in (0.0, 0.1)]
        # control: the same training without new questions
        + [("PPO, longer", N_PAIRS, b) for b in (0.0, 0.1)]
        # the short horizon of the trial runs, and ten times more updates
        + [(f"PPO, gamma {SHORT}", N_PAIRS, b)
           for b in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)]
        + [(f"true reward, gamma {SHORT}", 0, 0.0)]
        + [("DPO, longer", N_PAIRS, b) for b in (0.003, 0.1)]
        + [("clone winners", N_PAIRS, None), ("true reward", 0, 0.0),
           ("start", N_PAIRS, None)])
# a smaller selection for a free Colab machine
QUICK = [("start", N_PAIRS, None), ("PPO", N_PAIRS, 0.0),
         ("PPO", N_PAIRS, 0.1), ("PPO", N_PAIRS, 1.0),
         ("DPO", N_PAIRS, 0.1), ("PPO, rounds", N_PAIRS, 0.0),
         ("clone winners", N_PAIRS, None), ("true reward", 0, 0.0)]
