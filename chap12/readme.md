# Reinforcement learning from human feedback (RLHF)

RLHF in three stages (cloning, reward model, PPO with a KL penalty) and direct preference optimisation (DPO) in TensorFlow. The task
is CartPole with a simulated human who compares two episodes at a time and likes the cart at a place that nobody tells the
algorithms. See Chapter 12 of the book for the tables and the figures, and the main `readme.md` for how to run the scripts.

Files in `results/`:

* `rlhf_results.json`: the 155 runs of the book (31 settings, five training seeds). The ten control runs "PPO, longer" were
  added after the others had been seen; the code of the other runs did not change in between
* `preliminary_runs.json`: the trial runs that were used to choose the settings

The script of the first edition (`cartpole_dpo.py`) compared single actions, and its reference policy was a random network. It was
replaced; it is still in the git history.
