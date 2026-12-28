# Reinforcement learning from human feedback (RLHF)

RLHF in three stages (cloning, reward model, PPO with a KL penalty) and direct preference optimisation (DPO) in TensorFlow. The task
is CartPole with a simulated human who compares two episodes at a time and likes the cart at a place that nobody tells the
algorithms. See Chapter 12 of the book for the tables and the figures, and the main `readme.md` for how to run the scripts.

Files in `results/`:

* `rlhf_results.json`: the 200 runs of the book (40 settings, five training seeds)
* `preliminary_runs.json`: the trial runs that were used to choose the settings

An independent review of the first version (commit dcecc74) found that its results depended on the discount factor 0.97 of PPO.
The book now uses 0.99 as in Chapter 6, shows both, and all experiments were repeated. The first version's results, with a run on
Google Colab, are in the git history.

The script of the first edition (`cartpole_dpo.py`) compared single actions, and its reference policy was a random network. It was
replaced; it is still in the git history.
