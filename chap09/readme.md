# Model-based reinforcement learning

Dyna-Q on Taxi-v4 and FrozenLake-v1, planning with a learned model on Pendulum-v1, and a small Dreamer on
Pendulum-v1 with the velocity hidden. The results, over ten and five training seeds, are in
`results/mbrl_results.json`; see Chapter 9 of the book for the tables and the figures, and the main
`readme.md` for how to run the scripts. `results/preliminary_runs.json` lists the trial runs that were used to
choose the settings.

The plots in `images/` are from the first edition and are kept only for reference. The Dreamer scripts of the
first edition (Lunar Lander, Reacher and Cheetah) were replaced by `rssm.py` and `dreamer.py`; they are
still in the git history.
