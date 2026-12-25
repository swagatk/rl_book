# Model-based reinforcement learning

Dyna-Q on Taxi-v4 and FrozenLake-v1, planning with a learned model on Pendulum-v1, and a small Dreamer on
Pendulum-v1 with the velocity hidden. The results (10 training seeds for
Taxi, 50 for Frozen Lake and 5 for the neural networks) are in
`results/mbrl_results.json`; see Chapter 9 of the book for the tables and the figures, and the main
`readme.md` for how to run the scripts. `results/preliminary_runs.json` lists the trial runs that were used to
choose the settings.

`results/mbrl_results_colab.json` holds a smaller run of `chap09_colab.ipynb` on Google Colab (five seeds for
Dyna-Q and two for the neural networks, with the scripts of commit aac4017). Dyna-Q gives the same success
rates as in the book for each seed; the neural network results are similar but not identical.
`results/pip_freeze_colab.txt` lists the package versions of that run.

The plots in `images/` are from the first edition and are kept only for reference. The Dreamer scripts of the
first edition (Lunar Lander, Reacher and Cheetah) were replaced by `rssm.py` and `dreamer.py`; they are
still in the git history.
