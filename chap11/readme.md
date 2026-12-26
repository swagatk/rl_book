# Imitation learning with Diffusion Policy

Diffusion Policy in TensorFlow, compared with ACT and simpler policies on a small task with an obstacle, on the robot arm of
FetchPickAndPlace-v4 and on Lunar Lander. The transformer layers, the experts and ACT come from `chap10`. See Chapter 11 of the
book for the tables and the figures, and the main `readme.md` for how to run the scripts.

Files in `results/`:

* `diffusion_results.json`: the 70 runs of the book (14 settings, five training seeds)
* `sides.json`: where the plans of four policies pass the obstacle, for 41 start positions (`sides.py`)
* `latency.json`: time to compute one chunk on one CPU core (`latency.py`)
* `preliminary_runs.json`: the trial runs that were used to choose the settings

The script of the first edition (`diffusion_lunarlander.py`) predicted single actions. It was replaced; it is still in the git
history.
