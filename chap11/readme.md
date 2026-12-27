# Imitation learning with Diffusion Policy

Diffusion Policy in TensorFlow, compared with ACT and simpler policies on a small task with an obstacle, on the robot arm of
FetchPickAndPlace-v4 and on Lunar Lander. The transformer layers, the experts and ACT come from `chap10`. See Chapter 11 of the
book for the tables and the figures, and the main `readme.md` for how to run the scripts.

Files in `results/`:

* `diffusion_results.json`: the 70 runs of the book (14 settings, five training seeds)
* `sides.json`: where the plans of four policies pass the obstacle, for 41 start positions (`sides.py`)
* `controls.json`: ACT with the training of Diffusion Policy and other control experiments, and how the failed episodes of the
  obstacle task end (`controls.py`)
* `latency.json`: time to compute one chunk on one CPU core (`latency.py`)
* `preliminary_runs.json`: the trial runs that were used to choose the settings
* `diffusion_results_colab.json`, `latency_colab.json`, `pip_freeze_colab.txt`: a smaller run of `chap11_colab.ipynb` on Google
  Colab (seed 0, four settings, with the scripts of commit 0815328), and its package versions

The Colab run agrees with the book in its main result: with whole chunks on the obstacle task, Diffusion Policy solves 0.95 of the
episodes, absolute error 0.68 and squared error 0.59 (means in the book: 0.99, 0.68 and 0.47). The numbers are not identical to
those of the same seed in the book, although the settings and the number of demonstration steps are the same. Most success rates
differ by at most 0.06, the largest difference is 0.12 (DDIM with two steps on the obstacle task). Eight of the 20 rates lie
outside the range of the book's five seeds, most of them by 0.02 or less; the clearest case is DDIM with five steps on the obstacle task: 0.87, and 0.93 to 0.98 in the book.

The script of the first edition (`diffusion_lunarlander.py`) predicted single actions. It was replaced; it is still in the git
history.
