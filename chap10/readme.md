# Imitation learning and the Action-Chunking Transformer (ACT)

ACT in TensorFlow, tested on Lunar Lander (continuous) and on the robot arm of FetchPickAndPlace-v4, with
scripted experts. The results of the 145 runs (five training seeds) are in `results/act_results.json`, and
`results/failures.json` shows how the episodes of some failing policies end; see Chapter 10 of the book for the
tables and the figures, and the main `readme.md` for how to run the scripts.
`results/preliminary_runs.json` lists the trial runs that were used to choose the settings.

`results/act_results_colab.json` holds a smaller run of `chap10_colab.ipynb` on Google Colab (seed 0, chunk
sizes 1 and 20, with the scripts of commit 0e364e5). With `k=20`, all results are identical to those of
the same seed in the book; with `k=1`, the success rates differ by at most 0.01.
`results/pip_freeze_colab.txt` lists the package versions of that run.

The LeRobot example at the end of the chapter uses PyTorch and is not part of these scripts. Its figures come
from a single run with an earlier version of LeRobot.

The scripts of the first edition (`act.py` for a Panda arm and `act_lunarlander.py`) were replaced; they
are still in the git history.
