# Imitation learning and the Action-Chunking Transformer (ACT)

ACT in TensorFlow, tested on Lunar Lander (continuous) and on the robot arm of FetchPickAndPlace-v4, with
scripted experts. The results (five training seeds) are in `results/act_results.json`, and
`results/failures.json` shows how the episodes of some failing policies end; see Chapter 10 of the book for the
tables and the figures, and the main `readme.md` for how to run the scripts.
`results/preliminary_runs.json` lists the trial runs that were used to choose the settings.

The LeRobot example at the end of the chapter uses PyTorch and is not part of these scripts. Its figures come
from a single run with an earlier version of LeRobot.

The scripts of the first edition (`act.py` for a Panda arm and `act_lunarlander.py`) were replaced; they
are still in the git history.
