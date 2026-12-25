# Soft actor-critic (SAC)

SAC on Pendulum-v1, LunarLander-v3 with continuous actions, and FetchReachDense-v4. The results, over five
training seeds, are in `results/sac_results.json`; see Chapter 8 of the book for the table and the learning
curves, and the main `readme.md` for how to run the scripts. The plots in `images/` are from the first edition,
whose code had errors (the value network learned the wrong target, and the robot agent was not told where the
goal was), and are kept only for reference.

`results/sac_results_colab.json` holds a smaller run of `chap08_colab.ipynb` on Google Colab (two seeds on
Pendulum and FetchReachDense, and one on Lunar Lander with SAC only). It is not part of the book's table.
`results/pip_freeze_colab.txt` lists the package versions of that run.
