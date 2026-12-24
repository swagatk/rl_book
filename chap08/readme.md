# Soft actor-critic (SAC)

SAC on Pendulum-v1, LunarLander-v3 with continuous actions, and FetchReachDense-v4. The results, over five
training seeds, are in `results/sac_results.json`; see Chapter 8 of the book for the table and the learning
curves, and the main `readme.md` for how to run the scripts. The plots in `images/` are from the first edition,
whose code had errors (the value network learned the wrong target, and the robot agent was not told where the
goal was), and are kept only for reference.
