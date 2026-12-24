# Actor-critic models

One-step actor-critic, A2C and A3C on CartPole-v1 and LunarLander-v3. The results, over five training
seeds, are in `results/ac_results.json`; see Chapter 7 of the book for the table and the learning curves,
and the main `readme.md` for how to run the scripts. The plots in `images/` are from the first edition,
whose code had errors, and are kept only for reference.

`results/ac_results_colab.json` holds a smaller run of `chap07_colab.ipynb` on Google Colab (two seeds on
CartPole, one on Lunar Lander, without the one-step algorithm there). It is not part of the book's table.
