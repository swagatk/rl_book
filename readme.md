# Deep Reinforcement Learning with TensorFlow 2: A Practical Handbook (Free Edition)

> **Status of this edition.** This free edition is being revised one chapter at a time. Chapters 1 to 7 have been revised. Until a chapter is marked as revised, its code listings may contain errors or use older Gymnasium/Keras APIs, and some of its reported results have not been reproduced. Known issues are listed in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).

## Licence
The text and figures are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and the code under the MIT licence; see [`LICENSE`](LICENSE). Pixel art in the rendered Gymnasium figures belongs to its authors, credited in the captions.

## Leanpub edition
The free edition is released on Leanpub one revised chapter at a time. To build its PDF (needs the same LaTeX tools as `latex/compile.sh`):

    cd latex && python build_leanpub.py --chapters 1 2 3 4 5 6 7 --appendices 1 --out rl_book_free.pdf

## Dependencies
- Tensorflow 2.x
- Tensorflow Probability (Chapter 8 only)
- Gymnasium

## Chapter 02: Markov Decision Process (revised)
Needs only NumPy and Gymnasium 1.3 or later (`pip install "gymnasium>=1.3" numpy pytest`); no GPU. Run the scripts from the `chap02` folder:

* Value iteration: `python value_iteration.py --env frozenlake` (or `--env taxi`)
* Policy iteration:
    - `policy_iteration_1.py` (deterministic policy)
    - `policy_iteration_2.py` (stochastic policy)
    - `policy_iteration_3.py` (vectorised with NumPy)
* Listings shown in the book: `frozenlake_demo.py`, `taxi_demo.py`
* Results table: `python run_experiments.py && python make_table.py`
* Refresh the book's listings from the scripts: `python update_listings.py`
* Tests (from the repository root): `python -m pytest chap02` (add `-m "not slow"` to skip the slow test)

## Chapter 03: Monte Carlo Methods (revised)
Needs NumPy, Matplotlib and Gymnasium 1.3 or later; no GPU. Run the scripts from the `chap03` folder:

* Estimating pi: `python estimate_pi.py`
* The Blackjack environment: `python blackjack_demo.py`
* Two example deals (Figure 3.2): `python draw_states.py`
* Monte Carlo prediction: `python mc_prediction.py`
* Monte Carlo control: `python mc_control.py`
* Exact values from the rules (used only for checking): `blackjack_exact.py`
* Results table and figures: `python run_experiments.py && python make_table.py && python make_figures.py` (about 8 minutes)
* Refresh the book's listings from the scripts: `python update_listings.py`
* Colab notebook: `chap03_colab.ipynb` (regenerate with `python make_colab.py`)
* Tests (from the repository root): `python -m pytest chap03` (add `-m "not slow"` to skip the slow tests)

## Chapter 04: Temporal Difference Learning (revised)
Needs NumPy, Matplotlib and Gymnasium 1.3 or later; no GPU. Run the scripts from the `chap04` folder:

* Q-learning: `python qlearn.py --env taxi` (or `--env frozenlake`)
* SARSA: `python sarsa.py --env taxi`
* Listings shown in the book: `frozenlake_demo.py`, `taxi_demo.py`
* Results table and figure: `python run_experiments.py && python make_table.py && python make_figures.py` (about 5 minutes)
* Refresh the book's listings from the scripts: `python update_listings.py`
* Colab notebook: `chap04_colab.ipynb` (regenerate with `python make_colab.py`)
* Tests (from the repository root): `python -m pytest chap04`

## Chapter 05: Deep Q Network (revised)
Needs TensorFlow 2.x with Keras 3, Matplotlib and Gymnasium 1.3 or later, and for Atari `pip install ale-py opencv-python`. A GPU helps only for Atari. Run the scripts from the `chap05` folder:

* DQN, Double DQN and prioritised replay: `dqn.py`, `buffer.py`
* Listings shown in the book: `dqn_cp.py` (CartPole), `mc_dqn.py` (MountainCar, with the reward shaping of `mountain_car.py`)
* Atari Ms. Pac-Man: `python atari_dqn.py` (add `--dueling` for D3QN); preprocessing in `wrappers.py`
* A further example: `python lunarlander_dqn.py`
* Results: `python run_experiments.py --experiments cartpole mountaincar`, then `--experiments atari --threads 2 --jobs 4`, then `python make_table.py && python make_figures.py`. Finished runs are kept in `runs/`, so an interrupted batch can be continued.
* Refresh the book's listings from the scripts: `python update_listings.py`
* Colab notebook: `chap05_colab.ipynb` (regenerate with `python make_colab.py`)
* Tests (from the repository root): `python -m pytest chap05` (add `-m "not slow"` to skip the slow tests)

## Chapter 06: Policy Gradient Methods (revised)
Needs the same packages as Chapter 5 and `pip install "gymnasium[box2d]"`; no GPU. Run the scripts from the `chap06` folder:

* REINFORCE, with or without a baseline: `reinforce.py`
* DDPG: `ddpg.py`
* PPO (clipped objective or KL penalty): `ppo.py`
* Listings shown in the book: `cp_reinforce.py` (CartPole), `pendu_ddpg.py` and `pendu_ppo.py` (Pendulum)
* Lunar Lander: `python lunarlander_reinforce.py`, `python lunarlander_ppo.py` (continuous actions)
* Results: `python run_experiments.py && python make_table.py && python make_figures.py`
* Refresh the book's listings from the scripts: `python update_listings.py`
* Colab notebook: `chap06_colab.ipynb` (regenerate with `python make_colab.py`)
* Tests (from the repository root): `python -m pytest chap06` (add `-m "not slow"` to skip the slow tests)
* `utils.py` contains older helpers that no other script uses any more

## Chapter 07: Actor-Critic Models (revised)
Needs the same packages as Chapter 6; no GPU. Run the scripts from the `chap07` folder:

* One-step actor-critic: `actor_critic.py`
* A2C with several environments and n-step returns: `a2c.py`
* A3C with worker processes and weights in shared memory: `a3c.py`
* Listings shown in the book: `cp_ac.py` (CartPole), `ll_a2c.py` and `ll_a3c.py` (Lunar Lander)
* Settings of the experiments: `settings.py`
* Results: `python run_experiments.py && python make_table.py && python make_figures.py`. Each A3C run starts four worker processes, so A3C runs are done one at a time (`--a3c-jobs`).
* Refresh the book's listings from the scripts: `python update_listings.py`
* Colab notebook: `chap07_colab.ipynb` (regenerate with `python make_colab.py`)
* Tests (from the repository root): `python -m pytest chap07` (add `-m "not slow"` to skip the slow tests)

## Chapter 08: Soft Actor-Critic Model
* Dependencies:
    - `pip install gymnasium-robotics`

* SAC Algorithm
    - `./chap08/sac.py`: Uses two target critic networks
    - `./chap08/sac2.py`: Uses an additional value network and a target value network
* Problems solved:
    - `./chap08/pendu_sac.py`: Pendulum-v1
    - `./chap08/ll_sac.py` : LunarLanderContinuous-v3
    - `./chap08/fr_sac.py`: FetchReachDense-v3
* Images:
    - `./chap08/images/`: contains performance plots

