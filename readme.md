# Deep Reinforcement Learning with TensorFlow 2: A Practical Handbook (Free Edition)

> **Status of this edition.** All twelve chapters of this free edition have been revised, and their code has been run and tested (except the LeRobot example in Chapter 10, a single run with an earlier version of that library). The problems found in the first version, and what has been corrected, are listed in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).

**Read the book:** the complete free edition is published on Leanpub: [Deep Reinforcement Learning with TensorFlow 2: A Practical Handbook (Free Edition)](https://leanpub.com/deepreinforcementlearningwithtensorflow2apracticalhandbookfreeedition).

This repository contains the source of the book, all its programs, and a Google Colab notebook for every chapter with code.

## Chapters, code and notebooks

| Chapter | Code | Notebook | Machine | Time for the experiments |
|---|---|---|---|---|
| 1. Introduction to Reinforcement Learning | no code | – | – | – |
| [2. Markov Decision Process and Dynamic Programming](#chapter-2) | [`chap02`](chap02): Value iteration and policy iteration on Frozen Lake and Taxi | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap02/chap02_colab.ipynb) | CPU | a few minutes for the whole notebook |
| [3. Monte Carlo Methods for Reinforcement Learning](#chapter-3) | [`chap03`](chap03): Monte Carlo prediction and control on Blackjack | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap03/chap03_colab.ipynb) | CPU | about 8 minutes (measured on a laptop) |
| [4. Temporal Difference Learning](#chapter-4) | [`chap04`](chap04): Q-learning and SARSA on Frozen Lake and Taxi | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap04/chap04_colab.ipynb) | CPU | about 5 minutes (measured on a laptop) |
| [5. Deep Q Network](#chapter-5) | [`chap05`](chap05): DQN, Double DQN and prioritised replay on CartPole, MountainCar and Ms. Pac-Man | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap05/chap05_colab.ipynb) | GPU for Atari, otherwise CPU | about 26 minutes |
| [6. Policy Gradient Methods](#chapter-6) | [`chap06`](chap06): REINFORCE, DDPG and PPO on CartPole, Pendulum and Lunar Lander | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap06/chap06_colab.ipynb) | CPU | about 35 minutes |
| [7. Actor-Critic Models](#chapter-7) | [`chap07`](chap07): One-step actor-critic, A2C and A3C on CartPole and Lunar Lander | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap07/chap07_colab.ipynb) | CPU | about 25 minutes |
| [8. Soft Actor-Critic](#chapter-8) | [`chap08`](chap08): SAC on Pendulum, Lunar Lander and a simulated robot arm | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap08/chap08_colab.ipynb) | CPU | about 45 minutes |
| [9. Model-Based Reinforcement Learning](#chapter-9) | [`chap09`](chap09): Dyna-Q, planning with a learned model, and a small Dreamer | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap09/chap09_colab.ipynb) | CPU | about 47 minutes |
| [10. Imitation Learning and the Action-Chunking Transformer (ACT)](#chapter-10) | [`chap10`](chap10): Behavioural cloning and ACT on Lunar Lander and a robot arm | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap10/chap10_colab.ipynb) | CPU | about 40 minutes |
| [11. Imitation Learning with Diffusion Policy](#chapter-11) | [`chap11`](chap11): Diffusion Policy on an obstacle task and the robot arm | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap11/chap11_colab.ipynb) | CPU | about 45 minutes |
| [12. Reinforcement Learning from Human Feedback (RLHF)](#chapter-12) | [`chap12`](chap12): Reward model, PPO with a KL penalty, and DPO on CartPole | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap12/chap12_colab.ipynb) | CPU | about 11 minutes |

**Running a notebook:** click on its Colab button, choose the machine under *Runtime → Change runtime type*, and select *Runtime → Run all*. Each notebook contains all the scripts it needs, runs the quick tests first, and offers the results as a zip file at the end. A free Colab account is enough.

**Time:** from Chapter 5 on, the times were measured on Colab. They are for the experiments only; installing the packages, the tests and the example programs come on top, except in Chapter 2. From Chapter 5 on, the notebooks use fewer training seeds and settings than the book, so their numbers can differ from the averages in the book.

## Installation
The scripts need Python 3 with TensorFlow 2 (Keras 3) and Gymnasium. This command installs the packages for all chapters:

    pip install tensorflow matplotlib pytest "gymnasium[box2d]>=1.3" gymnasium-robotics ale-py opencv-python

Chapters 2 to 4 need only NumPy, Matplotlib and Gymnasium. From Chapter 3 on, the package versions of a test run on Colab are in `chapNN/results/pip_freeze_colab.txt`. The versions used for the book's results are in the result files in the same folders.

The chapter folders have a similar structure: the algorithms and the programs shown in the book, `run_experiments.py` for the results, `make_table.py` and `make_figures.py` for the tables and figures, and tests (`test_*.py`).

<a id="chapter-2"></a>

## Chapter 2: Markov Decision Process and Dynamic Programming
Solves Frozen Lake and Taxi with dynamic programming. The rules of both environments are known, so the agent can compute the best policy without any learning. The folder has value iteration and three versions of policy iteration. The notebook runs all of them and evaluates each policy over 1000 episodes.

**Notebook:** [`chap02_colab.ipynb`](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap02/chap02_colab.ipynb) (opens in Colab)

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

<a id="chapter-3"></a>

## Chapter 3: Monte Carlo Methods for Reinforcement Learning
Estimates pi by Monte Carlo simulation, and then learns to play Blackjack from complete games, without using the rules. The results are compared with the exact solution, which a separate script computes from the rules. The notebook runs prediction, and control with five seeds.

**Notebook:** [`chap03_colab.ipynb`](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap03/chap03_colab.ipynb) (opens in Colab)

Needs NumPy, Matplotlib and Gymnasium 1.3 or later; no GPU. Run the scripts from the `chap03` folder:

* Estimating pi: `python estimate_pi.py`
* The Blackjack environment: `python blackjack_demo.py`
* Two example deals (Figure 3.2): `python draw_states.py`
* Monte Carlo prediction: `python mc_prediction.py`
* Monte Carlo control: `python mc_control.py`
* Exact values from the rules (used only for checking): `blackjack_exact.py`
* Results table and figures: `python run_experiments.py && python make_table.py && python make_figures.py` (about 8 minutes)
* Refresh the book's listings from the scripts: `python update_listings.py`
* Write the Colab notebook again from the scripts: `python make_colab.py`
* Tests (from the repository root): `python -m pytest chap03` (add `-m "not slow"` to skip the slow tests)

<a id="chapter-4"></a>

## Chapter 4: Temporal Difference Learning
Implements Q-learning and SARSA with a table of values. The notebook trains both on Frozen Lake (not slippery) and Taxi with ten seeds each and draws the training curves.

**Notebook:** [`chap04_colab.ipynb`](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap04/chap04_colab.ipynb) (opens in Colab)

Needs NumPy, Matplotlib and Gymnasium 1.3 or later; no GPU. Run the scripts from the `chap04` folder:

* Q-learning: `python qlearn.py --env taxi` (or `--env frozenlake`)
* SARSA: `python sarsa.py --env taxi`
* Listings shown in the book: `frozenlake_demo.py`, `taxi_demo.py`
* Results table and figure: `python run_experiments.py && python make_table.py && python make_figures.py` (about 5 minutes)
* Refresh the book's listings from the scripts: `python update_listings.py`
* Write the Colab notebook again from the scripts: `python make_colab.py`
* Tests (from the repository root): `python -m pytest chap04`

<a id="chapter-5"></a>

## Chapter 5: Deep Q Network
Replaces the table by a neural network: DQN, Double DQN and prioritised experience replay with a sum-tree. The tasks are CartPole, MountainCar with reward shaping, and a short training run on the Atari game Ms. Pac-Man. The Atari part of the notebook can be switched off.

**Notebook:** [`chap05_colab.ipynb`](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap05/chap05_colab.ipynb) (opens in Colab)

Needs TensorFlow 2.x with Keras 3, Matplotlib and Gymnasium 1.3 or later, and for Atari `pip install ale-py opencv-python`. A GPU helps only for Atari. Run the scripts from the `chap05` folder:

* DQN, Double DQN and prioritised replay: `dqn.py`, `buffer.py`
* Listings shown in the book: `dqn_cp.py` (CartPole), `mc_dqn.py` (MountainCar, with the reward shaping of `mountain_car.py`)
* Atari Ms. Pac-Man: `python atari_dqn.py` (add `--dueling` for D3QN); preprocessing in `wrappers.py`
* A further example: `python lunarlander_dqn.py`
* Results: `python run_experiments.py --experiments cartpole mountaincar`, then `--experiments atari --threads 2 --jobs 4`, then `python make_table.py && python make_figures.py`. Finished runs are kept in `runs/`, so an interrupted batch can be continued.
* Refresh the book's listings from the scripts: `python update_listings.py`
* Write the Colab notebook again from the scripts: `python make_colab.py`
* Tests (from the repository root): `python -m pytest chap05` (add `-m "not slow"` to skip the slow tests)

<a id="chapter-6"></a>

## Chapter 6: Policy Gradient Methods
Trains the policy directly: REINFORCE with and without a baseline, DDPG for continuous actions, and PPO with a clipped objective or a KL penalty. The notebook runs REINFORCE on CartPole and Lunar Lander, DDPG on Pendulum, and PPO on Pendulum and Lunar Lander.

**Notebook:** [`chap06_colab.ipynb`](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap06/chap06_colab.ipynb) (opens in Colab)

Needs the same packages as Chapter 5 and `pip install "gymnasium[box2d]"`; no GPU. Run the scripts from the `chap06` folder:

* REINFORCE, with or without a baseline: `reinforce.py`
* DDPG: `ddpg.py`
* PPO (clipped objective or KL penalty): `ppo.py`
* Listings shown in the book: `cp_reinforce.py` (CartPole), `pendu_ddpg.py` and `pendu_ppo.py` (Pendulum)
* Lunar Lander: `python lunarlander_reinforce.py`, `python lunarlander_ppo.py` (continuous actions)
* Results: `python run_experiments.py && python make_table.py && python make_figures.py`
* Refresh the book's listings from the scripts: `python update_listings.py`
* Write the Colab notebook again from the scripts: `python make_colab.py`
* Tests (from the repository root): `python -m pytest chap06` (add `-m "not slow"` to skip the slow tests)
* `utils.py` contains older helpers that no other script uses any more

<a id="chapter-7"></a>

## Chapter 7: Actor-Critic Models
Trains an actor and a critic together: a one-step version, A2C with several environments in one process, and A3C with several worker processes that share their weights. The notebook runs all three. A free Colab machine has only two CPU cores, so A3C can be slower there than A2C.

**Notebook:** [`chap07_colab.ipynb`](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap07/chap07_colab.ipynb) (opens in Colab)

Needs the same packages as Chapter 6; no GPU. Run the scripts from the `chap07` folder:

* One-step actor-critic: `actor_critic.py`
* A2C with several environments and n-step returns: `a2c.py`
* A3C with worker processes and weights in shared memory: `a3c.py`
* Listings shown in the book: `cp_ac.py` (CartPole), `ll_a2c.py` and `ll_a3c.py` (Lunar Lander)
* Settings of the experiments: `settings.py`
* Results: `python run_experiments.py && python make_table.py && python make_figures.py`. Each A3C run starts four worker processes, so A3C runs are done one at a time (`--a3c-jobs`).
* Refresh the book's listings from the scripts: `python update_listings.py`
* Write the Colab notebook again from the scripts: `python make_colab.py`
* Tests (from the repository root): `python -m pytest chap07` (add `-m "not slow"` to skip the slow tests)

<a id="chapter-8"></a>

## Chapter 8: Soft Actor-Critic
Implements soft actor-critic with two target critics and a learned temperature, and the older version with a value network. The tasks are Pendulum, Lunar Lander with continuous actions, and a simulated robot arm that moves its gripper to a goal (FetchReachDense). The Lunar Lander part of the notebook can be switched off.

**Notebook:** [`chap08_colab.ipynb`](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap08/chap08_colab.ipynb) (opens in Colab)

Needs the same packages as Chapter 6 and, for the robot arm, `pip install gymnasium-robotics` (which includes MuJoCo); no GPU. Run the scripts from the `chap08` folder:

* SAC with two target critics and a learned temperature: `sac.py`
* SAC with a value network: `sac_value.py`
* Listings shown in the book: `pendu_sac.py` (Pendulum) and `fetch_sac.py` (FetchReachDense)
* Lunar Lander with continuous actions: `python ll_sac.py` (about half an hour)
* Settings of the experiments: `settings.py`
* Results: `python run_experiments.py && python make_table.py && python make_figures.py`
* Robot arm: simple policies `python fetch_baselines.py`, agents without the goal `python fetch_goal_hidden.py`, pictures `MUJOCO_GL=egl python render_fetch.py`
* Refresh the book's listings from the scripts: `python update_listings.py`
* Write the Colab notebook again from the scripts: `python make_colab.py`
* Tests (from the repository root): `python -m pytest chap08` (add `-m "not slow"` to skip the slow tests)

<a id="chapter-9"></a>

## Chapter 9: Model-Based Reinforcement Learning
Learns a model of the environment and uses it in three ways: for additional Q-learning updates (Dyna-Q, on Taxi and Frozen Lake), to plan actions with an ensemble of networks (Pendulum), and to train an agent on imagined sequences (a small Dreamer, on Pendulum with the velocity hidden).

**Notebook:** [`chap09_colab.ipynb`](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap09/chap09_colab.ipynb) (opens in Colab)

Needs the same packages as Chapter 6; no GPU. Run the scripts from the `chap09` folder:

* Dyna-Q with two kinds of model: `dynaq.py`
* Learned model (ensemble of networks) and planning with the cross-entropy method: `dynamics.py`, `planner.py`
* Small Dreamer for vector observations: `rssm.py` (world model) and `dreamer.py` (agent)
* Programs shown in the book: `taxi_dynaq.py`, `pendu_plan.py` and `pendu_dreamer.py`
* Settings of the experiments: `settings.py`
* Results: `python run_experiments.py && python make_table.py && python make_figures.py`
* Refresh the book's listings from the scripts: `python update_listings.py`
* Write the Colab notebook again from the scripts: `python make_colab.py`
* Tests (from the repository root): `python -m pytest chap09` (add `-m "not slow"` to skip the slow tests)

<a id="chapter-10"></a>

## Chapter 10: Imitation Learning and the Action-Chunking Transformer (ACT)
Learns from demonstrations instead of rewards. ACT predicts a chunk of several actions at once with a transformer. It is tested on Lunar Lander and on a simulated robot arm that picks up a cube. The LeRobot example at the end of the chapter needs a GPU for several hours and is not in the notebook.

**Notebook:** [`chap10_colab.ipynb`](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap10/chap10_colab.ipynb) (opens in Colab)

Needs the same packages as Chapter 8; no GPU. Run the scripts from the `chap10` folder:

* ACT: model, training, whole chunks and temporal ensembling: `act.py`
* Experts, demonstrations and evaluation: `experts.py`
* Programs shown in the book: `lander_act.py` and `pick_act.py`
* Settings of the experiments: `settings.py`
* Results: `python run_experiments.py && python make_table.py && python make_figures.py`
* How the episodes of failing policies end: `python failures.py`
* Refresh the book's listings from the scripts: `python update_listings.py`
* Write the Colab notebook again from the scripts: `python make_colab.py`
* Tests (from the repository root): `python -m pytest chap10` (add `-m "not slow"` to skip the slow tests)

<a id="chapter-11"></a>

## Chapter 11: Imitation Learning with Diffusion Policy
Implements Diffusion Policy with a transformer and with DDPM and DDIM sampling, and compares it with ACT. The new task is a point that can pass an obstacle on the left or on the right, so there are two good answers. The notebook runs the obstacle task and the robot arm of Chapter 10.

**Notebook:** [`chap11_colab.ipynb`](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap11/chap11_colab.ipynb) (opens in Colab)

Needs the same packages as Chapter 8; no GPU. The scripts use the transformer layers and the experts in `chap10`. Run them from the `chap11` folder:

* Diffusion Policy: noise schedule, network, training, DDPM and DDIM sampling, receding horizon control: `diffusion.py`
* Obstacle task with two good solutions, and its expert: `obstacle.py`
* Policies for comparison: `baselines.py` (and ACT from `chap10/act.py`)
* Programs shown in the book: `obstacle_dp.py` and `pick_dp.py`
* Settings of the experiments: `settings.py`
* Results: `python run_experiments.py && python latency.py && python sides.py && python controls.py && python make_table.py && python make_figures.py`
* Refresh the book's listings from the scripts: `python update_listings.py`
* Write the Colab notebook again from the scripts: `python make_colab.py`
* Tests (from the repository root): `python -m pytest chap11` (add `-m "not slow"` to skip the slow tests)

<a id="chapter-12"></a>

## Chapter 12: Reinforcement Learning from Human Feedback (RLHF)
Learns from comparisons: a simulated human says which of two episodes is better. The code clones demonstrations, trains a reward model from the comparisons, and improves the policy with PPO and a KL penalty, or directly with DPO. Because the human is a program, the results show both the learned reward and what the human really wants.

**Notebook:** [`chap12_colab.ipynb`](https://colab.research.google.com/github/swagatk/rl_book/blob/master/chap12/chap12_colab.ipynb) (opens in Colab)

Needs the same packages as Chapter 6; no GPU. Run the scripts from the `chap12` folder:

* The task, the simulated human and the demonstrations: `balance.py`
* Cloning, reward model, PPO with KL penalty and DPO: `rlhf.py`
* Programs shown in the book: `dpo_exact.py` and `cartpole_rlhf.py`
* Settings of the experiments: `settings.py`
* Results: `python run_experiments.py && python make_table.py && python make_figures.py`
* Refresh the book's listings from the scripts: `python update_listings.py`
* Write the Colab notebook again from the scripts: `python make_colab.py`
* Tests (from the repository root): `python -m pytest chap12` (add `-m "not slow"` to skip the slow tests)

## Building the PDF
The LaTeX source is in `latex/`. This needs pdflatex, bibtex, makeindex, makeglossaries and pythontex:

    cd latex && python build_leanpub.py --chapters 1 2 3 4 5 6 7 8 9 10 11 12 --appendices 1 2 3 --out rl_book_free.pdf

## Licence
The text and figures are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and the code under the MIT licence; see [`LICENSE`](LICENSE). Pixel art in the rendered Gymnasium figures belongs to its authors, credited in the captions.
