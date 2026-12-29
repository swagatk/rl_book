# Known issues in `rl_book` (free edition)

All twelve chapters of this free edition have been revised (Chapter 12, the last one, on 2026-12-27). This file lists the problems found in a review on 2026-12-07 of commit `3b0fda7`, so that readers know which listings and results to treat with caution. The sections about the chapters say when each chapter was revised; all their items are fixed. In the general sections, items marked **(fixed)** have been corrected. The other items there describe the first version and were not all checked again; in particular, the notation still differs between some chapters (Section 2).

## How the review was done

- Every chapter source was read in full: `latex/chap01.tex` to `latex/chap12.tex`, the three appendices (`app01–03.tex`), `main.tex`, `acronym.tex`, `custombook.sty`, `compile.sh`, `readme.md`, the `Dockerfile` and the devcontainer.
- **Code checks were static only.** **No listing or script was run** during the review, and no numbers come from new runs. Every output or score quoted below is copied from the book.
- Static checks that did run:
  - every `pygments` listing was extracted from the `.tex` files and parsed with Python 3.12's `ast` module;
  - every tracked `.py` file was parsed and run through `pyflakes` 3.2.0;
  - every `\cite` key was checked against `ref.bib`;
  - every `\includegraphics` path was checked on disk.
- The `.py` scripts were read selectively, with grep and targeted reads. The review checked whether the bugs found in the listings are also in the scripts that produced the book's figures. It did not cover all ~13 k lines of scripts line by line.
- Line numbers refer to the files at `3b0fda7`.

Severity tags: **[Breaks]** the listing will not run as printed · **[Wrong]** a mathematical, algorithmic or factual error · **[Results]** a printed result is inconsistent or cannot be produced by the code shown · **[Minor]** a typo, style or wording issue.

---

## 1. Chapter list, current titles and format

The book is a **LaTeX** project (`scrbook`, KOMA). Code listings are typeset with `pythontex`/`pygments`, and the build script is `latex/compile.sh`. The Python scripts are organised per chapter in `chapNN/` folders. There are **no Jupyter notebooks**: zero `.ipynb` files are tracked. `readme.md` is Markdown and indexes the code for chapters 2–8 only.

| # | Title in `chapNN.tex` (verbatim) | Lines | Code folder | Listings (fail to parse) | Notes |
|---|---|---|---|---|---|
| 1 | Introduction to Reinforcement Learning | 275 | – | 0 | Theory only; has an empty section and a TODO |
| 2 | Markov Decision Process and Dynamic Programming | 803 | `chap02/` (4 scripts) | 6 (2) | |
| 3 | Monte Carlo Simulation for Reinforcement Learning | 802 | `chap03/` (4) | 6 (2) | |
| 4 | Temporal Difference Learning | 541 | `chap04/` (2) | 6 (0) | |
| 5 | Deep Q Network | 1563 | `chap05/` (10) | 15 (7) | |
| 6 | Policy Gradient Methods | 2196 | `chap06/` (9) | 17 (3) | Covers REINFORCE, DDPG, TRPO and PPO |
| 7 | Actor-Critic Models | 1390 | `chap07/` (13) | 14 (6) | |
| 8 | Soft Actor-Critic: A Maximum Entropy Reinforcement Learning Algorithm | 1259 | `chap08/` (7) | 10 (1) | |
| 9 | Model-Based Reinforcement Learning | 246 | `chap09/` (6) | 0 | **No code in the text**, although Dyna-Q and DreamerV1 scripts and plots exist (**fixed**) |
| 10 | Imitation Learning and the Action-Chunking Transformer (ACT) | 1033 | `chap10/` (2 + mp4) | 9 (0) | Includes a LeRobot (PyTorch) CLI section (scripts replaced, **fixed**) |
| 11 | Imitation Learning with Diffusion Policy | 941 | `chap11/` (1 + mp4) | 9 (1) | Script and video replaced (**fixed**) |
| 12 | Reinforcement Learning from Human Feedback (RLHF) | 721 | `chap12/` (1) | 5 (0) | |
| A | Basics of Probability \& Statistics | 74 | – | – | |
| B | Derivations related to DDPM | 185 | – | – | |
| C | Understanding Kullback-Leibler (KL) Divergence | 101 | – | – | |

Book title in `main.tex`: *Deep Reinforcement Learning — A Practical Programming Handbook*. Title in `readme.md`: *Deep Reinforcement Learning with Tensorflow 2.x*.

**Listings parse check: 22 of 97 listings fail to parse.** All 61 tracked `.py` scripts parse.

### Format and repository issues

- **Listings are hand-copied, not included from the scripts.** They are pasted into `.tex` rather than `\inputpygments`'d from `chapNN/*.py`, so they have drifted from the scripts. For example, the Taxi listing (ch. 4) passes `is_slippery=False`, which no script does. Listings also refer to names that exist in neither place (`REINFORCEAgent2`, `val_step`, `agent.save_weights`).
- **Build artefacts are committed:** `main.aux/.toc/.bbl/.log/.idx/.acn/...`, `pythontex-files-main/*.pkl`, and `chap03/__pycache__/*.pyc` (**removed**). Binary videos are also tracked: `test.mp4`, `chap10/*.mp4` (**removed**) and `chap11/*.mp4` (**removed**).
- **`main.log` is stale.** It is dated 30 Jul, but `chap12.tex` was edited on 31 Jul. The log shows no undefined references, but it does not reflect the current source.
- **Stray, unrelated files** (the Chrome-killing script and the two mouse-mover scripts have been removed **(fixed)**):
  - `chap05/mouse_wiggler.py` and `utils/mouse_wiggle.py` (pyautogui mouse movers);
  - `chap05/kill_script.bash`, which **kills every running Chrome process**;
  - `chap09/images/dreamerv1.py` (a script inside an image folder; removed **(fixed)**);
  - `chap07/test_fetch.py` (removed **(fixed)**);
  - `chap07/ll_a3c _v2.py`, whose name contains a space (removed **(fixed)**).
- **Hard-coded paths:** `sys.path.append("/Share/rl_book/chap05|06")` in `chap07/ll_ac.py`, `ll_a2c.py`, `ll_a2c_v2.py` (**fixed**), `chap08/sac.py` and `sac2.py` (**fixed**).
- **No dependency pinning.** The `Dockerfile` copies a `requirements.txt` that does not exist. It also has a trailing space after a line-continuation `\`, runs `usermod -aG sudo app` for a user that was never created, and has a broken `CMD` quote. No versions of Gymnasium, TF, TFP or Keras are recorded anywhere, so none of the printed outputs can be traced to package versions.
- **`readme.md` is out of date.** It stops at chapter 8 and still lists `LunarLander-v2` and `pip install gymnasium[accept-rom-license]`.
- **Code with no matching text:**
  - `chap05/atari_d3qn.py` and `lunarlander_dqn.py`. D3QN is defined in `acronym.tex` but never discussed.
  - All of `chap09/` (`dynaq.py`, `dreamerv1.py`, the Cheetah, Reacher and LunarLander Dreamer scripts), and the plots `chap09/images/dyna_q_*.png` (**fixed**: the chapter now has code, and the old Dreamer scripts were removed).
- **Framework.** The book is TensorFlow throughout, apart from ch. 10's LeRobot section, which drives a PyTorch library through its CLI. That is acceptable as an external tool, but it should say so explicitly. No `torch` imports exist in the scripts.

---

## 2. Notation that is inconsistent across chapters

| Concept | Variants found (chapter) | Suggestion |
|---|---|---|
| Reward index | $r_{t+1}=R(s_t,a_t)$ (2, 6); $r_t$ in the tuple $(s_t,a_t,r_t,s_{t+1})$ (5, 6 alg., 7 alg.); $R_{t+1}$ (7, 9); $r(s_t,a_t)$ (8); mixed $r_t$/$r_{t+1}$ within ch. 7 Alg. `alg:a2c` | Pick one convention (Sutton & Barto's $R_{t+1}$ or $r_t$) and state it in ch. 2 |
| Random variables vs values | $S_t,A_t,R_{t+1}$ (3 alg., 7, 9); $s_t,a_t,r$ (2, 4, 5, 6) | Choose one; if you keep both, explain the capital-for-random-variable rule |
| Value functions | $V^\pi$ and $V_\pi$ in the same equation (ch. 1 eq. `be_value_fn`; ch. 2 eq. `v_part2`; **fixed**); $V(s;w)$ and $V_w(s)$ (7); $V_\phi$ (6, 12); $V_\psi$ (9); $Q^\pi$ vs $Q_\pi$ (6 TRPO) | $V^\pi, Q^\pi$ for true values; $V_\phi, Q_\phi$ for approximators |
| Critic / value parameters | $\phi$ (6, 8); $w$ (7); $\psi$ (9 value net, 12 reward model); ch. 9 also uses $\phi$ for the **actor** $\pi_\phi$ | Actor $\theta$, critic $\phi$, reward model $\psi$, everywhere |
| Target-network parameters | $\theta'$, $Q'$ (5); $\theta_{\text{targ}}$, $\phi_{\text{targ}}$ (6); $\phi^{\text{target}}$ and $Q'_\phi$ (8) | One notation, e.g. $\bar\phi$ |
| Polyak averaging | $\theta'=\tau\theta+(1-\tau)\theta'$, so $\tau$ weights the online net (5, and all code `tau`); $\phi_{\text{targ}}\leftarrow\rho\phi_{\text{targ}}+(1-\rho)\phi$, so $\rho$ weights the target (6, 8; `polyak=0.995` in SAC code); ch. 6 eq. `pa` line 636 contains the typo $\theta\phi_{\text{targ}}$ | One symbol and one direction |
| Policy | $\pi(a\mid s;\theta)$, $\pi_\theta(a\mid s)$, $\pi(s)$, $\pi(s,a)$ (2), $\mu_\theta(s)$ for deterministic policies; the DDPG algorithm (6) writes $\pi_\theta(s)$ for the deterministic actor; generic AC (6 §`ac_model`) uses $\mu_\theta$ | $\pi_\theta(a\mid s)$ for stochastic, $\mu_\theta(s)$ for deterministic |
| Return | $G_t=\sum_k\gamma^k r_{t+k+1}$ (2); $G_t=\sum_{t'=t+1}^T\gamma^{t'-1}r_{t'}$ (6, discounted from episode start, not from $t$); $G(t)$ (6 text); ch. 3 code uses `gamma**i` with the absolute index | Use the ch. 2 definition everywhere |
| $\alpha$ | learning rate (3, 4, 6, 7); SAC temperature (8); diffusion $\alpha_k=1-\beta_k$ (11) | Use $\eta$ for learning rates |
| $\beta$ | entropy coefficient (7); KL penalty (6, 12); diffusion noise schedule (11); KL weight (10); PER uses $b$ | Rename the entropy weight (ch. 6 already uses $c_2$) |
| Entropy weight | $c_2$ (6); $\beta$ (7); $\alpha$ (8); `entropy_coeff` (code) | One symbol |
| $\epsilon$ | exploration rate (3–5); PPO clip (6); TRPO $\max\lvert A\rvert$ (6); Gaussian noise (8, 10, 11); PER constant $e$ (5) | Separate symbols |
| $\rho$ | discounted state visitation (6 TRPO, 8, App. A); Polyak coefficient (6, 8) | Keep $\rho$ for visitation |
| $\sigma$ | trajectory segment **and** sigmoid in the same equation (12, eqs. `btmodel`/`bt_model`); standard deviation (8, 10) | Use $\tau$ or $\zeta$ for segments |
| $\delta$ | TD error (6, 7); trust-region radius (6); ch. 6 also calls the TD error a "**time-delay** error" (lines 569, 650, 1601) | "Temporal-difference error" |
| $\tau$ | trajectory (6); Polyak rate (5 and all code) | |
| $k$ / $t$ | MC/PPO iteration (3, 6); chunk size (10); diffusion step (11); in ch. 11 code `t` is the diffusion step while the text uses $k$ for diffusion and $t$ for time | |
| Chunk length | $k$ (10) vs $T_p$ (11) | One symbol for both IL chapters |
| Observation | $s_t$ (10) vs $o_t$, $\mathbf{O}_t$ (9, 11) for the same LunarLander state | |
| Sets and buffers | $S,A$ (9; ch. 1 now uses $\mathscr{S},\mathscr{A}$) vs $\mathscr{S},\mathscr{A},\mathscr{R}$ (2, 3); buffer $R$ (5), $\mathscr{D}$ (6), $\mathcal{D}$ and $D$ (8) | |
| Expectation | `\mathbb{E}`, the `\E` macro, and a plain $E$ (ch. 2 line 155, **fixed**) | Always use the macro |
| KL direction | $D_{KL}(\pi_{\text{old}}\Vert\pi_\theta)$ (6 TRPO/PPO) vs $D_{KL}(\pi_\theta\Vert\pi_{\text{old}})$ (App. C applications); $D_{KL}(\pi,\tilde\pi)$ with a comma (6) | |
| Updates | "=" used as assignment (3, 4, 5, e.g. $Q(s,a)=Q(s,a)+\alpha(\cdot)$) vs $\leftarrow$ (6 onwards) | $\leftarrow$ |
| Display maths | numbered `equation` (1–8) vs unnumbered `$$…$$` (9–12, App. B, C), which cannot be cross-referenced | `equation`/`align` |
| Diffusion time | $k=0$ clean, $k=K$ noise (11, App. B). The project convention for **flow matching** is $t=0$ noise, $t=1$ data. Both are standard, but they run in opposite directions | Add a note in ch. 11 so a later flow-matching chapter does not confuse readers |
| Environment names | `LunarLander-v2` (6), `LunarLander-v3` (7), `LunarLanderContinuous-v3`, "LunarLander-V3-Continuous", "LunarLanderV3-Continuous", "LunarLander-v2-Continuous"; `Cartpole-v0` / `CartPole-v0` | Use the exact Gymnasium IDs |
| Terms | Monte Carlo / Monte-Carlo; "Priority" vs "Prioritised" Experience Replay (Schaul et al. use *Prioritized*); RLHF expanded as "with" in `acronym.tex` but "from" in the ch. 12 title | |
| Spelling | Mostly American (optimization, behavior, normalize, modeling); "behaviour" appears in ch. 3–4. The house style is **British English** | |

---

## 3. Broken or out-of-date code

### 3.1 Cross-cutting issues (affect several chapters and the reported results)

1. **[Results] Gymnasium time-limit truncation is ignored in chapters 2–7.** Listings and scripts unpack `next_state, reward, done, _, _ = env.step(a)` or `done, info, _`. Only `terminated` ends the episode, so `TimeLimit` truncation is never seen and episodes run past the environment's limit. Grep finds this pattern in 22 scripts across `chap02`–`chap07`. Printed results that exceed the environment's maximum, which suggests episodes ran past the time limit:
   - **ch. 5** `CartPole-v0` (limit 200 steps): "ep reward:726", "avg ep reward:479.54".
   - **ch. 6** REINFORCE on `CartPole-v0`: "score: 1184.00, avg100score: 1374.06".
   - **ch. 7** naive AC on `CartPole-v1` (limit 500): "Best score:863.0". **(fixed: ch. 7 now counts truncation)**
   - **ch. 2** Taxi random policy: "Mean episodic steps: 2428.1" (limit 200). **(fixed: ch. 2 now counts truncation)**
   - **ch. 4** SARSA on Taxi: "avg reward −1849". **(fixed: ch. 4 now counts truncation)**

   The "solved" claims built on these numbers need re-running after the fix. Chapters 8–12 handle `truncated` correctly.
2. **[Breaks] Indentation was lost when listings were pasted.** The following are flattened to one indent level, or mix tabs and spaces: ch. 5 `SumTree`, `STBuffer`, `DQNPERAgent`, the MountainCar `train()` and the CartPole main block; ch. 7 `Actor`; ch. 11 `main()` (**fixed**).
3. **[Breaks] Backslash followed by a space**, which is a `SyntaxError`, at ch. 2 lines 366 and 567 (**fixed**) and ch. 7 line 1226. Several f-strings are split across lines without being closed (ch. 7 lines 342, 729, 1173, 1250).
4. **[Breaks] Calls to undefined helpers or arguments:**
   - `file.close()` with no `file` (5 `train`, 6 `train_agent_for_env`, 6 `solve_problem`);
   - `agent.save_weights()`, never defined in the printed classes (6 PPO, 7 AC/A2C, 8 SAC);
   - `total_steps` undefined (6 DDPG);
   - `wandb_log`, `max_score`, `min_score`, `ep_max_steps` passed to functions that do not accept them (6, 7, 8);
   - `SAC2` global undefined (8);
   - `val_step` undefined and `wandb.init(.. )` (11, **fixed**).
5. **[Out of date] Gymnasium 1.x changes:**
   - `LunarLander-v2` was removed in favour of `-v3` (ch. 6 text and `chap06/lunarlander_*.py`).
   - `CartPole-v0` is deprecated (5, 6).
   - `pip install gymnasium[accept-rom-license]` is obsolete: ROMs now ship with `ale-py`, and `gym.register_envs(ale_py)` is needed (5, readme).
   - `from gym.spaces import Box` imports the legacy `gym` package (ch. 5 FrameStack listing).
   - The custom `FrameStack` returns the old 4-tuple `step`/1-tuple `reset` API and clashes with Gymnasium's own `FrameStack`, now `FrameStackObservation`.
6. **[Out of date] Keras 3 / TF 2.16+:**
   - `Dense(..., input_shape=...)` is deprecated (5);
   - `import keras` is mixed with `tf.keras` (5);
   - `model.trainable_variables.append(logstd)` has no effect, because the property returns a new list each time. **The PPO log-std is therefore never trained** (6 listing and `chap06/ppo.py:41`).
7. **[Results] Reproducibility.** Seeds are set in only 7 scripts, mostly ch. 7 A3C and ch. 10–11. Every comparison in the book is a single run with no seeds or confidence intervals: DQN vs DQN+PER (5), A2C vs A3C (7), SAC vs SAC2 (8), ACT vs DP (11). No package versions are recorded.

### 3.2 Per-chapter findings

**Chapter 1** (revised on 2026-12-10; all items below are fixed)
- **(fixed)** [Wrong] "SARSA is a **model-based** RL algorithm that learns a table of state-action-reward-state (SARS) values". SARSA is model-free, and the acronym is State-Action-Reward-State-Action (ch. 4 says so).
- **(fixed)** [Wrong] The history says Q-learning was developed in the 1950s by "John McCain and Paul Werbos", citing `haney2020applied`, a law-review article on AI in warfare. Q-learning is due to Watkins (1989); Watkins & Dayan (1992).
- **(fixed)** [Wrong] AlphaGo vs Lee Sedol (2016) cites `silver2017mastering`, which is the AlphaGo **Zero** paper.
- **(fixed)** [Wrong] "In the 2000s … deep reinforcement learning algorithms": deep RL took off from 2013–15 (DQN).
- **(fixed)** [Wrong] $P(s\mid s,a)$ should be $P(s'\mid s,a)$.
- **(fixed)** [Wrong] Eq. `be_value_fn` mixes $V^\pi$ and $V_\pi$.
- **(fixed)** [Minor] Empty section "Types of RL Environment"; a red "Need to be better explained" TODO; claims that value-based methods "are more sample efficient and more stable" have no support.

**Chapter 2** (revised on 2026-12-10; all items below are fixed)
- **(fixed)** [Wrong] Eq. `be_value` (line 162) ends with $V^\pi(s)$; it should be $V^\pi(s_{t+1})$.
- **(fixed)** [Wrong] Eq. `prs` sums over $s$ instead of $s'$. Eq. `v_part1` has `s' in` (the backslash before `in` is missing).
- **(fixed)** [Wrong] Eq. `be_q_func_3` omits $\pi(a'\mid s')$ in $\sum_{a'}Q(s',a')$. The text flags it as "Need to check this!!".
- **(fixed)** [Wrong] Line 37: `$S, A \textrm{R}$` is garbled.
- **(fixed)** [Wrong] Lines 62–64 say $\gamma=1$ makes future rewards "more important than" immediate ones. It makes them equally important.
- **(fixed)** [Breaks] Lines 366 and 567: backslash plus space. The `train_and_validate` methods use the global `env` instead of `self.env`. `PolicyIterationAgent.evaluate_policy` uses the global `env.P`. Listing `lst:random` lacks `import numpy`.
- **(fixed)** [Results] The Taxi listing (line 775) calls `agent.train_and_validate()` (the policy-iteration agent) under "Value Iteration". The printed "Value-iteration converged at iteration # 3325" cannot come from this code.
- **(fixed)** [Results] The text says "solve the problem at least 8 times out of 10 … 80%", but the printed policy-iteration result is 1.0.
- The chapter was also brought up to date for Gymnasium 1.3+ (`Taxi-v4`, `env.unwrapped.P`). The Bellman backups now stop at terminal transitions, and evaluation counts time-limit truncation. Every listing is now an excerpt of a script in `chap02/` (`update_listings.py`; tests in `test_book_listings.py`). The printed outputs and Table `tab:dp_results` are generated from 1000 seeded episodes per method, with confidence intervals (`run_experiments.py`, `make_table.py`; provenance in `chap02/results/dp_results.json`).

**Chapter 3** (revised on 2026-12-18; all items below are fixed)
- **(fixed)** [Wrong] **The return is computed incorrectly** everywhere. Code: `G += gamma**i * reward` while iterating backwards, and `returns += r * gamma**t`. This discounts by the absolute time index instead of $G\leftarrow r+\gamma G$. Eq. `mcup1` conflates episode index and discount power. It is also in `chap03/mc_prediction.py:68,84` and `mc_control.py:52`.
- **(fixed)** [Wrong] **Epsilon never decays** in MC control: `self.epsilon = max(epsilon*decay, …)` writes to an attribute, but the local `epsilon` passed to `generate_episode` stays 1.0. The learned policy, and Fig. `mcc_vp`, therefore come from a purely random behaviour policy. This also affects `chap03/mc_control.py:69`.
- **(fixed)** [Wrong] `Q[state, :]` on a `defaultdict` keyed by tuples. `ep_decay` is unused. `__delete__` is not a destructor (it should be `__del__`). `gym` is not imported in the MC control listing.
- **(fixed)** [Wrong] The text says first-visit MC "can be biased" and every-visit "is less biased". It is the other way round: first-visit is unbiased; every-visit is biased but consistent. The text now follows Sutton & Barto (2018, Section 5.1): first-visit averages are unbiased, and both converge.
- **(fixed)** [Wrong] The "alternative" first-visit listing `lst:fvmc_2` matches on state only, and updates on every occurrence, so it is not first-visit.
- **(fixed)** [Wrong] Algorithm `fvmcc` loops `t ← 0 to num_episodes`; it should loop to $T-1$. The circle test $x^2+y^2\le r$ should use $r^2$.
- **(fixed)** [Breaks] `update_Q_first_visit` is dedented out of the class (line 374). `plot_blackjack_policy` has a 1-space indent (line 474). `sys` is not imported. `generate_episode` uses the global `env`. The output tuple label `info` is actually `truncated`.

- The chapter now uses `Blackjack-v1` with the plain rules (`natural=False, sab=False`, passed explicitly because Gymnasium registers `sab=True`), described correctly (infinite deck, dealer draws to 17, a natural counts like any other 21). Every listing is an excerpt of a script in `chap03/` (`update_listings.py`; tests in `test_listings.py`). `blackjack_exact.py` computes exact values from the rules by dynamic programming; it is used only to check Monte Carlo prediction and to evaluate the learned policies exactly. Monte Carlo control is run with five independently seeded runs (`run_experiments.py`, `make_table.py`, `make_figures.py`; provenance in `chap03/results/mc_results.json`). `mc_control_2.py`, a duplicate of `mc_control.py` with the same bugs, was removed.

**Chapter 4** (revised on 2026-12-18; all items below are fixed)
- **(fixed)** [Breaks] `gym.make('Taxi-v3', is_slippery=False)` raises `TypeError`: Taxi has no such argument. The listing caption for Taxi says "Frozen Lake".
- **(fixed)** [Wrong] The ε-greedy policy only exploits when `max(Q[s]) > 0`. In Taxi, which has negative rewards, it keeps acting **randomly even at ε = 0** in validation. This is also in `chap04/qlearn.py:32` and `sarsa.py:32`. Together with ignored truncation, it probably explains SARSA's "Test: −409.2".
- **(fixed)** [Wrong] The comparison section claims Q-learning "implicitly encourages exploration" and that SARSA "offers better guarantees of convergence". The exploration claim is incorrect; the convergence claim needs qualifying.
- **(fixed)** [Minor] Printed "Test:Average…" does not match the code's print string.
- No bootstrap after termination, but bootstrap after truncation; Taxi-v4; random tie-breaking. SARSA's results now come from the corrected code: on Taxi both algorithms deliver the passenger in every evaluation episode, and Q-learning matches value iteration's return. Both are trained with ten seeds and evaluated on the same 1000 seeded episodes as Chapter 2 (`run_experiments.py`, `make_table.py`, `make_figures.py`; provenance in `chap04/results/td_results.json`). Every listing is an excerpt of a script in `chap04/`.

**Chapter 5** (revised on 2026-12-22; all items below are fixed)
- **(fixed)** [Breaks] 7 of 15 listings fail to parse:
  - `class DQNAgent()` has no colon;
  - the CartPole main block is mis-indented;
  - `SumTree`, `STBuffer` and `DQNPERAgent` are flattened;
  - `super().__init__(...` has an unclosed parenthesis;
  - MountainCar `train` has an unterminated string at line 1080.
- **(fixed)** [Breaks] `get_target_q_value` uses `q_value_ns`, then `q_values_ns`, so the DQN branch raises `NameError`. `update_target_model` and `get_action` are `pass` stubs, and the Polyak update is never shown.
- **(fixed)** [Wrong] Eq. `target_q_value` uses $\arg\max_{a_t}Q(s_t,a_t)$; it should be $\arg\max_a Q(s_{t+1},a)$. Eq. `ddqn_loss` is missing the square. Polyak averaging is presented as part of Double DQN; van Hasselt et al. use periodic copies.
- **(fixed)** [Wrong] PER:
  - "if $a=1$, samples with highest priorities are only selected": $a=1$ means proportional sampling.
  - **Importance-sampling weights are multiplied into the stored priorities** instead of scaling the loss, and they are computed from batch-only probabilities (`STBuffer.batch_update`; also `chap05/buffer.py:197–215`).
  - The weights are never applied to the TD loss.
- **(fixed)** [Wrong] MountainCar: actions are listed as "left (0), don't accelerate **(0)**, right (2)". The shaped reward *replaces* the environment reward with |Δx| and |v| and calls velocity "acceleration". CartPole's limit is "±2.4 **cm**" (the units are not cm).
- **(fixed)** [Results] The CartPole-v0 output exceeds the 200-step limit (see §3.1). The "avg ep reward" jumps from 31.9 at e80 to 235.5 at e100.
- **(fixed)** [Out of date] See §3.1: the Atari install line, `gym.spaces`, FrameStack and Keras `input_shape`. `numpy` is not imported in the FrameStack listing.
- The chapter was rewritten. DQN now has a target network from the start, and Double DQN changes only the target. The code is new: transitions store `terminated` only, epsilon decays per step, and the networks are compiled. MountainCar uses potential-based reward shaping, which keeps the optimal policy, and results are reported with the original reward. Atari uses Gymnasium's own wrappers; the Ms. Pac-Man screenshot was removed because the art belongs to a third party. Results come from several training seeds, evaluated on 100 seeded episodes (30 for Atari) (`run_experiments.py`, `make_table.py`, `make_figures.py`; provenance in `chap05/results/dqn_results.json`). Every listing is an excerpt of a script in `chap05/`. `atari_d3qn.py` and `lunarlander_dqn.py` were brought up to date; the dueling network is described briefly in the text.

**Chapter 6** (revised on 2026-12-22; all items below are fixed)
- **(fixed)** [Wrong] REINFORCE `calculate_return` multiplies every reward by a single γ, not $\gamma^{k-t}$. This is also in `chap06/reinforce.py:66`.
- **(fixed)** [Wrong] Derivation: eq. `grad_p` and eq. `p_grad_3` write $\nabla_\theta P$ where $\nabla_\theta\log P$ is meant. $G_t=\sum_{t'=t+1}^T$ has no summand. Discounting is $\gamma^{t'-1}$ (from episode start).
- **(fixed)** [Wrong] **DDPG critic target uses `actor(states, target=True)`; it should use `next_states`.** This is also in `chap06/ddpg.py:187`, so the Pendulum results come from this bug.
  - The critic builds its input with the global `action_size`.
  - The actor optimiser ignores `learning_rate`.
  - The OU noise is hard-wired to 1-D.
  - The pendulum reward in Table `pendu_param` is missing the minus sign: it should be $-(\theta^2+0.1\dot\theta^2+0.001a^2)$.
  - Obs shape is given as "(3,1)"; it is (3,).
- **(fixed)** [Wrong] The TRPO motivation frames TRPO as *safe exploration* (autonomous-vehicle example). TRPO bounds the policy-update size for monotonic improvement. Also: "Kullbach", `$delta$`, `\tilde{pi}`, $\rho\theta_{\text{old}}$ (should be $\rho_{\theta_{\text{old}}}$), and $L_{\theta_{\text{old}}(\theta)}$.
- **(fixed)** [Wrong] PPO:
  - "penalty method updates the **entropy** coefficient β": β is the KL coefficient.
  - The text says PPO "converts the constraint into a penalty", which is true only of the KL variant.
  - The clip loss subtracts a numpy `c_loss` (no gradient).
  - Multi-dimensional ratios are averaged instead of summing log-probs.
  - Forced `done` at `max_steps` is not written to `dones`, so GAE leaks across episodes.
  - `logstd` is never trained (§3.1).
- **(fixed)** [Breaks] `def` is missing before `ppo_train(` (line 1997). `batch_size=200],` (line 2057). Leading space before `CFG` (2145). `ppo_agent` is undefined, and `epochs=CFG['batch_size']` gives 200 epochs (LunarLander listing). `REINFORCEAgent2` and `self.alpha` are undefined.
- **(fixed)** [Results] **The PPO Pendulum output cannot come from the printed code.** It is called with `stop_score=200`; Pendulum returns are ≤ 0, so the stop condition can never trigger. Yet the output ends "Problem is solved in 15 seasons" at a season score of −224.16. The text says "average of last 100 episodes exceeds −200", which the output does not show.
- **(fixed)** [Results] The REINFORCE CartPole-v0 scores exceed the 200-step limit (§3.1).
- **(fixed)** [Minor] The LunarLander-PPO section has no prose. `\footnotetext` is used for the wandb URL. The summary references `eq:mcup2` for REINFORCE.
- The chapter was rewritten, with a corrected and shorter derivation of the policy gradient, baselines, and the time-limit handling in GAE. TensorFlow Probability is no longer needed. REINFORCE has an optional learned baseline. Environments are `CartPole-v1`, `Pendulum-v1` and `LunarLander-v3`. Every method gets a fixed number of environment steps, and results come from several training seeds (`run_experiments.py`, `make_table.py`, `make_figures.py`; provenance in `chap06/results/pg_results.json`). Tests check the gradients, the DDPG target, GAE, the KL divergence and the training of `log_std` against known answers. Every listing is an excerpt of a script in `chap06/`.

**Chapter 7** (revised on 2026-12-24; all items below are fixed)
- **(fixed)** [Breaks] 6 of 14 listings fail:
  - the `Actor` has tab/space mix and an unindented `if` body;
  - unterminated f-strings (342, 1173, 1250);
  - `/` starts a continuation line (576);
  - an `if … and` line break (714);
  - backslash plus space (1226).
- **(fixed)** [Breaks] A2C API mismatch: `A2CAgent.train` takes 5 arguments, but `a2c_train` calls it with 3. Listing `tde_dr` redefines `A2CAgent` with `def init`. `os` is not imported in A3C. `run_workers` passes 12 positional arguments to `worker`, which accepts 11, so it raises `TypeError`.
- **(fixed)** [Wrong] The default `Critic` ends in `Dense(1, activation='relu')`, so $V(s)\ge 0$. That is wrong for LunarLander-type negative returns. This is also in `chap07/actor_critic.py:78`, `a2c.py:112` and `a2c_v2.py:79`; the LunarLander scripts pass their own linear critic.
- **(fixed)** [Wrong] **A2C critic loss is the mean square of the *normalised* advantages.** It is ≈ 1 by construction and carries no value-learning signal (`compute_advantages` plus `critic_loss`; also `chap07/a2c_v2.py:164,187`).
- **(fixed)** [Wrong] TD targets are not wrapped in `stop_gradient`.
- **(fixed)** [Wrong] The A3C implementation averages gradients synchronously in the parent process, so it is closer to batched A2C with stale workers than to Mnih et al.'s A3C. A3C is cited to `sewak2019actor` (a book chapter) instead of Mnih et al. (2016). The summary says A2C "synchronizes experience collection across multiple environments", but the implementation uses one environment.
- **(fixed)** [Results] LunarLander naive-AC output was a placeholder: "provide console output".
- **(fixed)** [Results] A2C LunarLander: the text says the avg100 "reaches around 0 after about 1500 episodes", but the output up to e900 shows ≈ −130.
- **(fixed)** [Results] The CartPole-v1 output format ("Model Saved!") differs from the code's print, and the scores exceed 500 (§3.1).
- **(fixed)** [Results] "A3C clearly outperforms A2C" compares 20 workers against 1 per episode index, with one run each.
- The chapter was rewritten. The one-step actor-critic, A2C and A3C share the same conventions: linear critic output, constant targets, separate handling of terminated and truncated episodes, and a fixed number of environment steps. A2C now uses several environments and n-step returns. A3C is asynchronous: worker processes update weights in shared memory (`chap07/a3c.py`) without waiting for each other. TensorFlow Probability is no longer needed. Results come from several training seeds (`run_experiments.py`, `make_table.py`, `make_figures.py`; provenance in `chap07/results/ac_results.json`). Tests check the gradients, the n-step returns, the shared Adam optimiser against Keras, and the handling of the last state of an episode. `a2c_v2.py`, `a3c_v2.py`, `cp_a2c.py`, `ll_ac.py`, `ll_a2c_v2.py`, `ll_a3c _v2.py` and `test_fetch.py` were removed.

**Chapter 8** (revised on 2026-12-24; all items below are fixed)
- **(fixed)** [Wrong] **SAC2's value-network target is computed at the next state and regressed onto $V(s)$.** It should be $\mathbb{E}_{a\sim\pi(s)}[\min Q(s,a)-\alpha\log\pi(a\mid s)]$ at $s$. This is also in `chap08/sac2.py:264–272`, which produced the SAC2 figures and the "SAC2 performs better" claim.
- **(fixed)** [Wrong] In SAC2, `critic_1` is built with `learning_rate=self.actor_lr` (also `sac2.py:225`). The tanh log-prob correction ignores the `max_action` scale. `choose_action(evaluate=True)` still samples stochastically.
- **(fixed)** [Breaks] The SAC2 class contains `<other args ...>` and `<snip>` placeholders and `pass` stubs. `train_sac_agent` references `SAC2`, calls `agent.train(update_per_step=…)` and unpacks 3 values, but SAC2's `train()` takes no arguments and returns 4. The FetchReach and LunarLander mains pass keyword arguments `train_sac_agent` does not accept. FetchReach observations are dicts, but the loop passes them straight to the agent.
- **(fixed)** [Results] Fig. `pendu_sac2` is captioned "SAC2", but the listing imports `sac.SACAgent` (SAC). The text says "solved in about 100 episodes"; the output says 154.
- **(fixed)** [Minor] "soss functions", "LunarLanderContinous". The conclusion claims SAC "outperforms DDPG … outshines PPO" without citation.
- **(fixed)** [Wrong] Found during the revision: `chap08/fr_sac.py` gave the agent only the `observation` entry of FetchReach, without the goal, so the task could not be learned.
- **(fixed)** [Results] Found during the revision: "SAC2 performs better" was based on single runs. With the corrected code and five seeds, the value network brings no advantage.

**Chapter 9** (revised on 2026-12-25; all items below are fixed)
- **(fixed)** [Missing] No implementation, even though `chap09/` contains Dyna-Q and DreamerV1 code and two Dyna-Q plots.
- **(fixed)** [Wrong] The text says DreamerV2 matched Rainbow "requiring only a fraction of the environmental interactions". The DreamerV2 paper evaluates at the same 200 M-frame budget as Rainbow, so check this against the paper.
- **(fixed)** [Wrong] The explanation that discrete latents "restrict compounding small floating-point errors" is speculative. The RSSM equations show only the prior $p(z_t\mid h_t)$ and omit the posterior.
- **(fixed)** [Minor] Dyna (Sutton 1990) is mentioned without `\cite`. "Model exploitation" and "compounding covariate shift" are conflated. DreamerV1 is a `\subsection` while V2 and V3 are `\section`s.
- **(fixed)** [Wrong] Found during the revision: `chap09/lunarlander_dreamerv1.py` stored each observation with the action taken after it, although the world model needs the action before it.
- The chapter was rewritten with new, tested code: Dyna-Q, planning with a learned model, and a small Dreamer for vector observations. The old Dreamer scripts for Lunar Lander, Reacher and Cheetah were removed (they are still in the git history). The new agent was tested only on Pendulum and does not support environments with terminal states.

**Chapter 10** (revised on 2026-12-25; all items below are fixed)
- **(fixed)** [Wrong] Temporal ensembling weights: in Zhao et al. (2023), $w_i=\exp(-m\,i)$ with $w_0$ on the **oldest** prediction. The book and code index $i$ from the newest. Check this against the paper and state which convention is used.
- **(fixed)** [Wrong] Off-by-one: `range(num_steps - chunk_size)` and Alg. `act_train` "$t=1$ to $T-k$" drop the last valid start index. Episode tails are never trained because there is no padding.
- **(fixed)** [Wrong] Claims that need sources or softening:
  - chunking actions are "guaranteed to be internally coordinated and physically smooth";
  - "every millisecond" at 50–100 Hz;
  - "Prior to ACT … nearly impossible";
  - the task list (potato peeling, needle threading). Check this list against the ACT and Mobile ALOHA papers.
- **(fixed)** [Results] The LeRobot text says "about 100K iterations", but the command uses `--steps=80000`. It reports "average sum reward ≈ 180" while saying the success return is "4 points": per-step versus per-episode is not explained.
- **(fixed)** [Out of date] The LeRobot CLI (`python -m lerobot.scripts.lerobot_train`, `--policy.*` flags) changes often. Pin the LeRobot version or commit used. Zhao et al. (2023) is named without a `\cite`.
- **(fixed)** [Minor] Listing captions are duplicated: `act_eval` is captioned "temporal ensembler class", and `act_chunk` reuses the data-collection caption. "export demonstrations" should be "expert". The ACT class hard-codes `tanh` "to match LunarLander".
- **(fixed)** [Wrong] Found during the revision: the text said that a small KL weight makes the latent variable collapse. It is the opposite: a large weight does.
- **(fixed)** [Results] Found during the revision: all results came from single runs without seeds. `chap10/act.py` needed the package `panda-gym`, which the readme did not mention. Both scripts were replaced.

**Chapter 11** (revised on 2026-12-26; all items below are fixed)
- **(fixed)** [Wrong] **The implementation is single-step.** It has no action chunk ($T_p=1$), no observation history ($T_o=1$) and no receding-horizon execution: `evaluate_policy` denoises one action per environment step. The caption, the text and Alg. `dp_rhc` all describe RHC with chunks.
- **(fixed)** [Wrong] The sampler uses $\sigma_k^2=\beta_k$, but the text specifies the posterior variance $\tilde\beta_k$. Code indexes `t ∈ {0..K−1}`; the text uses $k\in\{1..K\}$.
- **(fixed)** [Wrong] Diffusion Policy is described as an "implicit policy" that "learns the joint energy landscape". Chi et al. contrast DP with implicit/energy-based policies (IBC); DP learns the score (gradient) of the action distribution.
- **(fixed)** [Breaks] Tab and 3-space indentation is mixed in `main()` (fails to parse). `val_step` is undefined. `wandb.init(.. )`. `dataclass` and `random` are not imported in the listing.
- **(fixed)** [Results] The comparison table and §"Inference latency" cite specific figures ("over 100 Hz on low-end edge GPUs", "10–20 Hz") without sources. "DP more stable and robust than ACT on this problem" rests on single runs.
- **(fixed)** [Minor] Caption "ID U-Net" should be "1D".
- **(fixed)** [Results] Found during the revision: the comparison with ACT came from single runs on one task, on which plain behavioural cloning is already perfect (see Chapter 10). The script was replaced, and the chapter now compares the methods on four tasks with five training seeds.

**Chapter 12** (revised on 2026-12-27; all items below are fixed)
- **(fixed)** [Wrong] "At the token/step level, the KL penalty term is computed **analytically** as $\log\pi_\theta/\pi_{\text{ref}}$": that is a single-sample estimate, not the analytic KL.
- **(fixed)** [Wrong] DPO is called "closed-form optimization step" and "convex cross-entropy training". The loss is not convex in network parameters, and DPO still needs iterative optimisation.
- **(fixed)** [Wrong] The comparison table lists "2 networks" for SAC; SAC uses ≥ 3.
- **(fixed)** [Wrong] The CartPole demo's reference policy is a **random** network, not an SFT policy. The "human preferences" are labels from a fixed heuristic controller, so the demo is close to supervised imitation of that heuristic. Say so.
- **(fixed)** [Wrong] $\sigma$ is used for both trajectory and sigmoid (§2). The Bradley–Terry model is cited to Firth (2005, an R package) rather than Bradley & Terry (1952). The boat-race example (OpenAI CoastRunners) has no citation.
- **(fixed)** [Results] The 500-step result comes from one run of 10 evaluation episodes with no seed set. "a few minutes on a commercial GPU laptop" is not measured anywhere in the code.
- **(fixed)** [Minor] "loosing" should be "losing"; "main stops" should be "main steps".
- **(fixed)** [Results] Found during the revision: the old demo could not show the main risk of RLHF, because nothing was measured except the return of CartPole itself. The new experiments have a simulated human with a hidden return, so the learned reward and the true one can be compared, with five training seeds. An independent review then found that the first version of the new results depended on the discount factor of PPO; both values are now shown.

**Appendices**
- A: "Bayesian Theorem of Conditional Probability" labels the product rule (**fixed**). $\rho_\pi(s,a)$ as defined sums to $1/(1-\gamma)$, so it is not a probability distribution unless multiplied by $(1-\gamma)$ (**fixed**: the text now says so).
- B: correct. Section title "Parameterized Mean **Updated**" (**fixed**). Squares of vectors are written as $(\mathbf{A})^2$ rather than as norms or inner products (**fixed**). Step 1 of §B.2 repeats §B.1.
- C: the KL direction in "Common Applications" (PPO/TRPO) differed from ch. 6 (**fixed**).

### 3.3 Bibliography

All cited keys exist in `ref.bib`. The chapter 1 history now cites Watkins & Dayan (1992), Silver et al. (2016) and Mnih et al. (2015), which were checked against OpenAlex **(fixed)**, and every figure file exists. The other entries were **not** verified the entries against external databases. The following look wrong for the claims they support (see the chapter notes): `sewak2019actor` (A3C; replaced by Mnih et al. (2016) **(fixed)**) and `firth2005bradley` (Bradley–Terry; replaced by Bradley & Terry (1952) **(fixed)**). `cadene2026lerobot` (arXiv 2602.22818) is unchecked.

---
