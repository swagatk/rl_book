"""
Draw two Blackjack states for Figure 3.2 from the cards the environment
actually dealt: (a) the state of Listing 3.2 (reset with seed 1), and
(b) the first seed whose opening hand has a usable ace and a sum below
21 (so the player still has a choice to make). The cards are
drawn as plain boxes, so the figure contains no third-party art. The
environment deals ranks only (1 to 10, with 10 for any ten-valued card).

Usage (from this folder):  python draw_states.py
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from mc_utils import make_env

FIG = "../latex/figures/chap03/"


def deal(seed):
  """The opening cards and observation after env.reset(seed=seed)."""
  env = make_env()
  state, _ = env.reset(seed=seed)
  game = env.unwrapped
  player, dealer = list(game.player), list(game.dealer)
  env.close()
  return player, dealer, tuple(int(x) for x in state)


def first_usable_ace_seed(start=0):
  """The smallest seed >= start whose opening hand has a usable ace and
  a sum below 21 (a natural leaves nothing to decide)."""
  seed = start
  while True:
    total, _, ace = deal(seed)[2]
    if ace == 1 and total < 21:
      return seed
    seed += 1


def rank(card):
  return "A" if card == 1 else str(card)


def draw_card(ax, x, y, label, hidden=False):
  ax.add_patch(FancyBboxPatch((x, y), 0.8, 1.1, boxstyle="round,pad=0.03",
                              facecolor="#9db4d0" if hidden else "white",
                              edgecolor="black", linewidth=1.2))
  if not hidden:
    ax.text(x + 0.4, y + 0.55, label, ha="center", va="center",
            fontsize=16, fontweight="bold")


def draw_state(ax, player, dealer, state, title):
  ax.set_xlim(-0.2, 3.0)
  ax.set_ylim(-1.0, 3.4)
  ax.set_aspect("equal")
  ax.axis("off")
  ax.text(0, 3.15, "Dealer", fontsize=11, va="center")
  draw_card(ax, 0, 1.75, rank(dealer[0]))
  draw_card(ax, 1, 1.75, "", hidden=True)       # face-down card
  ax.text(0, 1.35, "Player", fontsize=11, va="center")
  for i, card in enumerate(player):
    draw_card(ax, i, 0.0, rank(card))
  ax.text(0, -0.55, f"state = {state}", fontsize=11, family="monospace",
          va="center")
  ax.set_title(title, fontsize=11)


def main():
  ace_seed = first_usable_ace_seed()
  panels = [(1, "(a) seed 1"), (ace_seed, f"(b) seed {ace_seed}, usable ace")]
  fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.6))
  for ax, (seed, title) in zip(axes, panels):
    player, dealer, state = deal(seed)
    draw_state(ax, player, dealer, state, title)
    print(f"seed {seed}: player {player}, dealer shows {dealer[0]}, state {state}")
  fig.tight_layout()
  fig.savefig(FIG + "bj_states.png", dpi=150)
  print("Wrote", FIG + "bj_states.png")


if __name__ == "__main__":
  main()
