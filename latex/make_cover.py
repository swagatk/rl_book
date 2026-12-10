"""
Draw the cover of the free edition (2100 x 3000 px PNG, as Leanpub asks).

The artwork is the optimal value function and greedy policy of Frozen Lake,
computed by the value iteration code of Chapter 2 when this script runs.

Usage (from this folder):  python make_cover.py --out cover.png
Needs Pillow and the Inter Display fonts (fonts-inter on Debian/Ubuntu).
"""
import argparse
import pathlib
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chap02"))
from dp_utils import make_env                   # noqa: E402
from value_iteration import ValueIterationAgent  # noqa: E402

W, H = 2100, 3000
FONTS = pathlib.Path("/usr/share/fonts/opentype/inter")
NAVY_TOP, NAVY_BOTTOM = (13, 27, 46), (20, 41, 68)
AMBER = (242, 169, 59)
WHITE = (245, 247, 250)
GREY = (160, 174, 192)
HOLE = (8, 15, 26)
LOW, MID, HIGH = (36, 72, 112), (42, 157, 143), (233, 196, 106)   # value colour ramp


def font(weight, size):
  return ImageFont.truetype(str(FONTS / f"InterDisplay-{weight}.otf"), size)


def mix(a, b, t):
  return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def ramp(t):
  return mix(LOW, MID, t / 0.5) if t < 0.5 else mix(MID, HIGH, (t - 0.5) / 0.5)


def frozen_lake_solution():
  env = make_env("frozenlake")
  agent = ValueIterationAgent(env, gamma=0.99)
  value = agent.value_iteration()
  policy = agent.extract_policy(value)
  desc = env.unwrapped.desc.astype(str)
  env.close()
  return value.reshape(4, 4), policy.reshape(4, 4), desc


def arrow(draw, cx, cy, action, size, colour):
  # Frozen Lake actions: 0 left, 1 down, 2 right, 3 up
  dx, dy = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}[action]
  px, py = -dy, dx                        # perpendicular
  shaft, head, width = size * 0.42, size * 0.30, size * 0.09
  tail = (cx - dx * shaft, cy - dy * shaft)
  neck = (cx + dx * (shaft - head), cy + dy * (shaft - head))
  tip = (cx + dx * shaft, cy + dy * shaft)
  draw.line([tail, neck], fill=colour, width=int(width))
  draw.polygon([tip,
                (neck[0] + px * head * 0.75, neck[1] + py * head * 0.75),
                (neck[0] - px * head * 0.75, neck[1] - py * head * 0.75)], fill=colour)


def draw_cover(out):
  img = Image.new("RGB", (W, H))
  draw = ImageDraw.Draw(img)
  for y in range(H):                       # vertical gradient
    draw.line([(0, y), (W, y)], fill=mix(NAVY_TOP, NAVY_BOTTOM, y / H))

  left = 170
  # badge
  badge = font("SemiBold", 58)
  text = "FREE EDITION"
  bw = draw.textlength(text, font=badge)
  draw.rounded_rectangle([left, 200, left + bw + 80, 300], radius=50, fill=AMBER)
  draw.text((left + 40, 250), text, font=badge, fill=NAVY_TOP, anchor="lm")

  # title, framework line and subtitle
  title = font("Bold", 200)
  draw.text((left, 400), "Deep", font=title, fill=WHITE)
  draw.text((left, 620), "Reinforcement", font=title, fill=WHITE)
  draw.text((left, 840), "Learning", font=title, fill=WHITE)
  draw.text((left, 1090), "with TensorFlow 2", font=font("Light", 124), fill=AMBER)
  draw.line([(left, 1290), (left + 300, 1290)], fill=AMBER, width=8)
  draw.text((left, 1330), "A Practical Handbook", font=font("Regular", 86), fill=GREY)

  # artwork: optimal values and policy of Frozen Lake
  value, policy, desc = frozen_lake_solution()
  cell, gap = 240, 16
  grid = 4 * cell + 3 * gap
  x0, y0 = (W - grid) // 2, 1560
  vmax = value.max()
  small = font("Medium", 40)
  label = font("SemiBold", 54)
  for r in range(4):
    for c in range(4):
      x, y = x0 + c * (cell + gap), y0 + r * (cell + gap)
      box = [x, y, x + cell, y + cell]
      kind = desc[r][c]
      if kind == "H":
        draw.rounded_rectangle(box, radius=28, fill=HOLE, outline=(40, 60, 88), width=4)
        continue
      if kind == "G":
        draw.rounded_rectangle(box, radius=28, fill=AMBER)
        draw.text((x + cell / 2, y + cell / 2), "GOAL", font=label, fill=NAVY_TOP,
                  anchor="mm")
        continue
      draw.rounded_rectangle(box, radius=28, fill=ramp(value[r, c] / vmax))
      arrow(draw, x + cell / 2, y + cell / 2 - 14, int(policy[r, c]), cell * 0.62,
            WHITE)
      draw.text((x + cell / 2, y + cell - 34), f"{value[r, c]:.2f}", font=small,
                fill=WHITE, anchor="mm")
  draw.text((W / 2, y0 + grid + 60),
            "Optimal values and policy for Frozen Lake, computed by value iteration",
            font=font("Regular", 38), fill=GREY, anchor="mm")

  # author
  draw.text((W / 2, 2830), "Swagat Kumar", font=font("Medium", 96), fill=WHITE,
            anchor="mm")
  img.save(out)
  print(f"Wrote {out} ({W} x {H})")


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--out", default="cover.png")
  draw_cover(parser.parse_args().out)
