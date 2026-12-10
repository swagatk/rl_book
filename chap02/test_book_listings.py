"""
Check that every code listing in latex/chap02.tex is a verbatim excerpt of
a script in chap02/, and that the printed program outputs in the chapter
are what the demo scripts print now.
"""
import os
import re
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEX = os.path.join(ROOT, "latex", "chap02.tex")


def listings():
  text = open(TEX).read()
  return re.findall(r"\\begin\{pygments\}\[[^\]]*\]\{python\}\n(.*?)\n\s*\\end\{pygments\}",
                    text, flags=re.S)


def scripts():
  return {f: open(os.path.join(HERE, f)).read()
          for f in os.listdir(HERE) if f.endswith(".py")}


def test_chapter_has_listings():
  assert len(listings()) == 6


@pytest.mark.parametrize("index", range(6))
def test_listing_is_excerpt_of_a_script(index):
  block = listings()[index].rstrip()
  assert any(block in src for src in scripts().values()), block[:200]


@pytest.mark.parametrize("demo,output", [("frozenlake_demo.py", "chap02_frozenlake.out"),
                                         ("taxi_demo.py", "chap02_taxi.out")])
def test_printed_output_is_current(demo, output):
  fresh = subprocess.run([sys.executable, demo], cwd=HERE, capture_output=True,
                         text=True, check=True).stdout
  assert fresh == open(os.path.join(ROOT, "latex", "outputs", output)).read()


def test_listings_are_up_to_date():
  sys.path.insert(0, HERE)
  from update_listings import update
  text = open(TEX).read()
  assert update(text) == text, "run chap02/update_listings.py"


def test_listing_lines_fit_the_page():
  for block in listings():
    for line in block.splitlines():
      assert len(line) <= 70, line


def test_colab_notebook_is_up_to_date():
  sys.path.insert(0, HERE)
  import json
  from make_colab import notebook
  with open(os.path.join(HERE, "chap02_colab.ipynb")) as f:
    assert json.load(f) == json.loads(json.dumps(notebook())), "run chap02/make_colab.py"
