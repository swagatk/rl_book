"""
Build a PDF of selected chapters of the free edition for Leanpub
(Upload writing mode). Chapters and appendices keep the numbers they have
in the full book, and references to chapters that are not included yet
are numbered as in the full book, so the edition can grow chapter by
chapter.

Usage (from this folder):
  python build_leanpub.py --chapters 1 2 --appendices 1 --out rl_book_free.pdf
  python build_leanpub.py --chapters 2 --appendices 1 --out chapter02.pdf

Needs pdflatex, bibtex, makeindex, makeglossaries and pythontex
(the same tools as compile.sh). Builds in a temporary folder; nothing in
this folder is changed except the output PDF.
"""
import argparse
import os
import pathlib
import re
import shutil
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
JOB = "leanpub"
ALL_CHAPTERS = set(range(1, 13))
ALL_APPENDICES = {1, 2, 3}
ABOUT = re.compile(r"\\addchap\{About this Edition\}.*?(?=%% Table of Contents)", re.S)
REF = re.compile(r"\\(?:ref|eqref|cref|Cref|autoref|pageref)\{([^}]*)\}")
LABEL = re.compile(r"\\label\{([^}]*)\}")


def run(cmd, cwd):
  subprocess.run(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def full_book_labels(work):
  """Compile the full book once (labels only) and return its \\newlabel lines."""
  run(["pdflatex", "-interaction=nonstopmode", "-draftmode", "main.tex"], work)
  labels = {}
  for line in (work / "main.aux").read_text(errors="replace").splitlines():
    m = re.match(r"\\newlabel\{([^}]*)\}", line)
    if m:
      labels[m.group(1)] = line
  return labels


def word_list(numbers, noun, plural, letters=False):
  names = [chr(ord("A") + n - 1) if letters else str(n) for n in numbers]
  if not names:
    return ""
  if len(names) == 1:
    return f"{noun} {names[0]}"
  return f"{plural} {', '.join(names[:-1])} and {names[-1]}"


def status_text(chapters, appendices):
  revised = word_list(chapters, "Chapter", "Chapters")
  extra = word_list(appendices, "Appendix", "Appendices", letters=True)
  verb = "has" if len(chapters) == 1 else "have"
  sentence = f"This version contains {revised}, which {verb} been revised"
  if extra:
    sentence += f".\nIt also contains {extra}, for background material"
  exception = ""
  if 10 in chapters:
    exception = ("The one exception is the training example with the LeRobot library in\n"
                 "Chapter 10. It is a single run with an earlier version of that library, and\n"
                 "we have not repeated it.\n")
  return ("\\addchap{About this Edition}\n"
          "This free edition is being revised and released one chapter at a time.\n"
          + sentence + ". Chapters keep the numbers they will have in\n"
          "the complete book, so references to later chapters point to chapters\n"
          "that will be added in future updates.\n\n"
          "Every code listing in this edition has been run, and the outputs and\n"
          "results shown were produced by that code.\n" + exception +
          "The code for every listing,\n"
          "the scripts that produce the results and\n"
          "Google Colab notebooks are in the repository\n"
          "\\url{https://github.com/swagatk/rl_book}.\n\n")


def make_wrapper(main, chapters, appendices, external):
  start = main.index("%% chapter 1\n")
  app = main.index("%%%% Appendices\n")
  bib = main.index("%\\bibliographystyle")
  body = "".join(f"\\setcounter{{chapter}}{{{n - 1}}}\n\\input{{chap{n:02d}}}\n\n"
                 for n in chapters)
  apps = "".join(f"\\setcounter{{chapter}}{{{n - 1}}}\n\\input{{app{n:02d}}}\n\n"
                 for n in appendices)
  text = (main[:start] + body + "%%%% Appendices\n\\appendix\n\n" + apps + main[bib:])
  assert ABOUT.search(text), "chapter 'About this Edition' not found in main.tex"
  # main.tex describes the complete book; a selection of chapters needs another text
  if set(chapters) != ALL_CHAPTERS or set(appendices) != ALL_APPENDICES:
    text = ABOUT.sub(lambda m: status_text(chapters, appendices), text, count=1)
  labels = "\\makeatletter\n" + "\n".join(external) + "\n\\makeatother\n"
  # \newlabel may only be used in the preamble
  return text.replace("\\begin{document}\n", labels + "\\begin{document}\n", 1)


def build(chapters, appendices, out):
  with tempfile.TemporaryDirectory(dir=os.environ.get("LEANPUB_TMP")) as tmp:
    work = pathlib.Path(tmp) / "latex"
    shutil.copytree(HERE, work, ignore=shutil.ignore_patterns(
        "main.pdf", "pythontex-files-*", "*.pytxcode", "*.aux"))
    labels = full_book_labels(work)
    files = [f"chap{n:02d}.tex" for n in chapters] + [f"app{n:02d}.tex" for n in appendices]
    text = "".join((work / f).read_text() for f in files)
    missing = sorted(set(REF.findall(text)) - set(LABEL.findall(text)))
    unknown = [m for m in missing if m not in labels]
    assert not unknown, f"labels not found in the full book: {unknown}"
    main = (work / "main.tex").read_text()
    (work / f"{JOB}.tex").write_text(
        make_wrapper(main, chapters, appendices, [labels[m] for m in missing]))
    latex = ["pdflatex", "-interaction=nonstopmode", f"{JOB}.tex"]
    for cmd in (latex, ["bibtex", JOB], ["makeindex", JOB], ["makeglossaries", JOB],
                ["pythontex", JOB], latex, latex):
      run(cmd, work)
    log = (work / f"{JOB}.log").read_text(errors="replace")
    problems = [l for l in log.splitlines()
                if "undefined" in l.lower() or l.startswith("!")]
    shutil.copy(work / f"{JOB}.pdf", out)
    pages = re.search(r"Output written on \S+ \((\d+) pages", log)
    print(f"Wrote {out} ({pages.group(1) if pages else '?'} pages); "
          f"{len(missing)} references to chapters not included; "
          f"{len(problems)} LaTeX problems")
    for p in problems[:20]:
      print("  ", p)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--chapters", type=int, nargs="+", required=True)
  parser.add_argument("--appendices", type=int, nargs="*", default=[])
  parser.add_argument("--out", required=True)
  args = parser.parse_args()
  build(sorted(args.chapters), sorted(args.appendices), pathlib.Path(args.out).resolve())
