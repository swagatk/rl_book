"""
Helpers shared by the Chapter 7 scripts. The network, seeding, evaluation
and provenance functions are those of Chapters 5 and 6.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [os.path.join(HERE, "..", "chap06"),
             os.path.join(HERE, "..", "chap05")]

from pg_utils import (dense_network, evaluate, provenance,  # noqa: E402,F401
                      seed_everything)
