#!/usr/bin/env python3 -B
"""
klass.py: ezr2's tree as a discrete-class classifier.

Same tree() code, two knob changes: Y reads the klass column and
accum=Sym. Then cuts() scores splits by entropy (var of a Sym),
each leaf's mid is its majority class, and leaf() predicts.

USAGE (from repo root): python3 -B sandbox/klass.py [--key=val ...]
"""
import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ezr2 import *

if __name__ == "__main__":
  the.file = "../klassif/glass.csv"
  for a in sys.argv[1:]:
    if a[:2] == "--" and "=" in a:
      k, v = a[2:].split("=", 1)
      if k in vars(the): setattr(the, k, thing(v))
  random.seed(the.seed)
  data = Data(csv(the.file))
  Y    = lambda r: labelled(r)[data.klass]
  rows = shuffle(data.rows)
  half = len(rows)//2
  train, test = rows[:half], rows[half:]
  t    = tree(data, train, Y=Y, accum=Sym)
  mode = mid(adds(map(Y, train), Sym()))
  acc  = sum(leaf(data,t,r) == Y(r) for r in test) / len(test)
  base = sum(Y(r) == mode  for r in test) / len(test)
  print("acc %2.0f%%  baseline %2.0f%%  (%d test rows, %d leaves)  %s"
        % (100*acc, 100*base, len(test),
           sum(1 for _ in leaves(t)), the.file.split("/")[-1]))
