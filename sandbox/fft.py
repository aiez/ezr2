#!/usr/bin/env python3 -B
"""
fft.py: unroll one ezr2 tree into all its fast-and-frugal variants.

An FFT is a tree where every level exits early on one side and
continues on the other. Walking a depth-d ezr2 tree, choosing at
each level which child exits, gives up to 2^d FFTs. Each variant
is a normal ezr2 node (at, v, mid, n, rows, yes, no), so show(),
leaf() and leaves() work on it unchanged.

USAGE (from repo root): python3 -B sandbox/fft.py [--key=val ...]
"""
import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ezr2 import *

def flat(t):
  "Squash a subtree to one leaf."
  return o(at=None, mid=t.mid, n=t.n, rows=t.rows)

def walk(t):
  "Yield (bias, fft) for every exit-direction combo down the spine."
  if t.at is None:
    yield "", t
  else:
    for yes in (False, True):            # which child exits as a leaf
      exit, cont = (t.yes, t.no) if yes else (t.no, t.yes)
      for bias, rest in walk(cont):
        yield str(int(yes)) + bias, o(at=t.at, v=t.v, mid=t.mid,
          n=t.n, rows=t.rows,
          yes=flat(exit) if yes else rest,
          no=rest if yes else flat(exit))

if __name__ == "__main__":
  the.maxd = 4                           # depth 4 -> up to 16 ffts
  for a in sys.argv[1:]:
    if a[:2] == "--" and "=" in a:
      k, v = a[2:].split("=", 1)
      if k in vars(the): setattr(the, k, thing(v))
  random.seed(the.seed)
  data = Data(csv(the.file))
  data.rows = some(data.rows, the.cap)
  rows = landscape(data)
  W    = wins(data, rows)
  win  = lambda rs: int(mu_(adds(map(W, rs))))
  ffts = list(walk(tree(data, rows)))
  print("%d ffts from %s\n" % (len(ffts), the.file.split("/")[-1]))
  grade = lambda f: win(min(leaves(f), key=lambda l: l.mid).rows)
  for bias, f in sorted(ffts, key=lambda bf: -grade(bf[1])):
    print("fft %-4s  leaves %2d  best-leaf win %4d" %
          (bias, sum(1 for _ in leaves(f)), grade(f)))
  bias, f = max(ffts, key=lambda bf: grade(bf[1]))
  print("\nbest fft (%s):" % bias)
  show(data, f)
