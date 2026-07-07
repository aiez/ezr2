#!/usr/bin/env python3 -B
"""
iezr2: incremenal xai and optimization CSV data.
(c) 2026, Tim Menzies <timm@ieee.org>, MIT license

USAGE: python3 test_ezr2.py [--key=val ...] [test ...]

OPTIONS: (defaults below are parsed into `the`):
  --file   data file             = ../../optimiz/misc_auto93.csv
  --bins   number of bins        = 7
  --seed   random seed           = 1
  --leaf   tree min leaf rows    = 3
  --maxd   tree max depth        = 8
  --grow   add labels/round      = 4
  --budget labeling cap          = 50
  --cap    max rows kept         = 1024
  --check  rows labelled by tree = 5
  --keepf  keep frac             = 0.66
  --round  decimals shown        = 3
  --landscape  active | random   = active
  -h       print this help
"""
import os, re, sys, random
from math import log2, exp
from bisect import bisect_left, bisect_right
from types import SimpleNamespace as o
BIG = 1e32
TINY = 1e-32

#-- Cols --------------------------------------------------------
Sym = dict
def is_sym(i): return isinstance(i, dict)  # Sym = dict of counts
def Num(n=0, mu=0, m2=0): return (n, mu, m2)

def n_(num)  : return num[0]
def mu_(num) : return num[1]
def m2_(num) : return num[2]

def mid(i): return max(i,key=i.get) if is_sym(i) else mu_(i)
def var(i): return entropy(i)       if is_sym(i) else sd(i)

def sd(num): n,_,m2=num;return 0 if n<2 else(max(0,m2)/(n-1))**.5

def entropy(d):
  "Shannon entropy of a Sym (a dict of counts)."
  N = sum(d.values()) or 1
  return -sum(v/N*log2(v/N) for v in d.values() if v)

def count(sym,v,inc=1):
  "Change or delete keys."
  if (c := sym.get(v,0) + inc) > 0: sym[v] = c
  else: sym.pop(v, None)             
  return sym

def welford(num, v, inc=1):
  "Fold v into a Num (inc=-1 removes); return new (n,mu,m2)."
  n, mu, m2 = num
  if (n := n + inc) <= 0: return Num()
  d = v - mu; mu += inc * d / n
  return (n, mu, m2 + inc * d * (v - mu))

def mix(i, j, inc=1):
  "Merge two cols; inc=-1 subtracts j from i."
  if is_sym(i):
    return {k: i.get(k, 0) + inc * j.get(k, 0) for k in i | j}
  (ni, mui, m2i), (nj, muj, m2j) = i, j
  n = ni + inc * nj
  if n <= 0: return Num()
  d  = muj - mui
  mu = (ni * mui + inc * nj * muj) / n
  m2 = m2i + inc * m2j + inc * d * d * ni * nj / n
  return Num(n, mu, max(0, m2))  # subtraction can underflow m2

def bin(col,v):
  if v != "?":
    return v if is_sym(col) else int(the.bins*norm(col,v))

def norm(num, v):
  "Map v to 0..1 via a logistic on its z-score."
  z = (v - mu_(num)) / (sd(num) + 1e-32)
  return 1 / (1 + exp(-1.7 * max(-3, min(3, z))))

#-- Data --------------------------------------------------------
def Data(src):
  "Build a table; first row = column names."
  src  = iter(src)
  data = o(names=next(src), cols={}, x=[], y=[], goal={},
           klass=None, protect=[], rows=[], mid=None)
  return adds(src, roles(data))

def roles(data):
  "Tag cols x/y/klass/protect from name suffixes."
  for at, s in enumerate(data.names):
    data.cols[at] = Num() if s[0].isupper() else Sym()
    if s[-1] == "X": continue
    if s[-1] in "+-!":
      data.y += [at]; data.goal[at] = s[-1] == "+"
      if s[-1] == "!": data.klass = at
    else:
      data.x += [at]
      if s[-1] == "~": data.protect += [at]
  return data

def adds(src, i=None):
  "Fold a stream of values/rows into i (Num by default)."
  i = Num() if i is None else i  # keep empty Sym; {} is falsy
  for v in src: i = add(i,v)
  return i

def add(i,v,inc=1):
  "Add one value/row to i (inc=-1 removes)."
  if isinstance(i,o):
    i.mid = None  # invalidate cached centroid
    for at,col in i.cols.items(): i.cols[at] = add(col,v[at],inc)
    (i.rows.append if inc==1 else i.rows.remove)(v)
    return i
  if v=="?": return i
  return (count if is_sym(i) else welford)(i, v, inc=inc)

#-- Dist --------------------------------------------------------
def minkowski(vals, p=2):
  "Aggregate per-item distances via the p-norm."
  tot = nn = 0
  for v in vals: tot += v**p; nn += 1
  return (tot / (nn or 1)) ** (1/p)

def gap(col, u, v):
  "Distance 0..1 between two values of one column."
  if u == v == "?": return 1
  if is_sym(col): return u != v
  u, v = norm(col, u), norm(col, v)
  if u == "?": u = 1 if v < .5 else 0
  if v == "?": v = 1 if u < .5 else 0
  return abs(u - v)

LABELS = set()
def labelled(row): LABELS.add(id(row)); return row

def disty(data, row, **kw):
  "Row's distance to the best goals (0 = ideal)."
  row = labelled(row)
  return minkowski(
    (abs(norm(data.cols[at], row[at]) - data.goal[at])
     for at in data.y if row[at] != "?"), **kw)

def distx(data, r1, r2, **kw):
  "Distance between two rows over the x-columns."
  return minkowski((gap(data.cols[at], r1[at], r2[at])
                    for at in data.x), **kw)

def wins(data):
  "Grader: row -> % of gap to best closed, [-100,100]."
  ys = sorted(disty(data,r) for r in data.rows)
  lo, b4 = ys[0], ys[len(ys)//2]
  return lambda r: max(-100, min(100,
    100 * (1 - (disty(data,r)-lo) / (b4-lo+TINY))))

#-- misc --------------------------------------------------------
def shuffle(lst): return random.sample(lst, len(lst))
def some(lst, k): return random.sample(lst, min(k, len(lst)))

def cliffs(xs, ys):
  "Cliff's delta effect size in 0..1 (0 = identical)."
  ys = sorted(ys); m = len(ys)
  gt = sum(bisect_left(ys, x)      for x in xs)
  lt = sum(m - bisect_right(ys, x) for x in xs)
  return abs(gt - lt) / (len(xs) * m + 1e-32)

def ks(xs, ys):
  "Kolmogorov-Smirnov: max gap between the two CDFs."
  xs, ys = sorted(xs), sorted(ys); n, m = len(xs), len(ys)
  gap = lambda v: abs(bisect_right(xs,v)/n
                      - bisect_right(ys,v)/m)
  return max(map(gap, xs + ys))

def cohen(xs, ys, eps=0.35):
  "Small effect: |mean gap| < eps * pooled stdev."
  x, y = adds(xs), adds(ys); n, m = n_(x), n_(y)
  pooled = (((n-1)*sd(x)**2 + (m-1)*sd(y)**2)/(n+m-2))**.5
  return abs(mu_(x) - mu_(y)) <= eps * (pooled + TINY)

def same(xs, ys, cliff=0.195, conf=1.36):
  "True if xs,ys are statistically indistinguishable."
  if not cohen(xs, ys): return False
  if cliffs(xs, ys) > cliff: return False
  n, m = len(xs), len(ys)
  return ks(xs, ys) <= conf * ((n + m) / (n * m)) ** 0.5

def thing(s):
  "Coerce a string to int/float/bool, else leave as str."
  if (s[1:] if s[:1]=="-" else s).isdigit(): return int(s)
  try: return float(s)
  except ValueError: return s=="True" or (s!="False" and s)

def settings(doc):
  "Parse '--key ... = val' lines of doc into an o()."
  pat = r"--(\w+)\s+[^=\n]*=\s*(\S+)"
  return o(**{k: thing(v) for k,v in re.findall(pat, doc)})

def csv(file, clean=lambda s: s.partition("#")[0].split(",")):
  "Yield typed rows (lists) from a CSV file."
  with open(file, encoding="utf-8") as f:
    for line in f:
      row = [x.strip() for x in clean(line)]
      if any(row): yield [thing(x) for x in row]

#-- Holdout (evaluation harness) --------------------------------
def holdout(data):
  "Budget rig: landscape train -> tree -> pick best test row."
  rows  = shuffle(data.rows)
  half  = len(rows)//2
  train, test = rows[:half], rows[half:]
  got   = landscape(clone(data, train))
  t     = tree(data, got)
  top   = sorted(test, key=lambda r: leaf(data,t,r))[:the.check]
  return min(top, key=lambda r: disty(data,r))

def inc(data, start=6):
  "Score bins by mean goodness of labelled rows; label promising rows."
  bs = {}
  def keep(row):
    y1 = 1 - y(row)
    for at in data.x:
      if (v := row[at]) != "?":
        b = bin(data.cols[at], v)
        bs[(at,b)] = welford(bs.get((at,b), Num()), y1)

  def val(row):
    n, tot = 1E-32, 0
    for at in data.x:
      if row[at] != "?":
        n += 1
        tot += mu_(bs.get((at, bin(data.cols[at], row[at])), Num()))
    return tot/n

  y    = lambda r: disty(data, r)
  rows = shuffle(data.rows)
  stop = (len(rows) - start) // 2
  for row in rows[:start]: keep(row)
  hi = max(map(val, rows[:start]))
  for row in rows[start:stop]:
    if (w := val(row)) >= hi:
      hi = w; keep(row)
  return min(sorted(rows[stop:][:the.cap],
                    key=val, reverse=True)[:the.check],
             key=y)

#-- Landscape (from parent ezr2.py) -----------------------------
def project(rows, x, y):
  "Row -> position on the east-west line (x=dist,y=goal)."
  far  = lambda r: max(rows, key=lambda z: x(z, r))
  east = far(rows[0]); west = far(east)
  if y(east) < y(west): east, west = west, east
  c = x(east, west) + TINY
  return lambda r: (x(east,r)**2 + c*c - x(west,r)**2)/(2*c)

def landscape(data):
  "Label <=budget-check rows, best first. --landscape picks how."
  y   = lambda r: disty(data, r)
  cap = the.budget - the.check
  if the.landscape == "random":
    return sorted(some(data.rows, cap), key=y)
  x   = lambda r1, r2: distx(data, r1, r2)
  pool = shuffle(data.rows)
  lab  = {}
  while len(lab) < cap and len(pool) >= 2*the.leaf:
    here, grown = [], 0
    for r in pool:
      if id(r) not in lab and grown<the.grow and len(lab) < cap:
        lab[id(r)] = r; grown += 1
      if id(r) in lab: here.append(r)
    if len(lab) < cap:
      n = max(1, int((1-the.keepf)*len(pool)))
      pool = sorted(pool, key=project(here, x, y))[n:]
  return sorted(lab.values(), key=y)

def test_inc():
  d = Data(csv(the.file))
  win = wins(d)
  print(int(mu_(adds(win(inc(d)) for _ in range(20)))))

def test_cmp1(repeats=20):
  "inc vs landscape on the.file, 20 seeds; one report line."
  import time
  f = the.file
  d = Data(csv(f)); win = wins(d)
  wi, wl, ti, tl, li, ll = [], [], 0, 0, 0, 0
  for s in range(repeats):
    random.seed(s); LABELS.clear(); t0 = time.perf_counter()
    r  = inc(d);          ti += time.perf_counter() - t0
    li += len(LABELS);    wi += [win(r)]
    random.seed(s); LABELS.clear(); t0 = time.perf_counter()
    r  = landscape(d)[0]; tl += time.perf_counter() - t0
    ll += len(LABELS);    wl += [win(r)]
  delta = 0 if same(wi, wl) else mu_(adds(wi)) - mu_(adds(wl))
  print(f"{mu_(adds(wi)):4.0f} {mu_(adds(wl)):4.0f} {delta:5.0f} "
        f"{li/repeats:6.1f} {ll/repeats:6.1f} "
        f"{ti/repeats:6.2f} {tl/repeats:6.2f} {len(d.rows):6} "
        f"{len(d.x):2} {len(d.y):2} {f.split('/')[-1]}",
        flush=True)

#-- Main --------------------------------------------------------
def main(funs):
  "Apply --key=val to `the`, then run named test_* in `funs`."
  if "-h" in sys.argv: return print(__doc__)
  for a in sys.argv[1:]:
    if a[:2]=="--" and "=" in a:
      k,v = a[2:].split("=",1)
      if k in vars(the): setattr(the, k, thing(v))
  for a in sys.argv[1:]:
    if (n := "test_"+a) in funs:
      random.seed(the.seed); funs[n]()

def find_up(name, then="."):
  "Nearest ancestor of cwd holding a dir `name`; else `then`."
  p = os.getcwd()
  while True:
    if os.path.isdir(os.path.join(p, name)): return p
    if p == (p := os.path.dirname(p)): return then

DOOT = os.environ.get("DOOT") or find_up("konfig", then="../..")

the = settings(__doc__)
the.file = re.sub(r"^(\.\./)+", DOOT + "/", the.file)  # sibling via DOOT
main(globals())
