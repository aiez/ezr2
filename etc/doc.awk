# pydoc preprocessing for pycco:
#  - "#-- name ----" rules -> markdown heading comments
#  - top-level """...""" blocks -> plain comments (prose)
#  - shebang dropped
#  - one-line docstrings lift ABOVE their def as comments
BEGIN { n = 0; md = 0 }
NR == 1 && /^#!/ { next }
/^"""/ { md = !md; next }
md     { print "# " $0; next }
/^#-- / {
  s = $0; sub(/^#-- +/, "", s); sub(/ *-+$/, "", s)
  print ""; print "# ## " s; next }
/^def / {
  for (i = 1; i <= n; i++) print buf[i]
  n = 1; buf[1] = $0; next }
n && /^ +".*"$/ {
  doc = $0
  gsub(/^ +"|"$/, "", doc)
  print "# " doc
  for (i = 1; i <= n; i++) print buf[i]
  n = 0; next }
n {
  if (n > 4 || $0 !~ /^ /) {
    for (i = 1; i <= n; i++) print buf[i]
    n = 0; print; next }
  buf[++n] = $0; next }
{ print }
