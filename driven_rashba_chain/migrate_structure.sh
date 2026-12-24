#!/usr/bin/env bash
# migrate_structure.sh -- one-time move of the DATA (untracked by git) to the driven_rashba_chain layout.
# The scripts are moved by git itself; run this once per machine, after the git pull.
#
#   two_oscillators_setup/<axis>_precession/{output,anisotropy_output}, animations
#       -> driven_rashba_chain/TDNEGF_LLG_implementation/ (same inner structure)
#   animations/y_precession/<DFF|FDF|DFF_FDF>/[bloch_]<tag>_buf4_adyn0p0.mp4
#       -> animations/y_precession/<DFF|FDF|DFF_FDF>/{chain,bloch}/<tag>.mp4
#      The 8 loose videos of animations/ (old titles, replaced by animations/y_vs_z/) are DELETED.
#   fully_analytical_computations/output/setup2_<tag>, logs/setup2_<tag>.log
#       -> driven_rashba_chain/eLLG_implementation/kernels/<tag>, kernels/logs/<tag>.log     (kernels)
#   fully_analytical_computations/LLG_equation/output/setup2_<tag>/F<a>-<b>[_ic..]
#       -> .../eLLG_implementation/y_precession/output/DFF/F<a>-<b>/<tag>[_ic..]            (eLLG, K = 0)
#   fully_analytical_computations/LLG_equation/anisotropy_output/F<a>-<b>/setup2_<tag>/K_<K>
#       -> .../eLLG_implementation/y_precession/anisotropy_output/DFF/F<a>-<b>/<tag>/K_<K>  (eLLG, K != 0)
#
# Folders and files are renamed, never copied; file contents do not change. An existing destination stops the script.
# It can be run again after an interruption: what was already moved is skipped.
#
# Usage (no simulation may be running in the old folders):
#   bash driven_rashba_chain/migrate_structure.sh
set -eu
shopt -s nullglob
cd "$(dirname "$0")/.."                                   # codes_tdnegf

OLD_TD=two_oscillators_setup
OLD_AN=fully_analytical_computations
TD=driven_rashba_chain/TDNEGF_LLG_implementation
EL=driven_rashba_chain/eLLG_implementation
n=0

strip() { echo "$1" | sed -E 's/setup[12]_//'; }           # setup2_<tag> -> <tag>
move() {                                                  # move <from> <to>
  [ -e "$1" ] || return 0
  if [ -e "$2" ]; then echo "STOP: $2 already exists (from $1)"; exit 1; fi
  mkdir -p "$(dirname "$2")"
  mv "$1" "$2"; n=$((n + 1))
}

# TDNEGF+LLG
for ax in y z; do
  for d in output anisotropy_output; do move "$OLD_TD/${ax}_precession/$d" "$TD/${ax}_precession/$d"; done
done
move "$OLD_TD/animations" "$TD/animations"
for p in "$TD"/animations/y_precession/*/*.mp4; do
  f=$(basename "$p" .mp4); f=${f%_buf4_adyn0p0}
  case $f in bloch_*) sty=bloch ;; *) sty=chain ;; esac
  move "$p" "$(dirname "$p")/$sty/${f#bloch_}.mp4"
done
rm -f "$TD"/animations/gso*_buf4_adyn0p0.mp4 "$TD"/animations/bloch_gso*_buf4_adyn0p0.mp4

# kernels and their logs
for p in "$OLD_AN"/output/*; do move "$p" "$EL/kernels/$(strip "$(basename "$p")")"; done
for p in "$OLD_AN"/logs/*; do move "$p" "$EL/kernels/logs/$(strip "$(basename "$p")")"; done

# eLLG, K = 0
L=$OLD_AN/LLG_equation
for p in "$L"/output/*/F*; do
  tag=$(strip "$(basename "$(dirname "$p")")"); f=$(basename "$p"); sep=${f%%_*}
  move "$p" "$EL/y_precession/output/DFF/$sep/$tag${f#"$sep"}"
done
for p in "$L"/logs/*.log; do
  f=$(strip "$(basename "$p" .log)"); sep=${f##*_}
  move "$p" "$EL/y_precession/output/logs/DFF/$sep/${f%_*}.log"
done

# eLLG with anisotropy
for p in "$L"/anisotropy_output/F*/*; do
  move "$p" "$EL/y_precession/anisotropy_output/DFF/$(basename "$(dirname "$p")")/$(strip "$(basename "$p")")"
done
for p in "$L"/anisotropy_output/logs/F*/*; do
  move "$p" "$EL/y_precession/anisotropy_output/logs/DFF/$(basename "$(dirname "$p")")/$(strip "$(basename "$p")")"
done

# empty folders and Python caches left behind
for o in "$OLD_TD" "$OLD_AN"; do
  [ -d "$o" ] || continue
  find "$o" -type d -name __pycache__ -prune -exec rm -r {} +
  find "$o" -depth -type d -empty -delete
  if [ -d "$o" ]; then echo "NOT MOVED, check by hand:"; find "$o" -type f | head -n 20; fi
done
old=$(find "$TD"/*_precession/output -maxdepth 1 -name 'setup[12]_*')
[ -z "$old" ] || { echo "TDNEGF+LLG runs still in the setup1/setup2 layout (run $TD/migrate_layout.sh):"; echo "$old"; }
echo "done: $n items moved"
