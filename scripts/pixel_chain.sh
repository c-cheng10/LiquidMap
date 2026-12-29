#!/bin/sh
# remaining seeds 0-2 (the sweep skips finished runs), then 2 extra seeds for every arm at the val-best window (w10)
sh scripts/pixel_sweep.sh "0 1 2" "w10 w5 w20 w50 n" "gru cfc ff"
sh scripts/pixel_sweep.sh "3 4" "w10" "gru cfc ff"
