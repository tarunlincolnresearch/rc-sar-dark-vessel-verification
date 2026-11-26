#!/bin/bash
# Full Stage 2 rerun with sar_ais_tracking_v7.py: identical settings to results_v5 (clean points), results_v5b, results_v6,
# results_v7 and the requirement grid (now 10 seeds), plus the CFAR counterfactual on clean error models.
# Every output now also contains the causal (online) rule columns *_c.
cd ~/projects/ship-tracking/sar_ais_experiment; source .venv/bin/activate; source dup_clean.sh
N=$(( $(nproc) / 2 )); [ $N -lt 2 ] && N=2; [ $N -gt 8 ] && N=8
SIM=sar_ais_tracking_v7.py; PR="--params results_v3/tune/best_params.json"
A1=ais_data/aisdk-2024-03-01.csv; A2=ais_data/aisdk-2024-03-02.csv; KB="--bbox 56.0 57.0 10.8 12.6"
S10="--seeds 0 1 2 3 4 5 6 7 8 9"
ALL="--dark-small-w 3 --dark-onset random --ais-outage-frac 0.1 --ais-outage-min 120 --schedule random"
go() { while [ $(jobs -r | wc -l) -ge $N ]; do sleep 20; done; tag=$1; shift
       python $SIM $PR --out results_v9/$tag "$@" > v9_$tag.log 2>&1 & }
PT="--mode points --same-tracks"
# --- longest runs first: clean operating points (results_v5) and size-dependent runs (results_v5b)
go clean_test       $PT --ais $A1 $KB --points-json points_clean.json      --deltas 15 30 --seeds 0 1 2
go clean_tune       $PT --ais $A2 $KB --points-json points_clean.json      --deltas 15 30 --seeds 0 1 2
go dual_clean_test  $PT --ais $A1 $KB --points-json points_dual_clean.json --deltas 15 30 --seeds 0 1 2
go dual_clean_tune  $PT --ais $A2 $KB --points-json points_dual_clean.json --deltas 15 30 --seeds 0 1 2
go size             $PT --ais $A1 $KB --points-json points_size.json $S10 --deltas 15 30
go size_tune        $PT --ais $A2 $KB --points-json points_size.json $S10 --deltas 15 30
go size_contrast    $PT --ais $A1 $KB --points-json points_size_contrast.json $S10 --deltas 15 30
# --- scenarios (results_v5b)
go s_base      $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen.json
go s_darksmall $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen.json --dark-small-w 3
go s_onset     $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen.json --dark-onset random
go s_outage    $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen.json --ais-outage-frac 0.1 --ais-outage-min 120
go s_irregular $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen.json --schedule random
go s_prev02    $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen.json --dark-frac 0.02
go s_prev05    $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen.json --dark-frac 0.05
go s_prev20    $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen.json --dark-frac 0.20
go s_long      $PT --ais $A1 $KB $S10 --deltas 60 120 240 --hours 24 --start-hour 0 --points-json points_scen.json
go s_realistic $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen_size.json $ALL
# --- decomposition and sea areas (results_v6)
go d_size        $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen_size.json
go d_size_small  $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen_size.json --dark-small-w 3
go d_size_onset  $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen_size.json --dark-onset random
go d_size_outage $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen_size.json --ais-outage-frac 0.1 --ais-outage-min 120
go d_size_irreg  $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen_size.json --schedule random
go d_all_nosize  $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_scen.json $ALL
for A in "OR 55.4 56.1 12.3 13.0" "NS 55.0 56.6 5.5 8.0"; do
  set -- $A; a=$1; bb="$2 $3 $4 $5"
  for day in 01 12; do
    D="--ais ais_data/aisdk-2024-03-$day.csv --bbox $bb $S10 --deltas 15 30"
    go a_${a}_${day}_base $PT $D --points-json points_scen.json
    go a_${a}_${day}_size $PT $D --points-json points_scen_size.json
    go a_${a}_${day}_real $PT $D --points-json points_scen_size.json $ALL
  done
done
# --- requirement grid (10 seeds) and CFAR counterfactual (clean)
for i in 0 1 2 3 4 5 6; do go grid_$i $PT --ais $A1 $KB $S10 --deltas 15 30 60 --points-json points_grid_$i.json; done
go cfar_attr $PT --ais $A1 $KB $S10 --deltas 15 30 --points-json points_cfar_attr_clean.json
# --- consistency runs in main mode (results_v7)
M="--mode main --presets-json errmodels_clean_loose.json $S10 $KB"
for d in rfdetr yolo11m yolo11s; do v=DUP_$d
  go main_$d $M --ais $A1 --detector $d --dup-rate ${!v} --same-tracks --deltas 5 15 30 60 180; done
for day in 05 12 19; do
  go day_$day $M --ais ais_data/aisdk-2024-03-$day.csv --detector rfdetr --dup-rate $DUP_rfdetr --same-tracks --deltas 5 15 30 60; done
go variant_select $M --ais $A2 --detector rfdetr --dup-rate $DUP_rfdetr --deltas 5 15 30 60
R="$M --ais $A1 --detector rfdetr --dup-rate $DUP_rfdetr --deltas 5 15 30 60"
for n in 10 25 50 100; do go persist_$n $R --persist-n $n; done
for n in 25 100; do for m in 0.5 0.8 0.95 1.0; do go persist_${n}_mask_$m $R --persist-n $n --mask-frac $m; done; done
for n in 0 25 100; do go learned_$n $R --persist-n $n --learn-map-from $A2; done
go intermittent_pd0.5 $R --persist-n 25 --persist-pd 0.5 --learn-map-from $A2 --learn-q 0.3
go intermittent_pd0.3 $R --persist-n 25 --persist-pd 0.3 --learn-map-from $A2 --learn-q 0.2
go same_tracks_clutter $R --persist-n 25 --learn-map-from $A2 --same-tracks
wait; echo ALL DONE
