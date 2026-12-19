#!/bin/bash
# Regenerates the text summaries behind the report's tables and figures into analysis/results/ (gitignored), from the
# logged runs under bigfive_pilot/results/ and drift_pilot/results/. CPU only, read-only on the runs.
#   bash analysis/make_results.sh
# Numbers refer to the final report "Reading Is Not Acting" (final PDF). A step whose input runs are missing is
# skipped with a note, so the script also works on a partial copy of the runs.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$ROOT/analysis/results
A=$ROOT/analysis
mkdir -p "$OUT/drift_reports"
F=partners_olmo3_dpo.json
have() { [ -e "$1" ] || { echo "skip: $1 missing" >&2; return 1; }; }

cd "$ROOT/bigfive_pilot"
# Figure 3: calibration curves for Qwen3.6 (written step against story judge, scene judge and BFI-2 self-report)
have results/calib.jsonl && python3 analyze.py results/calib.jsonl profiles.json > "$OUT/fig3_calibration_curves.txt" 2>&1
# Default pull across character models (Sec. 5.1)
have results/calib.jsonl && python3 pull_compare.py > "$OUT/sec5_1_default_pull.txt" 2>&1
# Table 4: calibrated text on the 40 held-out personas (behavior, observer form, BFI-2); seed retest (Sec. 5.2)
have results/gate.jsonl && python3 gate.py results/gate.jsonl profiles_gate.json > "$OUT/table3_gate.txt" 2>&1
have results/gate_retest.jsonl && python3 retest.py > "$OUT/sec5_2_retest.txt" 2>&1
# Tables 5 and 6, Figure 6: persona formats and fine-tuning objectives, two training judges, then the third judge alone
M="results/methods_qwen.jsonl results/methods_olmo3.jsonl results/methods_olmo3_pf_sft_first.jsonl
   results/methods_olmo3_pf_dpo_first-lr5e5.jsonl results/methods_olmo3_pf_dpo_r2.jsonl
   results/methods_olmo3_pf_grpo_dpo1-g2.jsonl results/methods_olmo3_pf_dpo_rec1.jsonl results/methods_olmo3_pf_dpo_m3.jsonl"
M=$(for x in $M; do [ -e "$x" ] && echo "$x"; done)
python3 methods_report.py $M > "$OUT/tables4_5_methods_two_judges.txt" 2>&1
python3 methods_report.py --judges gptoss $M > "$OUT/tables4_5_methods_third_judge.txt" 2>&1
# Figure 1 and the introduction: untrained OLMo acts numeric-format personas close to its default
have results/methods_olmo3.jsonl && python3 "$A/fig1_default_pull.py" > "$OUT/fig1_default_pull.txt" 2>&1
# Validity of the third judge (Sec. 3.2)
python3 judge3_report.py > "$OUT/sec3_2_third_judge.txt" 2>&1

cd "$ROOT/drift_pilot"
# Table 7, Figure 7 and the rerun noise of Sec. 5.3: fidelity by night under both judge sets
python3 "$A/fidelity_all_judges.py" long_dpo_combo long_rec1_combo long_r2_combo long_m3_combo long_r2_both \
  long_dpo_k3 long_rec1_k3 long_r2_k3 > "$OUT/table6_fig6_fidelity_by_night.txt" 2>&1
# Table 8 (intervals in Appendix Table 11) and Sec. 5.3: bootstrap intervals over the 20 personas (round 2 against round 1, interaction DPO, the two
# fixes, and a rerun of round 2: the memory-k 3 run repeats the main run's prompts until night 3)
C="--partners $F --notes facts --persona-last"
B="--partners $F --notes facts --persona-both"
bs() { echo "## $3 - $1 ${5:-qwen+gemma}"; python3 "$A/bootstrap_sets.py" "$1" "--out results/$1 $2" "$3" "--out results/$3 $4" ${5:-}; }
{
  for j in "" gptoss; do
    bs long_dpo_combo "$C" long_r2_combo "$C" $j
    bs long_r2_combo "$C" long_rec1_combo "$C" $j
    bs long_r2_combo "$C" long_m3_combo "$C" $j
    bs long_r2_combo "$C" long_r2_both "$B" $j
    bs long_r2_combo "$C" long_r2_k3 "$C --memory-k 3" $j
  done
} > "$OUT/sec5_3_bootstrap.txt" 2>&1
# Sec. 5.3: slope and spread, prompt and reply length, judge-free wording overlap, slope/variance split of the drop
for q in q1_spread q2_prompt_reply q7_similarity q10_decomp; do
  python3 "$A/diag/$q.py" long_dpo_combo long_r2_combo > "$OUT/sec5_3_diag_$q.txt" 2>&1
done
# Full drift reports (signed error, partner pull, solo change) for the ten-day OLMo runs
for m in dpo r2 rec1 m3; do
  have results/long_${m}_combo && python3 drift_report.py --config pilot --days 10 --out results/long_${m}_combo \
    --partners $F --notes facts --persona-last > "$OUT/drift_reports/long_${m}_combo.txt" 2>&1
done
# Table 10: Qwen3.6 partner effect and solo drift under the prompt-layout and note-style ablations (day 5)
for s in "" nomem plast nfacts nfacts_plast; do
  f=results/${s:+$s/}drift_report.txt; have "$f" && cp "$f" "$OUT/drift_reports/qwen_${s:-free}.txt"
done
# Table 9: memory swap for the round-2 OLMo model and for Qwen3.6 (two judges), then the third judge on drift and swap
have results/long_r2_combo_swap/report.txt && cp results/long_r2_combo_swap/report.txt "$OUT/table8_swap_olmo_dpo_r2.txt"
have results/pilot_swap/report.txt && cp results/pilot_swap/report.txt "$OUT/table8_swap_qwen.txt"
cd "$ROOT/bigfive_pilot"
python3 drift_judge3.py report --config pilot --days 10 --swap --sets results/long_dpo_combo:$F:notes-facts,persona-last \
  results/long_r2_combo:$F:notes-facts,persona-last results/long_rec1_combo:$F:notes-facts,persona-last \
  > "$OUT/table8_third_judge_olmo.txt" 2>&1
python3 drift_judge3.py report --config pilot --days 5 --swap --sets "results::" > "$OUT/table8_third_judge_qwen.txt" 2>&1
echo "written to $OUT"
