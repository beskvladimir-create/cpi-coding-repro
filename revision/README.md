# Analyses added for the revised manuscript (release 2.2.0)

Everything here runs on the released data in `data/synth/` under the matched
protocol of release 2.1.1: stratified 80/20 split per category, seeds 0 to 4,
vocabulary or embeddings fitted on the training split only, F1 of the positive
class at threshold 0.5. No code or result outside this folder is changed;
the top-level README.md and CITATION.cff note the new release.

Environment of these runs: Python 3.13.18, scikit-learn 1.9.1, PyTorch 2.15,
gensim 4.4.0, one CPU thread (`results/revision_env.json`); gensim is listed
as an optional dependency in `requirements.txt`. As a check, the word-level CNN re-run in this
environment reproduces its released per-cell F1 exactly
(`results/new_cnn.csv`, rows `word_cnn`, against `../results/significance_per_seed.csv`).

All commands are run from the repository root; scripts that write to the
current directory are run from `revision/results/`.

| Script | Command | Output in `results/` | Manuscript section |
|---|---|---|---|
| `new_models.py` | `python revision/new_models.py . revision/results/new_cnn.csv word_cnn,char_cnn` (likewise `tfidf` to `new_tfidf.csv`, `fasttext` to `new_ft.csv`) | `new_cnn.csv`, `new_tfidf.csv`, `new_ft.csv` | model settings; model comparison |
| `conv_check.py` | `python revision/conv_check.py . revision/results/conv_check.csv` | `conv_check.csv` (solver iterations, TF-IDF and fastText) | protocol (convergence) |
| `charcnn_robust.py` | `python revision/charcnn_robust.py granulated_sugar,milk,bread,beer,laundry_detergent,fresh_apples init_seed+100,L128 revision/results/charcnn_robust.csv` | `charcnn_robust.csv` | model comparison (character CNN robustness) |
| `hard_subset.py` | `cd revision/results && python ../hard_subset.py ../..` | `hard_subset_items.csv`, `hard_subset_summary.csv` | where character features win |
| `hard_cnn.py` | `cd revision/results && python ../hard_cnn.py` | `hard_cnn_items.csv`, `hard_cnn_f1.csv` | where character features win |
| `routing_ambig.py` | `cd revision/results && python ../routing_ambig.py ../..` | `routing_policies.csv` (it also writes `ambiguous_subset.csv`, an earlier subset definition superseded by `hard_subset.py` and not used) | rule stage and routing policies |
| `lc_char.py` | `python revision/lc_char.py . revision/results/learning_curve_char_vs_unigram.csv` | `learning_curve_char_vs_unigram.csv` | data efficiency |
| `charcnn_size.py` | `python revision/charcnn_size.py . revision/results/charcnn_size.csv` | `charcnn_size.csv` | computational cost, second session (size, parameters) |
| `cost_protocolD.py` | `cd revision/results && python ../cost_protocolD.py ../..` | `cost_protocolD.csv` | computational cost, second session |
| `voter_sim2.py` | `cd revision/results && python ../voter_sim2.py ../.. 60` | `voter_sim2.csv` | aggregation rule; classifier as a voter |
| `revision_numbers.py` | `python revision/revision_numbers.py .` | `per_seed_all.csv`, `table2_extended.csv`, `pairwise_all10.csv`, `pretrained_vs_new.csv`, `hard_subset_table.csv`, `learning_curve_both.csv`, `routing_table.csv`, `voter_table.csv`, `cost_session2.csv` | all derived tables |
| `make_fig2.py` | `python revision/make_fig2.py revision/results/per_seed_all.csv Figure2.png` | Figure 2 | model comparison figure |

Notes.

- The character CNN architecture (character embedding 32, convolutions of
  widths 3, 4 and 5 with 64 filters each, global max-pooling, 64-character
  window) was fixed before the first run and not changed.
- The fastText features are standardized with a scaler fitted on the training
  split. This was added after a first run without scaling converged to a
  degenerate solution (F1 = 0.137); no other setting was changed after seeing
  a result.
- Per-cell F1 of the new models is rounded to six decimal places, the
  precision of the released per-cell values, before win, loss and tie counts
  are taken.
- `voter_sim2.py`: the classifier is simulated as an extra voter with 5%
  random errors or 8% errors placed six times as often where the annotators'
  majority is wrong. The log-odds weight uses leave-self-out agreement rates;
  the Beta(1,1) variant (`*_b11` rows) is degenerate, since every weight starts
  at zero and never moves, and is not reported.
- Timings are reproducible as ratios rather than as absolute rates.
