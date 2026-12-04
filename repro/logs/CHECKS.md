# Reproducibility checks (run 2026-12-02 on the machine that produced the submission)

| Check | Result |
|---|---|
| `repro/collect_data.sh`: rebuild the rewriter training pairs from HA-R2R train + R2R-CE train (pinned) | 10,819 pairs, **byte-identical** to the file that trained the submitted adapter (sha256 `a7c1a080…d4d369c4`) |
| Pinned downloads (Qwen2.5-3B-Instruct, PanoVLN) | sha256 of every weight file matches the pinned Hugging Face revisions; the PanoVLN copy used for the submission matches its revision |
| `python -m lwsp.build_weights`: rebuild the LoopedWSP policy (closed-form weights) | `weights.npz` and `network.json` **bit-identical** to `lwsp/network/` |
| Merge of the saved test runs (`scripts/make_submission.py`) | equals the submitted `test.json` for **3,408 / 3,408** episodes |
| Rewriting the 3,408 test instructions again with the submitted adapter (`repro/rewrite.sh test`) | **3,408 / 3,408 identical** to `weights/rewrites_test.json` (greedy decoding is deterministic) |
| `repro/train.sh`: retrain the rewriter from scratch | 858 steps, held-out loss 2.992 → 0.741, 36 min (`retrain_2026-12-02.log`) |
| Test rewrites from the retrained adapter vs. the submitted texts | 514 / 3,408 (15.1%) word-for-word identical. Mean word-sequence similarity 0.82 (median 0.85); 118 texts below 0.5. The differences are paraphrases, e.g. "Walk up the stairs and take a sharp left at the top" vs "Go up the stairs and take a hard left". The LoRA initialisation and dropout are not seeded, so retraining gives a close, not identical, adapter. |
| Unit tests of `lwsp/` | 30 passed (`unit_tests_2026-12-02.log`) |
| val_unseen score check, 115 episodes (stride 16; judging only): pipeline with the retrained adapter (`--seed -1`, original procedure) vs. the submitted pipeline on the same episodes (run `out-vk`, 2026-11-29) | retrained **48.40** (SR 0.522, NE 4.36, CR 0.040) vs submitted **44.70** (SR 0.487, NE 4.83, CR 0.110). Within run-to-run noise: two runs of the same submitted agent differ by about 4 points on subsets of this size, e.g. 55.0 vs 59.2 on 53 episodes. |
| Seeded from-scratch training run twice (`repro/train.sh`, `--seed 7`), one after the other | **byte-identical** adapters (sha256 `1343433d…2180`). The logged loss is identical at every 100 steps; held-out loss 2.992 → 0.740; 35 min each (`train_seeded1_2026-12-02.log`, `train_seeded2_2026-12-02.log`) |
| Paired val_unseen comparison, 460 episodes (stride 4; judging only): from-scratch weights (`build_policy.sh` + `train.sh`) vs submitted weights, same code, same navigator server, same day | from scratch **51.38** (SR 0.552, NE 3.80, CR 0.088, TCR 0.17) vs submitted **50.13** (SR 0.546, NE 4.13, CR 0.105, TCR 0.22).<br>Difference **+1.25 points**, paired bootstrap 95% interval −1.91 … +4.55: no measurable difference.<br>Success: 211 episodes in both, 43 only from scratch, 40 only submitted. 100 / 460 action sequences identical. (`paired_val_2026-12-02.log`) |
