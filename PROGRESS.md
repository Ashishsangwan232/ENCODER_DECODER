# PROGRESS

- [x] Step 0 — Setup
  - **2026-12-02.** Created the folder structure, the YAML configs (base + M1–M4 placeholders) and the `src/utils` helpers (seed, config, paths, env_check, plotting), plus a Python 3.11 `.venv` with PyTorch 2.11 (CUDA 12.8).
  - Checks passed: the RTX 3050 6 GB GPU is detected (5.41 GB free), `set_seed(42)` gives identical numbers on CPU and GPU, and Hindi renders in plots with Nirmala UI.
  - Viva notes: [docs/viva/step00_setup.html](docs/viva/step00_setup.html)
  - Git: repo initialised on `main` with the remote `github.com/Ashishsangwan232/ENCODER_DECODER`. Large data and checkpoints are git-ignored; `.gitattributes` stores LF line endings.
- [x] Step 1 — Data
  - **2026-12-02.** Downloaded the IITB En-Hi corpus (1,659,083 train / 520 dev / 2,507 test). Cleaning with 10 rules left 799,713 pairs; a random 150,000 (seed 42) became the training set, plus a 2,000-pair debug subset. Dev and test are only Unicode/space-normalised.
  - Biggest removals: too short (427,101), duplicates (190,601), too long (106,586). Leakage between train and dev/test: 0. Two changes during the step: rule 3 was widened to catch spaced placeholders, and rule 1b (join split English apostrophes) was added with your approval.
  - Viva notes: [docs/viva/step01_data.html](docs/viva/step01_data.html) · numbers: `results/data/stats.json` · removed examples: `results/data/removed_examples.md`
- [ ] Step 2 — Tokenization
- [ ] Step 3 — M1 LSTM Seq2Seq
- [ ] Step 4 — M2 LSTM + Attention
- [ ] Step 5 — M3 Transformer
- [ ] Step 6 — M4 MarianMT fine-tune
- [ ] Step 7 — Comparison & error analysis
- [ ] Step 8 — Demo app
- [ ] Step 9 — Report & viva prep
- [ ] Step 10 — (optional) Extensions
