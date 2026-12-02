# PROGRESS

- [x] Step 0 — Setup
  - **2026-12-02.** Created the folder structure, the YAML configs (base + M1–M4 placeholders) and the `src/utils` helpers (seed, config, paths, env_check, plotting), plus a Python 3.11 `.venv` with PyTorch 2.11 (CUDA 12.8).
  - Checks passed: the RTX 3050 6 GB GPU is detected (5.41 GB free), `set_seed(42)` gives identical numbers on CPU and GPU, and Hindi renders in plots with Nirmala UI.
  - Viva notes: [docs/viva/step00_setup.html](docs/viva/step00_setup.html)
  - Git: repo initialised on `main` with the remote `github.com/Ashishsangwan232/ENCODER_DECODER`. Large data and checkpoints are git-ignored; `.gitattributes` stores LF line endings.
- [ ] Step 1 — Data
- [ ] Step 2 — Tokenization
- [ ] Step 3 — M1 LSTM Seq2Seq
- [ ] Step 4 — M2 LSTM + Attention
- [ ] Step 5 — M3 Transformer
- [ ] Step 6 — M4 MarianMT fine-tune
- [ ] Step 7 — Comparison & error analysis
- [ ] Step 8 — Demo app
- [ ] Step 9 — Report & viva prep
- [ ] Step 10 — (optional) Extensions
