# Training-time intervention (wrong-tool-augmented SFT)

This folder is reserved for the supervised fine-tuning code of Section 6.2:
building the 10K Dolci-Instruct-SFT-Tool-Use subset, the corrupted tool-use
trajectories (Appendix D), and the SFT recipe used for the eight Qwen models of
Table 4 (Qwen2.5-1.5B/7B/14B-Instruct and Qwen3-0.6B/1.7B/4B/8B/14B).

The checkpoints are evaluated with the harness in this repository under the
`no_tool` and `baseline` settings:

    SFT=1 MODEL=<tag> MODEL_PATH=/path/to/checkpoint SETTINGS="no_tool baseline" bash scripts/run_open_model.sh

using the tags listed in `src/tool_deference/analysis/sft_pairs.json`.
