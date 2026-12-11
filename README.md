# kmon

Interactive terminal monitor for Kaggle kernels, logs, outputs, GPU/TPU quota, and competition submissions.

## Quick Start (2 lines)

Requires a Kaggle API token at `~/.kaggle/kaggle.json` ([how to get one](https://www.kaggle.com/settings) → *API → Create New Token*).

```bash
uv tool install git+https://github.com/Canonica1/kmon
kmon
```

Or with `pip` / `pipx`:

```bash
pip install git+https://github.com/Canonica1/kmon
kmon
```

> If you run `kmon` inside a folder containing `kernel-metadata.json` (or `kaggle_run/kernel-metadata.json`), it automatically detects your project kernel and competition.

## Controls (TUI)

| Key | Action |
|---|---|
| `↑` / `↓` or `j` / `k` | Select kernel |
| `Enter` or `1–9` | Watch kernel live |
| `l` | View execution logs |
| `p` | Pull outputs to `kaggle_out/` |
| `R` | Restart selected kernel |
| `P` | Push local kernel & watch |
| `u` | GPU / TPU quota |
| `s` | Competition submissions |
| `o` | Open in browser |
| `r` | Refresh |
| `b` / `Esc` | Back to menu |
| `q` | Quit |

## CLI Commands

```bash
kmon                 # Interactive live dashboard
kmon watch [ref]     # Watch a kernel run live (+ macOS notification on finish)
kmon status [ref]    # One-line status & runtime
kmon push -w         # Push local kernel and watch it live
kmon restart [ref]   # Restart a kernel and watch it live
kmon logs [ref]      # Show kernel execution .log
kmon pull [ref]      # Download kernel outputs
kmon quota           # Show GPU / TPU quota
kmon subs [comp]     # Show competition submissions & scores
kmon open [ref]      # Open kernel in browser
```
