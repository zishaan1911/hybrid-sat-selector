"""Live view of a running `hydrasat pipeline`, drawn from its log (used by the Colab notebook).

The pipeline prints a `==> stage` header per step, `done/total` progress lines while fetching
and building graphs, and one line per training epoch. `parse_log` turns that text into a
`Progress`; `render` draws it; `watch` redraws it until the run ends. Parsing only reads text,
so the dashboard works the same for a run that is going now, finished, or was interrupted and
resumed (the log is appended to, one session after another).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

_STAGE = re.compile(r"^==> (.+)$")
_COUNT = re.compile(r"^\s+(\d+)/(\d+)\b")
_TRAINING = re.compile(r"^\[(\w+)\] training: (\S+)$")
_FOLD_START = re.compile(r"^\s+(supervised training on|contrastive pretraining on) (\d+) graphs")
_EPOCH = re.compile(
    r"^\s+epoch\s+(\d+)\s+(?:fit|contrastive) ([\d.]+)"
    r"(?:\s+val ([\d.]+)\s+val PAR10 ([\d,.]+))?"
)
_TRAINED = re.compile(r"^\s+trained in (\d+)s, best epoch (\d+)")
_SKIPPED = re.compile(r"^\s+FAILED \S+: failed to fetch|^\s+excluded ")
_FAILED = re.compile(r"Traceback|Error:|FAILED")


@dataclass
class FoldRun:
    """One encoder training run: a CV fold (supervised) or the single contrastive run."""

    config: str
    number: int
    mode: str
    graphs: int
    epochs: list[dict] = field(default_factory=list)
    seconds: float | None = None
    best_epoch: int | None = None

    @property
    def done(self) -> bool:
        return self.seconds is not None

    @property
    def label(self) -> str:
        return f"{self.config} · fold {self.number}" if self.mode == "supervised" else self.config


@dataclass
class Progress:
    stages: list[str] = field(default_factory=list)
    count: tuple[int, int] | None = None  # latest done/total inside the current stage
    runs: list[FoldRun] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    skipped: int = 0  # instances the server no longer has, or graphs over budget: expected
    finished: bool = False

    @property
    def stage(self) -> str:
        return self.stages[-1] if self.stages else "starting"

    @property
    def current(self) -> FoldRun | None:
        return self.runs[-1] if self.runs and not self.runs[-1].done else None


def parse_log(text: str) -> Progress:
    progress = Progress()
    config = "?"
    folds_in_config: dict[str, int] = {}
    for line in text.splitlines():
        if stage := _STAGE.match(line):
            name = stage.group(1).strip()
            if name.startswith("session started"):
                # A resumed session reloads finished folds silently and retrains the one
                # that was interrupted. Forget that attempt and the old session's errors,
                # so fold numbers and "last error" describe this session's state.
                progress.runs = [run for run in progress.runs if run.done]
                folds_in_config = {}
                for run in progress.runs:
                    folds_in_config[run.config] = folds_in_config.get(run.config, 0) + 1
                progress.errors.clear()
                progress.skipped = 0
            progress.stages.append(name)
            progress.count = None
            progress.finished = name.startswith("finished in")
            if training := _TRAINING.match(name):
                config = training.group(2)
            continue
        if fold := _FOLD_START.match(line):
            mode = "supervised" if fold.group(1).startswith("supervised") else "contrastive"
            folds_in_config[config] = folds_in_config.get(config, 0) + 1
            progress.runs.append(
                FoldRun(config, folds_in_config[config], mode, int(fold.group(2)))
            )
            continue
        if (epoch := _EPOCH.match(line)) and progress.runs:
            row = {"epoch": int(epoch.group(1)), "fit_loss": float(epoch.group(2))}
            if epoch.group(3):
                row["val_loss"] = float(epoch.group(3))
                row["val_par10"] = float(epoch.group(4).replace(",", ""))
            progress.runs[-1].epochs.append(row)
            continue
        if (trained := _TRAINED.match(line)) and progress.runs:
            progress.runs[-1].seconds = float(trained.group(1))
            progress.runs[-1].best_epoch = int(trained.group(2))
            continue
        if count := _COUNT.match(line):
            progress.count = (int(count.group(1)), int(count.group(2)))
            continue
        if _SKIPPED.match(line):
            progress.skipped += 1
            continue
        if _FAILED.search(line):
            progress.errors.append(line.strip())
    return progress


def render(progress: Progress, fig=None, *, running: bool = True):
    """Draw the dashboard: stage and progress, loss curves, validation PAR10, finished folds."""
    import matplotlib.pyplot as plt

    fig = fig or plt.figure(figsize=(14, 8.5))
    fig.clear()
    grid = fig.add_gridspec(3, 2, height_ratios=[0.5, 2.2, 2.0], hspace=0.55, wspace=0.22)

    # Stage banner with a progress bar for fetch/graph steps.
    top = fig.add_subplot(grid[0, :])
    top.set_axis_off()
    state = "finished" if progress.finished else ("running" if running else "stopped")
    colour = {"finished": "#2e7d32", "running": "#1565c0", "stopped": "#c62828"}[state]
    done = sum(run.done for run in progress.runs)
    top.text(0, 0.95, f"HYDRA-SAT training · {state}", fontsize=15, weight="bold",
             color=colour, va="top", transform=top.transAxes)
    top.text(0, 0.35, f"stage: {progress.stage}    ·    encoder runs finished: {done}"
             + (f"    ·    instances skipped: {progress.skipped}" if progress.skipped else ""),
             fontsize=11, va="top", transform=top.transAxes)
    if progress.count and progress.count[1]:
        k, n = progress.count
        bar = top.inset_axes([0.62, 0.05, 0.38, 0.35])
        bar.barh([0], [n], color="#e0e0e0")
        bar.barh([0], [k], color=colour)
        bar.set_xlim(0, n)
        bar.set_yticks([])
        bar.set_title(f"{k:,} / {n:,}  ({k / n:.0%})", fontsize=9, loc="left")
        bar.tick_params(labelsize=8)

    current = progress.current or (progress.runs[-1] if progress.runs else None)
    loss = fig.add_subplot(grid[1, 0])
    par = fig.add_subplot(grid[1, 1])
    if current and current.epochs:
        epochs = [row["epoch"] for row in current.epochs]
        loss.plot(epochs, [row["fit_loss"] for row in current.epochs], label="train", lw=2, marker=".")
        if "val_loss" in current.epochs[0]:
            loss.plot(epochs, [row["val_loss"] for row in current.epochs], label="validation",
                      lw=2, marker=".")
            par.plot(epochs, [row["val_par10"] for row in current.epochs], color="#6a1b9a",
                     lw=2, marker=".")
            best = min(current.epochs, key=lambda row: row["val_loss"])
            loss.axvline(best["epoch"], color="grey", ls=":", lw=1)
            par.axvline(best["epoch"], color="grey", ls=":", lw=1)
        else:
            par.text(0.5, 0.5, "contrastive pretraining has no labels,\nso no validation PAR10",
                     ha="center", va="center", color="grey", transform=par.transAxes)
        loss.legend(fontsize=9)
        title = f"{current.label} ({current.graphs:,} graphs)"
        loss.set_title(("now: " if not current.done else "last: ") + title, fontsize=10)
    else:
        loss.set_title("loss: waiting for training to start", fontsize=10)
    loss.set_xlabel("epoch")
    loss.set_ylabel("loss")
    par.set_title("validation PAR10 of the encoder's own choices (lower is better)", fontsize=10)
    par.set_xlabel("epoch")
    par.set_ylabel("PAR10 (s)")
    for axis in (loss, par):
        axis.grid(alpha=0.3)

    # Every finished run: best validation loss per fold, coloured by config.
    history = fig.add_subplot(grid[2, :])
    finished = [run for run in progress.runs if run.done and run.epochs]
    if finished:
        configs = list(dict.fromkeys(run.config for run in finished))
        palette = plt.get_cmap("tab10")
        for x, run in enumerate(finished):
            key = "val_loss" if "val_loss" in run.epochs[0] else "fit_loss"
            best = min(row[key] for row in run.epochs)
            history.bar(x, best, color=palette(configs.index(run.config) % 10))
            history.text(x, best, f"{run.seconds / 60:.0f}m", ha="center", va="bottom",
                         fontsize=7)
        history.set_xticks(range(len(finished)))
        history.set_xticklabels([str(run.number) for run in finished], fontsize=8)
        handles = [plt.Rectangle((0, 0), 1, 1, color=palette(i % 10)) for i in range(len(configs))]
        history.legend(handles, configs, fontsize=8, loc="upper right")
    history.set_title("finished runs: best loss per fold (label: training time)", fontsize=10)
    history.set_xlabel("fold")
    history.set_ylabel("best loss")
    history.grid(alpha=0.3, axis="y")

    if progress.errors:
        fig.text(0.01, 0.005, "last error: " + progress.errors[-1][:160], color="#c62828",
                 fontsize=8)
    return fig


def watch(log_path: str | Path, process=None, interval: float = 30.0) -> Progress:
    """Redraw the dashboard in a notebook until `process` exits (or once, without one)."""
    import matplotlib.pyplot as plt
    from IPython.display import clear_output, display

    log_path = Path(log_path)
    while True:
        text = log_path.read_text(errors="replace") if log_path.exists() else ""
        running = process is not None and process.poll() is None
        progress = parse_log(text)
        fig = render(progress, running=running)
        clear_output(wait=True)
        display(fig)
        plt.close(fig)
        tail = text.strip().splitlines()[-6:]
        print("\n".join(tail))
        if not running:
            return progress
        time.sleep(interval)
