import matplotlib

matplotlib.use("Agg")

from hydrasat.live import parse_log, render

LOG = """\
profile gpu on cuda; scenarios ['sat18']; 1 parallel fold job(s) x 2 thread(s)

==> [sat18] CNF instances (resumable; ~0.4 GB)
# SAT18-EXP: 40 instances to fetch into data/cnf
  20/40  0.10 GB
  FAILED sat/x.cnf.bz2: failed to fetch x.cnf.xz (abc): HTTP Error 404: NOT FOUND
  40/40  0.21 GB

==> [sat18] training: e10_gpu_sat18_supervised
  prepared 100/353 graphs
  supervised training on 300 graphs
    epoch   1  fit 1.2000  val 1.1000  val PAR10 20,500
    epoch   2  fit 0.9000  val 1.0000  val PAR10 19,000
  trained in 42s, best epoch 2
  supervised training on 301 graphs
    epoch   1  fit 1.3000  val 1.2000  val PAR10 21,000

==> [sat18] training: e10_gpu_sat18_contrastive
  contrastive pretraining on 353 graphs (no labels)
    epoch   1  contrastive 3.5000
"""


def test_parse_log_tracks_stages_folds_and_epochs():
    progress = parse_log(LOG)
    assert progress.stage == "[sat18] training: e10_gpu_sat18_contrastive"
    assert progress.count is None  # reset by the new stage
    assert [(r.config, r.number, r.mode) for r in progress.runs] == [
        ("e10_gpu_sat18_supervised", 1, "supervised"),
        ("e10_gpu_sat18_supervised", 2, "supervised"),
        ("e10_gpu_sat18_contrastive", 1, "contrastive"),
    ]
    first = progress.runs[0]
    assert first.done and first.seconds == 42 and first.best_epoch == 2
    assert first.epochs[1] == {"epoch": 2, "fit_loss": 0.9, "val_loss": 1.0, "val_par10": 19000.0}
    assert not progress.runs[1].done
    assert progress.runs[2].epochs == [{"epoch": 1, "fit_loss": 3.5}]
    assert progress.current is progress.runs[2]
    assert not progress.finished
    assert progress.skipped == 1 and progress.errors == []


def test_parse_log_progress_counts_and_finish():
    progress = parse_log(LOG.split("==> [sat18] training")[0])
    assert progress.count == (40, 40)
    assert parse_log(LOG + "\n==> finished in 2.0 h\n").finished


def test_resumed_session_forgets_the_interrupted_fold_and_old_errors():
    crashed = LOG.split("==> [sat18] training: e10_gpu_sat18_contrastive")[0] + (
        "Traceback (most recent call last):\n"
        "torch.OutOfMemoryError: CUDA out of memory.\n"
    )
    resumed = crashed + (
        "\n==> session started 2026-12-13 17:28\n"
        "==> [sat18] CNF instances (resumable; ~0.4 GB)\n"
        "  FAILED sat/x.cnf.bz2: failed to fetch x.cnf.xz (abc): HTTP Error 404: NOT FOUND\n"
        "==> [sat18] training: e10_gpu_sat18_supervised\n"
        "  supervised training on 301 graphs\n"
        "    epoch   1  fit 1.3000  val 1.2000  val PAR10 21,000\n"
    )
    assert parse_log(crashed).errors
    progress = parse_log(resumed)
    assert [(r.number, r.done) for r in progress.runs] == [(1, True), (2, False)]
    assert progress.errors == [] and progress.skipped == 1


def test_render_draws_every_state():
    for text in ("", LOG, LOG + "Traceback (most recent call last):\n"):
        fig = render(parse_log(text), running=bool(text))
        assert len(fig.axes) >= 4
