"""End-to-end smoke test: pretrain 2 steps -> evaluate on a tiny split -> report."""
import json
import subprocess
import sys

from vjepa_mini import evaluate, train


def test_train_evaluate_report(tmp_path):
    for mode in ("latent", "pixel"):
        train.main(["--mode", mode, "--steps", "2", "--log-every", "1", "--out", str(tmp_path / mode)])
        log = json.loads((tmp_path / mode / "log.json").read_text())
        assert {"loss", "pos_only_loss", "loss_ratio", "content_std"} <= set(log[0])
    evaluate.main([
        "--latent", str(tmp_path / "latent"), "--pixel", str(tmp_path / "pixel"),
        "--random-seeds", "1", "--probe-seeds", "1", "--epochs", "1",
        "--n-train", "64", "--n-test", "32", "--out", str(tmp_path / "res"),
    ])
    rows = json.loads((tmp_path / "res" / "results.json").read_text())
    assert {r["encoder"] for r in rows} == {"V-JEPA", "pixel-pred", "random-init", "raw-patches"}
    assert {r["condition"] for r in rows} == {"ordered", "time-shuffled", "frame-shuffled"}
    subprocess.run([sys.executable, "scripts/report.py", "--results", str(tmp_path / "res"), "--runs", str(tmp_path)], check=True)
    assert (tmp_path / "res" / "fig_probes.png").exists()
