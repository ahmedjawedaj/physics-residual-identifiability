"""The Docker build context is a whitelist. The API must boot and serve every read endpoint from that slim tree alone."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_slim_context_serves_every_endpoint(tmp_path):
    proc = subprocess.run([sys.executable, str(ROOT / "app" / "scripts" / "stage_container_tree.py"), "--dest", str(tmp_path / "ctx")],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert '"failed": []' in proc.stdout


def test_dockerignore_is_a_whitelist_and_excludes_run_records():
    lines = [l.strip() for l in (ROOT / ".dockerignore").read_text().splitlines() if l.strip() and not l.startswith("#")]
    assert lines[0] == "*"
    assert "app/backend/runs" in lines and "**/__pycache__" in lines
    assert not any(l.startswith("!runs/phase21/") and l.endswith("*.npz") for l in lines)
    assert not any("train" in l for l in lines), "training data must stay out of the image"
