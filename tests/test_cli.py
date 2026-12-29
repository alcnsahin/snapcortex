import shutil
import subprocess
import sys

import pytest

from conftest import PACKS, RESULTS, WEIGHTS
from snapcortex.cli import main


def test_info(capsys):
    assert main(["info", str(PACKS / "topic-35.scx")]) == 0
    out = capsys.readouterr().out
    assert "topic 35" in out
    assert "sha256" in out


def test_demo_works_with_the_pack_and_fails_without(capsys):
    args = ["demo", "--weights", str(WEIGHTS), "--pack", str(PACKS / "topic-35.scx")]
    assert main([*args, "--tasks", "3"]) == 0
    assert "Without it: 0." in capsys.readouterr().out


def test_published_files_match_their_digests(capsys):
    assert main(["verify", str(WEIGHTS), str(PACKS)]) == 0
    listed = capsys.readouterr().out
    assert listed.count("ok") >= 42
    for folder, pattern in ((WEIGHTS, "**/*.safetensors"), (PACKS, "*.scx")):
        for file in folder.glob(pattern):
            assert str(file) in listed


def test_verify_notices_a_change(tmp_path, capsys):
    shutil.copy(PACKS / "topic-35.scx", tmp_path)
    line = next(
        x for x in (PACKS / "SHA256SUMS").read_text().splitlines() if x.endswith("topic-35.scx")
    )
    (tmp_path / "SHA256SUMS").write_text(line + "\n")
    assert main(["verify", str(tmp_path)]) == 0
    with (tmp_path / "topic-35.scx").open("ab") as f:
        f.write(b"!")
    assert main(["verify", str(tmp_path)]) == 1
    assert "CHANGED" in capsys.readouterr().out


def test_conclude_writes_json_and_csv(tmp_path, capsys):
    out = tmp_path / "c.json"
    assert main(["conclude", "III-C", "--results", str(RESULTS), "--out", str(out)]) == 0
    assert "C-a  SUPPORTED" in capsys.readouterr().out
    assert out.exists()
    assert out.with_suffix(".csv").read_text().count("\n") > 50


def test_conclude_shows_transitions_and_their_limits(tmp_path, capsys):
    out = tmp_path / "c.json"
    assert main(["conclude", "III-A-3", "--results", str(RESULTS), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "seeds [20, 21, 22, 23]" in text
    assert "N-func -> E-chain  PASSED" in text
    assert "N-old -> N-chain  FAILED" in text
    assert "it cannot be generalised to other function forms" in text
    assert "nothing is said about its cause" in text
    assert out.with_suffix(".csv").read_text().count("\n") > 900


def test_mistakes_end_with_a_message_not_a_traceback(tmp_path, capsys):
    assert main(["info", str(tmp_path / "nothing.scx")]) == 1
    (tmp_path / "x.scx").write_bytes(b"no")
    assert main(["info", str(tmp_path / "x.scx")]) == 1
    assert "not a Snapcortex pack" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["conclude", "IV"])


def test_conclusions_need_no_torch():
    """Checking the published conclusions takes NumPy only."""
    code = (
        "import sys; sys.modules['torch'] = None; from snapcortex.cli import main; "
        f"sys.exit(main(['conclude', 'III-A-1.0', '--results', {str(RESULTS)!r}]))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert "A-a  SUPPORTED" in done.stdout


def test_missing_torch_is_explained():
    """Without the ``brain`` extra, commands that need it say what to install."""
    code = (
        "import sys; sys.modules['torch'] = None; from snapcortex.cli import main; "
        f"sys.exit(main(['info', {str(PACKS / 'topic-35.scx')!r}]))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 1
    assert "'brain' extra" in done.stderr
    assert "Traceback" not in done.stderr
