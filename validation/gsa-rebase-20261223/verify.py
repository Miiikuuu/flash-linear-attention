import hashlib
import io
import subprocess
import json
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

root = Path(__file__).resolve().parent
m = json.loads((root / "candidate-manifest.json").read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


archive = root / "candidate.tar.gz"
raw = (
    archive.read_bytes()
    if archive.exists()
    else subprocess.check_output(
        [
            "git",
            "-C",
            subprocess.check_output(
                ["git", "rev-parse", "--show-toplevel"], text=True
            ).strip(),
            "archive",
            "--format=tar.gz",
            m["revision"],
        ]
    )
)
with tarfile.open(fileobj=io.BytesIO(raw)) as a:
    assert {
        i.name: sha(a.extractfile(i).read())
        for i in a
        if i.isfile() and i.name.startswith(("fla/", "tests/", ".github/workflows/"))
    } == m["files"]
if archive.exists():
    assert sha(raw) == m["archive_sha256"]
assert sys.argv[1:]
for device in sys.argv[1:]:
    with tarfile.open(root / (device + ".tar.gz")) as t:

        def data(p):
            return t.extractfile("candidate-records/" + p).read()

        assert t.extractfile("run.exit").read().strip() == b"0"
        env = json.loads(data("environment.json"))
        assert env["revision"] == m["revision"] and env["source_sha256"] == m["files"]
        assert (
            env["flags"]["FLA_CI_ENV"] == "0"
            and env["flags"]["TRITON_F32_DEFAULT"] == "ieee"
        )
        assert all(
            env["flags"][k] is None
            for k in [
                "TRITON_INTERPRET",
                "FLA_DISABLE_BACKEND_DISPATCH",
                "SKIP_TEST_CHUNK_VARLEN",
            ]
        )
        assert env["versions"]["triton-ascend"] == "3.6.0" and env[
            "cann_version_info"
        ].startswith("Version=9.1.0")
        assert ("910B" if device == "a2" else "950PR") in env["device"]
        print(device, env["device"], env["versions"])
        for name, n, skip in [
            ("p1", 2, 0),
            ("targeted", 15, 0),
            ("host", 12, 0),
            ("gsa", 76, 5),
            ("gla", 48, 0),
            ("states", 8, 0),
        ]:
            x = ET.fromstring(data(name + ".xml"))
            b = json.loads(data(name + "-budget.json"))
            assert b["watchdog_sha256"] == sha(
                (root / "run_with_disk_budget_v2.py").read_bytes()
            )
            assert (
                b["child_returncode"] == 0
                and b["reason"] is None
                and int(data(name + ".exit")) == 0
            )
            assert (
                len(x.findall(".//testcase")) == n
                and len(x.findall(".//skipped")) == skip
                and not x.findall(".//failure")
                and not x.findall(".//error")
            ), name
            print(name, n - skip, "passed", skip, "skipped")
        skipped = {
            item.attrib["name"]
            for item in ET.fromstring(data("gsa.xml")).iter("testcase")
            if item.find("skipped") is not None
        }
    with tarfile.open(root / (device + "-large.tar.gz")) as t:

        def extra(p):
            return t.extractfile("original-large-records/" + p).read()

        b = json.loads(extra("tests-budget.json"))
        e = json.loads(extra("environment.json"))
        assert (
            b["child_returncode"] == 0
            and b["reason"] is None
            and int(t.extractfile("large.exit").read()) == 0
        )
        assert b["watchdog_sha256"] == sha(
            (root / "run_with_disk_budget_v2.py").read_bytes()
        )
        assert (
            e["source_sha256"] == m["files"]
            and e["revision"] == m["revision"]
            and e["pytest_exit"] == 0
            and e["device"] == env["device"]
        )
        assert all(env["versions"][k] == v for k, v in e["versions"].items()) and all(
            env["flags"][k] == v for k, v in e["flags"].items()
        )
        x = ET.fromstring(extra("tests.xml"))
        assert len(list(x.iter("testcase"))) == 5 and not any(
            list(x.iter(k)) for k in ("skipped", "error", "failure")
        )
        assert {i.attrib["name"] for i in x.iter("testcase")} == skipped
        print("5 original skips matched and passed separately")
