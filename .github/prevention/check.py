"""Run the reviewed test on clean and deliberately regressed temporary copies."""
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

source = Path(sys.argv[1]).resolve() / '.'
controls = Path(__file__).resolve().parents[2] / '.'
test = 'tests/test_privacy.py'
target = 'backend/privacy.py'
before = 'if cls == PERSON:'
after = 'if cls == PERSON and y2 - y1 <= h * .25:'


def check(mutant):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp) / "worker"
        root.mkdir()
        for pattern in 'backend/__init__.py backend/privacy.py'.split():
            for path in source.glob(pattern):
                relative = path.relative_to(source)
                dest = root / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(path.read_bytes())
        (root / test).parent.mkdir(parents=True, exist_ok=True)
        (root / test).write_bytes((controls / test).read_bytes())
        if mutant:
            path = root / target
            original = path.read_text()
            if original.count(before) != 1:
                raise SystemExit("Review the mutation site")
            path.write_text(original.replace(before, after))
        case = 'test_redact_blurs_large_person_pixels'
        selection = test + "::" + case if mutant else test
        cmd = [sys.executable, "-IB", "-m", "pytest", "-q", "-o", "pythonpath=.",
               "--junitxml=result.xml", selection]
        result = subprocess.run(cmd, cwd=root, timeout=60)
        suite = ET.parse(root / "result.xml")
        cases = suite.findall(".//testcase")
        if (result.returncode != int(mutant) or suite.findall(".//skipped") or
                suite.findall(".//error") or case not in [c.get("name") for c in cases]):
            raise SystemExit("Missing test, skipped test or unexpected test exit")
        failures = suite.findall(".//failure")
        if len(failures) != int(mutant) or (mutant and
                'assert 0 == 1' not in failures[0].get("message", "")):
            raise SystemExit("Unexpected assertion failure")

check(False)
check(True)
print("Clean test passed and the expected assertion caught the regression.")
