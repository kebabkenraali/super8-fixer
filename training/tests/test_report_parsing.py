"""Regression test: both repair-report formats give the same frame-line percentage.

The current report has an 'after' column between the classifier score and the
frame line. A numeric 'after' (e.g. 0.70) must never be read as the line.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emulate_from_report import parse_report  # noqa: E402

OLD = """start     end       frames  confidence  model  frame line (%)  action
00:10.00  00:12.00  50      1.20  0.85   48               REPAIRED
"""
NEW = """start     end       frames  confidence  model  after  frame line (%)  action
00:10.00  00:12.00  50      1.20  0.85   0.70   48               REPAIRED
00:20.00  00:22.00  50      1.10  -      -      30               skipped (not a slip)
"""


def _parse(text):
    fd, path = tempfile.mkstemp(suffix=".txt", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        return parse_report(path, 25.0)
    finally:
        os.remove(path)


def test_old_format():
    r = _parse(OLD)
    assert len(r) == 1
    assert r[0].line_pct == 48.0
    assert r[0].action == "REPAIRED"


def test_new_format_with_numeric_after():
    r = _parse(NEW)
    assert len(r) == 2
    assert r[0].line_pct == 48.0, f"got {r[0].line_pct}"
    assert r[0].model_p == 0.85
    assert r[0].action == "REPAIRED"
    assert r[1].line_pct == 30.0
    assert r[1].action == "skipped (not a slip)"


if __name__ == "__main__":
    test_old_format()
    test_new_format_with_numeric_after()
    print("report parsing OK")
