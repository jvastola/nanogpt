import json
import shutil
import subprocess
from zipfile import ZipFile

import numpy as np
import pytest

from fold_geometry import corners
from learn import build


def test_offline_payload(tmp_path):
    build.build(tmp_path)
    page = (tmp_path / build.PAGE).read_bytes()
    assert b"connect-src 'none'" in page
    assert page.count(b"</script>") == 1
    assert "</script>" not in build.embed({"title": "</script>"})
    assert b"/*GUIDE*/" not in page
    assert b"/*LESSONS*/" not in page
    with ZipFile(tmp_path / build.BUNDLE) as archive:
        prefix = "JV-Learning-Kit/"
        assert set(archive.namelist()) == {
            prefix + name for name in (build.PAGE, "README.md", *build.EXTRAS)
        }
        assert archive.read(prefix + build.PAGE) == page
        expanded = sum(item.file_size for item in archive.infolist())
    assert expanded + sum(path.stat().st_size for path in tmp_path.iterdir()) <= build.LIMIT


def test_lesson_cases_and_answer_indices():
    lessons = build.lessons()
    assert [lesson["id"] for lesson in lessons] == list(build.ORDER)
    problems = [q for lesson in lessons for q in lesson["questions"]]
    assert len({q["q"] for q in problems}) == len(problems) == 48
    assert all(sorted(q["order"]) == [0, 1, 2] and q["answer"] in q["order"] for q in problems)


@pytest.mark.skipif(not shutil.which("node"), reason="JavaScript reference test needs Node")
def test_all_fold_lab_settings_match_geometry():
    script = (build.HERE / "labs.js").read_text(encoding="utf-8") + """
const result = [];
for (let anchor = 26; anchor <= 54; anchor++)
  for (let bend = 0; bend <= 24; bend++)
    for (const rigid of [true, false])
      result.push(corners({anchor, bend, rigid}));
console.log(JSON.stringify(result));
"""
    actual = json.loads(subprocess.check_output(["node"], input=script, text=True))
    expected = [corners(anchor, bend, 8, 20, rigid)
                for anchor in range(26, 55) for bend in range(25) for rigid in (True, False)]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
