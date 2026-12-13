import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import eval_section as ev  # noqa: E402


def test_result_tables_build():
    fusion, models, context = ev._load("fusion"), ev._load("models"), ev._load("context")
    t = ev.settings_table(fusion)
    assert len(t) == len(ev.SETTINGS) and t["Top 5 vs baseline"].abs().max() < 1
    assert len(ev.groups_table(fusion)) == 4
    assert len(ev.k_table(fusion)) == 5
    assert len(ev.models_table(models)) == 4
    assert ev.context_table(context).shape == (3, 4)
