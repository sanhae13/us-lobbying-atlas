from legmap import eval_tables as ev


def test_result_tables_build():
    fusion, models, context = ev.load_results("fusion"), ev.load_results("models"), ev.load_results("context")
    t = ev.settings_table(fusion)
    assert len(t) == len(ev.SETTINGS) and t["Top 5 vs baseline"].abs().max() < 1
    assert len(ev.groups_table(fusion)) == 4
    assert len(ev.k_table(fusion)) == 5
    assert len(ev.models_table(models)) == 4
    assert ev.context_table(context).shape == (3, 4)
