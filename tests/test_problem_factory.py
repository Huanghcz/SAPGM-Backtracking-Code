def test_problem_factory_smoke():
    from sapgm_benchmark.problems import create_test_problems

    problems = create_test_problems(groups=["classical"], max_initial_points=2)
    assert problems
    assert problems[0]["name"] == "Prob01_Makela_CB3_DEM"
    assert len(problems[0]["initial_points"]) == 2
    assert callable(problems[0]["f_vec"])


def test_algorithm_registry_contains_new_methods():
    from sapgm_benchmark.algorithms import ALGORITHMS

    assert "SAPGM_OneProx_Modified" in ALGORITHMS
    assert "SD" in ALGORITHMS
