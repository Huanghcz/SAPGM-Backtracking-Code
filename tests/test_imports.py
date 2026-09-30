def test_public_package_imports():
    import sapgm_benchmark

    assert sapgm_benchmark.__version__
    assert callable(sapgm_benchmark.create_test_problems)


def test_legacy_package_imports():
    import nonsmooth_benchmark

    assert nonsmooth_benchmark.__version__
    assert callable(nonsmooth_benchmark.create_test_problems)


def test_algorithm_modules_expose_optimize_process():
    from sapgm_benchmark.algorithms import (
        esgdm,
        mpb,
        msgdb,
        sapgm_backtracking,
        sapgm_oneprox,
        sapgm_oneprox_modified,
        steepest_descent,
    )

    modules = [esgdm, mpb, msgdb, sapgm_backtracking, sapgm_oneprox, sapgm_oneprox_modified, steepest_descent]
    assert all(callable(module.optimize_process) for module in modules)
