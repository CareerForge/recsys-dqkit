from rqcheck.bench.datasets import registry
def test_benchmark_registry_has_expected():
    assert {'movielens25m','retailrocket','mind-small','kuairand','otto','amazon-reviews'}.issubset(set(registry.keys()))
