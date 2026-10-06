"""Keep routine tests on CPU; local corpus checks are explicitly opt-in."""
import pytest


def pytest_addoption(parser):
    parser.addoption('--with-local-data', action='store_true',
                     help='Also check private local corpora (not available in a clean checkout)')


def pytest_configure(config):
    config.addinivalue_line('markers', 'local_data: requires private local dataset files')
    import mlx.core as mx
    mx.set_default_device(mx.cpu)


def pytest_collection_modifyitems(config, items):
    if not config.getoption('--with-local-data'):
        skip = pytest.mark.skip(reason='Private corpus check; opt in with --with-local-data')
        for item in items:
            if 'local_data' in item.keywords:
                item.add_marker(skip)
