"""Keep routine tests on CPU; local corpus checks are explicitly opt-in."""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        '--with-local-data',
        action='store_true',
        help='Also check private local corpora (not available in a clean checkout)',
    )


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


@pytest.fixture
def saved_model(tmp_path):
    import json

    import mlx.core as mx
    from tokenizers import Tokenizer, models, pre_tokenizers

    from slm.chat import SPECIAL_TOKENS
    from slm.model import LanguageModel, ModelConfig

    mx.set_default_device(mx.cpu)
    mx.random.seed(7)
    vocab = {token: i for i, token in enumerate((*SPECIAL_TOKENS, '[UNK]', 'hello', 'world', 'yes'))}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(list(SPECIAL_TOKENS))
    folder = tmp_path / 'model'
    folder.mkdir()
    tokenizer.save(str(folder / 'tokenizer.json'))
    config = dict(vocab_size=len(vocab), dim=16, layers=2, heads=2, hidden=32, context=64)
    (folder / 'config.json').write_text(json.dumps({'model': config}))
    checkpoint = folder / 'checkpoint-0000007'
    checkpoint.mkdir()
    (checkpoint / 'model_config.json').write_text(json.dumps(config))
    (folder / 'latest.json').write_text(json.dumps({'checkpoint': checkpoint.name}))
    model = LanguageModel(ModelConfig(**config))
    model.save_weights(str(checkpoint / 'model.safetensors'))
    return folder, tokenizer, model
