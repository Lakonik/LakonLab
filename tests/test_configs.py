"""Check that every config loads and only refers to registered classes.

This catches renamed or removed classes without downloading weights or
needing a GPU.
"""

import glob
import os

import pytest
from mmcv import Config
from mmcv.runner import HOOKS

import lakonlab.datasets  # noqa: F401  (registers datasets)
import lakonlab.evaluation  # noqa: F401  (registers metrics and eval hooks)
import lakonlab.models  # noqa: F401  (registers models and modules)
import lakonlab.runner  # noqa: F401  (registers runner hooks)
from lakonlab.datasets.builder import DATASETS
from lakonlab.evaluation.builder import METRICS
from lakonlab.models.builder import MODELS, MODULES

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Files starting with `_` are shared fragments merged in via `_base_`.
CONFIGS = sorted(
    os.path.relpath(path, REPO_ROOT).replace(os.sep, '/')
    for path in glob.glob(os.path.join(REPO_ROOT, 'configs', '**', '*.py'), recursive=True)
    if not os.path.basename(path).startswith('_'))

# Keys whose dicts carry a `type` that is not a registered class.
NON_REGISTRY_KEYS = {'log_cfgs'}


def find_types(obj, path=''):
    """Yield (path, type_name) for every dict with a string `type` key."""
    if isinstance(obj, dict):
        type_name = obj.get('type')
        if isinstance(type_name, str):
            yield path, type_name
        for key, value in obj.items():
            if key not in NON_REGISTRY_KEYS:
                yield from find_types(value, f'{path}.{key}')
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            yield from find_types(value, f'{path}[{i}]')


def check_registered(entries, registries):
    missing = [
        f'{path}: {type_name}' for path, type_name in entries
        if not any(type_name in registry.module_dict for registry in registries)]
    assert not missing, 'Unregistered types:\n' + '\n'.join(missing)


def test_configs_found():
    assert CONFIGS


@pytest.mark.parametrize('config_path', CONFIGS)
def test_config_types_registered(config_path):
    cfg = Config.fromfile(os.path.join(REPO_ROOT, config_path))
    assert 'model' in cfg

    check_registered(find_types(cfg.model, 'model'), [MODELS, MODULES])

    if 'data' in cfg:
        data_entries = [
            entry for key in ('train', 'val', 'test') if key in cfg.data
            for entry in find_types(cfg.data[key], f'data.{key}')]
        check_registered(data_entries, [DATASETS])

    for i, eval_cfg in enumerate(cfg.get('evaluation', [])):
        if 'type' in eval_cfg:
            check_registered([(f'evaluation[{i}]', eval_cfg['type'])], [HOOKS])
        check_registered(find_types(eval_cfg.get('metrics', []), f'evaluation[{i}].metrics'), [METRICS])

    check_registered(find_types(cfg.get('custom_hooks', []), 'custom_hooks'), [HOOKS])
