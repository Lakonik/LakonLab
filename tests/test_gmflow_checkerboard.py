"""End-to-end CPU smoke test of the GMFlow 2D checkerboard model.

Builds the model from its real config and runs one training step and one
sampling step, which exercises the model, diffusion, loss, and EMA paths.
"""

import os

import pytest
import torch
from mmcv import Config
from mmcv.runner import build_optimizer

from lakonlab.datasets import build_dataset
from lakonlab.models import build_model

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(REPO_ROOT, 'configs', 'gmflow', 'gmmlp_k64_checkerboard.py')
BATCH_SIZE = 16


@pytest.fixture(scope='module')
def cfg():
    return Config.fromfile(CONFIG)


@pytest.fixture
def model(cfg):
    torch.manual_seed(0)
    return build_model(cfg.model, train_cfg=cfg.train_cfg, test_cfg=cfg.test_cfg)


@pytest.fixture
def batch(cfg):
    torch.manual_seed(0)
    # The default dataset size is 1e8 samples; a small one is enough here.
    dataset = build_dataset(dict(cfg.data.train, n_samples=BATCH_SIZE))
    return dict(x=torch.stack([dataset[i]['x'] for i in range(BATCH_SIZE)]))


def test_checkerboard_data(batch):
    x = batch['x']
    assert x.shape == (BATCH_SIZE, 2)
    assert torch.isfinite(x).all()


def test_train_step_updates_weights(cfg, model, batch):
    optimizer = {key: build_optimizer(getattr(model, key), opt_cfg)
                 for key, opt_cfg in cfg.optimizer.items()}
    params_before = [p.detach().clone() for p in model.diffusion.parameters()]

    outputs = model.train_step(batch, optimizer)

    assert outputs['num_samples'] == BATCH_SIZE
    assert outputs['log_vars']
    for name, value in outputs['log_vars'].items():
        assert torch.isfinite(torch.tensor(value)), f'{name} is not finite: {value}'
    assert any(not torch.equal(before, after)
               for before, after in zip(params_before, model.diffusion.parameters())), \
        'train_step did not update any weights'


def test_val_step_samples(model, batch):
    outputs = model.val_step(batch, test_cfg_override=dict(num_timesteps=2))

    assert outputs['num_samples'] == BATCH_SIZE
    assert outputs['pred_x'].shape == (BATCH_SIZE, 2, 1, 1)
    assert torch.isfinite(outputs['pred_x']).all()
