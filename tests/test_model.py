"""PyTorch tests. Run with `pytest -q` (no downloads, no ShapeNet, CPU is enough)."""
import copy
import glob
import json
import os
import shutil
import tempfile
import unittest

import cv2
import numpy as np

try:
    import torch
    import timm          # noqa: F401
    import torchvision   # noqa: F401
    import tensorboardX  # noqa: F401
    import easydict      # noqa: F401
except ImportError as error:
    raise unittest.SkipTest(f'missing dependency: {error.name}')

import utils.binvox_rw
import utils.checkpoint
import utils.data_transforms
import utils.helpers
from config import cfg
from core.forward import forward_volumes
from core.test import test_net
from core.train import build_models, build_optimizer, train_net, train_step
from models.cross_view_attention import CrossViewAttention, SpatialCrossViewAttention
from models.decoder import Decoder
from models.refiner import Refiner


def config(**network):
    c = copy.deepcopy(cfg)
    c.NETWORK.PRETRAINED = False
    for key, value in network.items():
        c.NETWORK[key] = value
    return c


class ModelTests(unittest.TestCase):
    def test_init_leaves_backbones_untouched(self):
        torch.manual_seed(0)
        from models.encoder import Encoder
        encoder = Encoder(config())
        before = [p.detach().clone() for p in encoder.backbone_parameters()]
        encoder.init_new_layers(utils.helpers.init_weights)
        for old, new in zip(before, encoder.backbone_parameters()):
            self.assertTrue(torch.equal(old, new))

    def test_spatial_attention(self):
        torch.manual_seed(0)
        module = SpatialCrossViewAttention(config(), 512).eval()
        x = torch.randn(2, 3, 512, 7, 7)
        torch.testing.assert_close(module(x), x)                      # untrained = identity
        torch.nn.init.normal_(module.expand.weight, std=0.1)
        order = [2, 0, 1]
        torch.testing.assert_close(module(x[:, order]), module(x)[:, order], rtol=1e-4, atol=1e-4)

    def test_legacy_attention_modes_share_weights(self):
        a = CrossViewAttention(config(ATTENTION_MODE='legacy'), 512)
        b = CrossViewAttention(config(ATTENTION_MODE='fixed_scale'), 512)
        b.load_state_dict(a.state_dict())
        x = torch.randn(1, 3, 512, 7, 7)
        self.assertEqual(a(x).shape, b(x).shape)

    def test_decoder_modes(self):
        for mode in ('pool', 'reshape'):
            raw, volumes = Decoder(config(DECODER_MODE=mode))(torch.randn(2, 3, 256, 7, 7))
            self.assertEqual(tuple(volumes.shape), (2, 3, 32, 32, 32))
            self.assertEqual(tuple(raw.shape), (2, 3, 9, 32, 32, 32))

    def test_residual_refiner_is_identity_with_zero_delta(self):
        refiner = Refiner(config()).eval()
        torch.nn.init.zeros_(refiner.layer8[0].weight)
        x = torch.randn(2, 32, 32, 32)
        torch.testing.assert_close(refiner(x), x)

    def test_single_view_step_does_not_touch_merger(self):
        c = config()
        torch.manual_seed(0)
        models = {k: m.train() for k, m in build_models(c).items()}
        optimizer, _ = build_optimizer(c, models)
        before = copy.deepcopy(models['merger'].state_dict())
        scaler = torch.amp.GradScaler('cpu', enabled=False)
        losses = train_step(c, models, optimizer, scaler, torch.randn(2, 1, 3, 224, 224),
                            (torch.rand(2, 32, 32, 32) > 0.9).float(), 0, torch.device('cpu'))
        self.assertTrue(all(np.isfinite(losses)))
        for key, value in models['merger'].state_dict().items():
            self.assertTrue(torch.equal(before[key], value), key)

    def test_color_order_and_no_clipping(self):
        image = np.zeros((1, 2, 2, 3), np.float64)
        image[..., 2] = 1.0                                     # pure red in BGR
        out = utils.data_transforms.ToColorOrder('RGB')(image)
        np.testing.assert_array_equal(out[0, 0, 0], [1.0, 0.0, 0.0])


class EndToEndTest(unittest.TestCase):
    def test_train_resume_and_test(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        rng = np.random.default_rng(0)
        for name in ('a', 'b', 'c', 'd'):
            os.makedirs(f'{root}/img/0/{name}/rendering')
            os.makedirs(f'{root}/vox/0/{name}')
            for view in range(3):
                image = (rng.random((137, 137, 4)) * 255).astype(np.uint8)
                cv2.imwrite(f'{root}/img/0/{name}/rendering/{view:02d}.png', image)
            voxels = np.zeros((32, 32, 32), bool)
            voxels[8:24, 10:22, 12:20] = True
            with open(f'{root}/vox/0/{name}/model.binvox', 'wb') as file:
                utils.binvox_rw.Voxels(voxels, [32, 32, 32], [0, 0, 0], 1, 'xyz').write(file)
        with open(f'{root}/taxonomy.json', 'w') as file:
            json.dump([{'taxonomy_id': '0', 'taxonomy_name': 'fake', 'train': ['a', 'b'],
                        'val': ['c'], 'test': ['d']}], file)

        c = config()
        c.DATASETS.SHAPENET.TAXONOMY_FILE_PATH = f'{root}/taxonomy.json'
        c.DATASETS.SHAPENET.RENDERING_PATH = f'{root}/img/%s/%s/rendering/%02d.png'
        c.DATASETS.SHAPENET.VOXEL_PATH = f'{root}/vox/%s/%s/model.binvox'
        c.CONST.BATCH_SIZE, c.CONST.NUM_WORKER = 2, 0
        c.TRAIN.NUM_EPOCHS = 1
        c.DIR.OUT_PATH = f'{root}/out'
        train_net(copy.deepcopy(c))
        last = glob.glob(f'{root}/out/*/checkpoints/checkpoint-last.pth')[0]

        resume = copy.deepcopy(c)
        resume.CONST.WEIGHTS, resume.TRAIN.RESUME_TRAIN, resume.TRAIN.NUM_EPOCHS = last, True, 2
        train_net(resume)
        epochs = sorted(utils.checkpoint.read(p)['epoch_idx']
                        for p in glob.glob(f'{root}/out/*/checkpoints/checkpoint-last.pth'))
        self.assertEqual(epochs, [0, 1])

        for views in (1, 3):
            t = copy.deepcopy(c)
            t.CONST.WEIGHTS, t.CONST.N_VIEWS_RENDERING = last, views
            summary = test_net(t, split='test')
            self.assertEqual(summary['overall']['n_samples'], 1)
            self.assertIn('fscore@0.01', summary['overall'])


class EfficiencyTests(unittest.TestCase):
    def test_accumulation_matches_full_batch(self):
        """Eval mode fixes BatchNorm and dropout, so two micro-batches must equal one batch."""
        c = config()
        c.TRAIN.GRAD_CLIP = 1e9
        torch.manual_seed(0)
        full = {k: m.eval() for k, m in build_models(c).items()}
        split = copy.deepcopy(full)
        images = torch.randn(4, 1, 3, 224, 224)
        truth = (torch.rand(4, 32, 32, 32) > 0.9).float()
        scaler = torch.amp.GradScaler('cpu', enabled=False)
        cpu = torch.device('cpu')

        def sgd(models):
            return torch.optim.SGD(models['decoder'].parameters(), lr=1.0)

        train_step(c, full, sgd(full), scaler, images, truth, 0, cpu)
        optimizer = sgd(split)
        for i in range(2):
            part = slice(2 * i, 2 * i + 2)
            train_step(c, split, optimizer, scaler, images[part], truth[part], 0, cpu,
                       first=i == 0, last=i == 1, group_size=2)
        for a, b in zip(full['decoder'].parameters(), split['decoder'].parameters()):
            torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)

    def test_gradient_checkpointing_gives_same_gradients(self):
        from models.swin_transformer import SwinTransformer
        torch.manual_seed(0)
        plain = SwinTransformer(config(), pretrained=False).train()
        saving = copy.deepcopy(plain)
        saving.cfg = config()
        saving.cfg.TRAIN.GRAD_CHECKPOINT = True
        x = torch.randn(2, 3, 224, 224)
        grads = []
        for model in (plain, saving):
            torch.manual_seed(1)
            sum(f.mean() for f in model(x)).backward()
            grads.append(model.model.patch_embed.proj.weight.grad.clone())
        torch.testing.assert_close(grads[0], grads[1])
