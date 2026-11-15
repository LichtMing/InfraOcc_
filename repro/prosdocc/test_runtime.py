"""Exercise the actual legacy MMCV/current PyTorch DDP forward boundary."""
import tempfile
import unittest
import torch
import torch.distributed as dist

from .compat import install


class RuntimeCompatibilityTest(unittest.TestCase):
    def test_mmcv_ddp_forward_backward_and_update(self):
        install()
        from mmcv.parallel import MMDistributedDataParallel
        with tempfile.TemporaryDirectory() as temporary:
            dist.init_process_group('gloo', init_method='file://'+temporary+'/gloo',
                                    rank=0, world_size=1)
            try:
                model = MMDistributedDataParallel(torch.nn.Linear(3, 2))
                optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
                previous = model.module.weight.detach().clone()
                loss = model(torch.ones(1, 3)).square().mean()
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()
                optimizer.step()
                self.assertFalse(torch.equal(previous, model.module.weight))
            finally:
                dist.destroy_process_group()


if __name__ == '__main__':
    unittest.main()
