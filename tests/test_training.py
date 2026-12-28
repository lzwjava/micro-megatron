import tempfile
import unittest

import torch

from micro_megatron import Config, GPT, Mesh, Parallel, load_model, train_step
from micro_megatron.checkpoint import restore, save
from micro_megatron.training import batch


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = Config(2, 2, 16, 8)
        self.parallel = Parallel(Mesh())
        self.tokens = batch(torch.arange(100), self.cfg, Mesh(), 1, 4)

    def test_causal_attention(self):
        model = GPT(self.cfg)
        prefix = self.tokens[:, :4]
        torch.testing.assert_close(model(prefix), model(self.tokens[:, :-1])[:, :4])

    def test_accumulation_matches_full_batch(self):
        dense, split = GPT(self.cfg), GPT(self.cfg)
        for model, size in [(dense, 4), (split, 1)]:
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            train_step(model, self.parallel, optimizer, self.tokens, size)
        torch.testing.assert_close(dense.state_dict(), split.state_dict())

    def test_resume_preserves_adam_moments(self):
        model = GPT(self.cfg)
        optimizer = torch.optim.AdamW(model.parameters())
        train_step(model, self.parallel, optimizer, self.tokens, 2)
        with tempfile.TemporaryDirectory() as root:
            directory = save(root, 1, model, optimizer)
            copy = load_model(directory)
            resumed = torch.optim.AdamW(copy.parameters())
            self.assertEqual(restore(directory, copy, resumed), 1)
        next_batch = batch(torch.arange(100), self.cfg, Mesh(), 2, 4)
        train_step(model, self.parallel, optimizer, next_batch, 2)
        train_step(copy, self.parallel, resumed, next_batch, 2)
        torch.testing.assert_close(
            model.state_dict(), copy.state_dict(), atol=0, rtol=0
        )

    def test_groups(self):
        mesh = Mesh(2, 2, 8)
        self.assertEqual(list(mesh.groups(0)), [[0, 4], [1, 5], [2, 6], [3, 7]])
        self.assertEqual(list(mesh.groups(1)), [[0, 2], [1, 3], [4, 6], [5, 7]])
        self.assertEqual(list(mesh.groups(2)), [[0, 1], [2, 3], [4, 5], [6, 7]])

    def test_reject_incomplete_shards(self):
        with self.assertRaises(ValueError):
            self.cfg.validate(Mesh(4, 1, 4))
