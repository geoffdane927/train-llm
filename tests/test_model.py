import unittest

import torch

from train_llm.model import TinyGPT


class TinyGPTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = TinyGPT(
            vocab_size=300,
            block_size=16,
            n_layer=2,
            n_head=4,
            n_embd=32,
            dropout=0.0,
        )
        self.model.eval()

    def test_forward_and_loss(self):
        tokens = torch.randint(0, 300, (2, 12))
        logits, loss = self.model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (2, 12, 300))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())

    def test_attention_is_causal(self):
        first = torch.randint(0, 300, (1, 8))
        changed_future = first.clone()
        changed_future[0, -1] = (changed_future[0, -1] + 1) % 300
        logits_a, _ = self.model(first)
        logits_b, _ = self.model(changed_future)
        # Changing the final token must not affect predictions at earlier positions.
        torch.testing.assert_close(logits_a[:, :-1, :], logits_b[:, :-1, :])

    def test_generation_appends_tokens(self):
        prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
        generated = self.model.generate(prompt, max_new_tokens=5, top_k=20)
        self.assertEqual(tuple(generated.shape), (1, 8))
        self.assertTrue(torch.equal(generated[:, :3], prompt))


if __name__ == "__main__":
    unittest.main()
