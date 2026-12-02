import os
import tempfile
import unittest

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from transformers import EsmConfig, EsmModel

import flashppi  # noqa: F401
from flashppi.config import ModelConfig
from flashppi.device import (
    get_autocast_params,
    get_default_device,
    get_device_rng_state,
    is_npu_available,
    max_memory_allocated_mb,
    patch_npu_sdpa,
    set_device_rng_state,
    supports_non_blocking,
)
from flashppi.loss import ContactLoss, GradCacheClipLoss, PPIGradientCache
from flashppi.model import FlashPPIModel


def _create_local_tiny_esm(tmpdir: str) -> str:
    """Save a tiny offline ESM2 model so FlashPPIModel tests run without network access."""
    cfg = EsmConfig(
        vocab_size=33,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        pad_token_id=1,
        position_embedding_type="rotary",
        max_position_embeddings=128,
    )
    esm = EsmModel(cfg)
    model_dir = os.path.join(tmpdir, "esm_tiny")
    esm.save_pretrained(model_dir)
    return model_dir


@unittest.skipUnless(is_npu_available(), "Ascend NPU not available")
class TestNPUCompatibility(unittest.TestCase):
    def test_device_helpers(self):
        self.assertTrue(is_npu_available())
        self.assertEqual(get_default_device(), "npu")
        self.assertEqual(get_autocast_params("npu:0"), ("npu", torch.float16))
        self.assertEqual(get_autocast_params(torch.device("npu")), ("npu", torch.float16))
        self.assertTrue(supports_non_blocking("npu:0"))
        self.assertIsNotNone(max_memory_allocated_mb("npu:0"))

    def test_sdpa_4d_bool_mask_patch(self):
        patch_npu_sdpa()
        device = torch.device("npu:0")
        torch.manual_seed(0)
        b_size, n_heads, seq_len = 2, 8, 37

        for dtype in (torch.float16, torch.bfloat16):
            for head_dim in (64, 160):
                q = torch.randn(b_size, n_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
                k = torch.randn(b_size, n_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)
                v = torch.randn(b_size, n_heads, seq_len, head_dim, device=device, dtype=dtype, requires_grad=True)

                attn_mask_1d = torch.ones(b_size, seq_len, device=device, dtype=torch.bool)
                attn_mask_1d[0, 25:] = False
                # Reproduces the [B, 1, 1, L] boolean mask from remote tattabio/flashppi
                mask_4d = attn_mask_1d.unsqueeze(1).unsqueeze(2).bool()

                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_4d, dropout_p=0.0, is_causal=False)
                self.assertFalse(torch.isnan(out).any().item())
                out.sum().backward()
                self.assertIsNotNone(q.grad)
                self.assertFalse(torch.isnan(q.grad).any().item())

                ref = F.scaled_dot_product_attention(
                    q.detach().cpu().float(),
                    k.detach().cpu().float(),
                    v.detach().cpu().float(),
                    attn_mask=mask_4d.cpu(),
                    dropout_p=0.0,
                    is_causal=False,
                )
                max_diff = (out.detach().cpu().float() - ref).abs().max().item()
                self.assertLess(max_diff, 1e-2)

    def test_flashppi_model_forward_backward_npu(self):
        device = torch.device("npu:0")
        with tempfile.TemporaryDirectory() as tmpdir:
            plm_dir = _create_local_tiny_esm(tmpdir)
            cfg = ModelConfig(
                plm_model_name=plm_dir,
                clip_embed_dim=32,
                contact_embed_dim=64,
                max_len=32,
                num_frozen_layers=1,
            )
            valid_keys = torch.tensor([1_000_002, 2_000_001], dtype=torch.long)
            model = FlashPPIModel(
                cfg,
                swap_self_negative=True,
                contact_random_neg_ratio=1.0,
                contact_self_neg_ratio=1.0,
                contact_hard_neg_ratio=1.0,
                valid_keys_tensor=valid_keys,
            ).to(device)
            model.gradient_checkpointing_enable()
            model.train()

            b_size, seq_len = 4, 18
            s1_ids = torch.randint(2, 30, (b_size, seq_len), device=device)
            s2_ids = torch.randint(2, 30, (b_size, seq_len), device=device)
            s1_mask = torch.ones((b_size, seq_len), dtype=torch.long, device=device)
            s2_mask = torch.ones((b_size, seq_len), dtype=torch.long, device=device)
            s1_mask[0, 12:] = 0
            s2_mask[1, 14:] = 0
            c1 = torch.tensor([1, 3, 5, 7], dtype=torch.long, device=device)
            c2 = torch.tensor([2, 4, 6, 8], dtype=torch.long, device=device)

            with torch.autocast("npu", dtype=torch.bfloat16):
                q, k, contact_logits, logit_scale, valid_mask, _, _ = model(
                    s1_ids, s2_ids, s1_mask, s2_mask, c1, c2
                )
                loss = q.sum() + k.sum() + contact_logits[valid_mask].mean() + logit_scale * 0.0
            loss.backward()

            self.assertFalse(torch.isnan(contact_logits).any().item())
            self.assertIsNotNone(model.contact_head.q_proj.weight.grad)
            self.assertFalse(torch.isnan(model.contact_head.q_proj.weight.grad).any().item())

    def test_grad_cache_step_npu(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            plm_dir = _create_local_tiny_esm(tmpdir)
            cfg = ModelConfig(
                plm_model_name=plm_dir,
                clip_embed_dim=32,
                contact_embed_dim=64,
                max_len=32,
            )
            valid_keys = torch.tensor([1_000_002, 2_000_001], dtype=torch.long)
            model = FlashPPIModel(
                cfg,
                swap_self_negative=True,
                contact_random_neg_ratio=1.0,
                contact_self_neg_ratio=1.0,
                contact_hard_neg_ratio=0.0,
                valid_keys_tensor=valid_keys,
            )
            accelerator = Accelerator(mixed_precision="bf16")
            self.assertEqual(accelerator.device.type, "npu")

            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            model, optimizer = accelerator.prepare(model, optimizer)

            clip_loss_fn = GradCacheClipLoss(
                rank=accelerator.process_index,
                world_size=accelerator.num_processes,
                valid_keys_tensor=valid_keys,
            )
            contact_loss_fn = ContactLoss(use_focal_loss=True)
            grad_cache = PPIGradientCache(
                model=model,
                chunk_size=2,
                clip_loss_fn=clip_loss_fn,
                contact_loss_fn=contact_loss_fn,
                contact_weight=1.0,
                accelerator=accelerator,
                clip_weight=0.1,
            )

            # Verify NPU RNG state save/restore roundtrip
            rng_state = get_device_rng_state(accelerator.device)
            self.assertIsNotNone(rng_state)
            set_device_rng_state(rng_state, accelerator.device)

            b_size, seq_len = 4, 16
            s1_mask = torch.ones((b_size, seq_len), dtype=torch.long)
            s2_mask = torch.ones((b_size, seq_len), dtype=torch.long)
            s1_mask[0, 10:] = 0
            s2_mask[2, 11:] = 0
            targets = torch.zeros((b_size, seq_len - 2, seq_len - 2), dtype=torch.bool)
            targets[:, 2, 3] = True

            batch = {
                "seq1_tokens": {
                    "input_ids": torch.randint(2, 30, (b_size, seq_len)),
                    "attention_mask": s1_mask,
                },
                "seq2_tokens": {
                    "input_ids": torch.randint(2, 30, (b_size, seq_len)),
                    "attention_mask": s2_mask,
                },
                "contact_target": targets,
                "seq1_cluster": torch.tensor([1, 3, 5, 7], dtype=torch.long),
                "seq2_cluster": torch.tensor([2, 4, 6, 8], dtype=torch.long),
            }

            model.train()
            clip_val, contact_val, scale_val, top1 = grad_cache.step(batch)
            self.assertTrue(torch.isfinite(torch.tensor(clip_val)).item())
            self.assertTrue(torch.isfinite(torch.tensor(contact_val)).item())
            self.assertTrue(torch.isfinite(torch.tensor(scale_val)).item())
            self.assertGreaterEqual(top1, 0.0)

            unwrapped = accelerator.unwrap_model(model)
            for param in (
                unwrapped.logit_scale,
                unwrapped.head_q.head.w1.weight,
                unwrapped.head_k.head.w1.weight,
                unwrapped.contact_head.q_proj.weight,
            ):
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all().item())

            optimizer.step()
            optimizer.zero_grad()


if __name__ == "__main__":
    unittest.main()
