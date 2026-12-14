"""Real-time chunking (Black et al. 2025) sampler for pi0.5: d = 0, s = 4, exponential soft mask, PiGDM guidance (clip 5).

Plug into ``Pi05Policy(..., sampler=RTCSampler())`` and run with ``fermata.execution.Rule`` mode ``rtc`` (execute s=4 actions,
re-query). The executor adds ``obs['guide'] = (previous chunk, offset)``; the sampler keeps the previous *normalized* chunk of
each episode itself (the guidance target lives in normalized space) and uses only the offset. Without a guide (first query of an
episode) it samples unguided; every sample is stored as the next guidance target. Needs lerobot's pi05 internals (pinned rev).
"""
from __future__ import annotations

import torch

from fermata.execution import RTC_BETA, rtc_weights


class RTCSampler:
    def __init__(self, beta: float = RTC_BETA):
        self.beta, self.prev, self.owner = beta, {}, None

    def bind(self, policy):
        self.owner = policy  # Pi05Policy: exposes ``observations`` of the batch being sampled

    def reset(self, episode_id=None):
        self.prev.pop(episode_id, None)

    @torch.inference_mode(False)
    def __call__(self, policy, batch, noise):
        from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        model, observations = policy.model, self.owner.observations
        with torch.no_grad():
            images, img_masks = policy._preprocess_images(batch)
            tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
            prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, tokens, masks)
            att = model._prepare_attention_masks_4d(make_att_2d_masks(prefix_pad_masks, prefix_att_masks))
            model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
            _, kv = model.paligemma_with_expert.forward(
                attention_mask=att, position_ids=torch.cumsum(prefix_pad_masks, dim=1) - 1, past_key_values=None,
                inputs_embeds=[prefix_embs, None], use_cache=True)
        x = noise.clone().float()
        B, T, _ = x.shape
        adim = policy.config.output_features["action"].shape[0]  # guide only the real action dims; padded dims are untrained
        Y, W = torch.zeros_like(x), torch.zeros_like(x)
        for b, obs in enumerate(observations):
            guide, prev = obs.get("guide"), self.prev.get(obs["episode_id"])
            if guide is not None and prev is not None and 0 < guide[1] < T:
                Y[b, : T - guide[1]] = prev[guide[1]:]
                W[b, :, :adim] = torch.as_tensor(rtc_weights(guide[1], T), device=x.device)[:, None]
        guided = bool(W.any())
        dt = -1.0 / model.config.num_inference_steps
        for k in range(model.config.num_inference_steps):
            time = 1.0 + k * dt
            tt = torch.full((B,), time, dtype=torch.float32, device=x.device)
            if guided:
                with torch.enable_grad():
                    xg = x.detach().requires_grad_(True)
                    v = model.denoise_step(prefix_pad_masks, kv, xg, tt)
                    x1 = xg - time * v
                    corr = torch.autograd.grad(x1, xg, ((Y - x1) * W).detach())[0]
                tau = 1.0 - time
                gw = self.beta if tau == 0 else min(self.beta, (1 - tau) / tau * ((1 - tau) ** 2 + tau**2) / (1 - tau) ** 2)
                v = v.detach() - gw * corr
            else:
                with torch.no_grad():
                    v = model.denoise_step(prefix_pad_masks, kv, x, tt)
            x = (x + dt * v).detach()
        for b, obs in enumerate(observations):
            self.prev[obs["episode_id"]] = x[b].detach().clone()
        return x[:, :, :adim]
