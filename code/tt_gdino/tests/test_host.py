"""Host-only checks of the constant tables against transformers."""

import torch


def test_window_mask_equals_transformers():
    from transformers import SwinConfig
    from transformers.models.swin.modeling_swin import SwinLayer

    from tt_gdino.swin import window_mask

    layer = SwinLayer(SwinConfig(), dim=96, input_resolution=(120, 160), num_heads=3, shift_size=3)
    want = layer.get_attn_mask(126, 161, torch.float32, "cpu")
    assert torch.equal(window_mask(126, 161, 3), want)


def test_proposals_equal_transformers():
    from transformers.models.grounding_dino.modeling_grounding_dino import GroundingDinoModel

    from tt_gdino.heads import proposals
    from tt_gdino.levels import spatial_shapes

    shapes = spatial_shapes(480, 640)
    s = sum(h * w for h, w in shapes)

    class Stub:
        def enc_output(self, x):
            return x

        def enc_output_norm(self, x):
            return x

    x = torch.ones(1, s, 4)
    query, want = GroundingDinoModel.generate_encoder_output_proposals(Stub(), x, torch.zeros(1, s, dtype=bool), shapes)
    logit, valid = proposals(shapes)
    assert torch.equal(logit, want)
    assert torch.equal(query[..., 0], valid[..., 0].float())


def test_forced_proposals_in_the_cpu_reference():
    """Forced with the model's own 900 (here 5) proposals the forward is unchanged; with them reversed the queries are."""
    from transformers import BertConfig, GroundingDinoConfig, SwinConfig

    from tt_gdino import reference

    config = GroundingDinoConfig(
        backbone_config=SwinConfig(embed_dim=8, depths=[1, 1, 1, 1], num_heads=[1, 1, 2, 2], window_size=2,
                                   out_indices=[2, 3, 4]),
        text_config=BertConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=32),
        d_model=256, encoder_layers=1, decoder_layers=2, encoder_ffn_dim=32, decoder_ffn_dim=32, num_queries=5,
    )
    model = reference.random_model(config)
    inputs = reference.random_inputs(height=64, width=64)
    free = reference.forward(model, inputs)
    same = reference.forward(model, inputs, forced_idx=free["topk"])
    assert all(torch.equal(free[k], same[k]) for k in ("logits", "pred_boxes", "topk"))
    other = free["topk"].flip(1)
    turned = reference.forward(model, inputs, forced_idx=other)
    assert torch.equal(turned["topk"], other) and not torch.equal(turned["pred_boxes"], free["pred_boxes"])
