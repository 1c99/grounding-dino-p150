"""One test per block: the card block fed with the CPU's inputs, random weights. Development bar, not accuracy."""

import os

import pytest
import torch

ttnn = pytest.importorskip("ttnn")
if getattr(ttnn, "STAND_IN", False):
    pytest.skip("ttnn is the host tests' stand-in (conftest.py), not the real one", allow_module_level=True)

from tt_gdino import reference  # noqa: E402

pytestmark = pytest.mark.device

WEIGHTS = os.environ.get("TT_GDINO_WEIGHTS")
BAR = 0.999


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    keep = torch.isfinite(a) & torch.isfinite(b)
    a, b = a[keep] - a[keep].mean(), b[keep] - b[keep].mean()
    return float((a @ b) / (a.norm() * b.norm()))


@pytest.fixture(scope="module")
def cpu():
    """A random model, one CPU forward, and the inputs and outputs of one module of each kind."""
    if not WEIGHTS:
        pytest.skip("set TT_GDINO_WEIGHTS to the folder that holds config.json")
    model = reference.random_model(reference.config_from(WEIGHTS))
    m = model.model
    seen, hooks = {}, []

    def keep(name):
        def hook(_, args, kwargs, out):
            seen.setdefault(name, (args, kwargs, out))

        return hook

    layer = m.encoder.layers[0]
    for name, module in (
        ("fusion", layer.fusion_layer),
        ("text", layer.text_enhancer_layer),
        ("deform", layer.deformable_layer),
        ("decoder", m.decoder.layers[0]),
        ("bert", m.text_backbone),
        ("backbone", m.backbone.conv_encoder.model),
    ):
        hooks.append(module.register_forward_hook(keep(name), with_kwargs=True))
    inputs = reference.random_inputs()
    taps = reference.forward(model, inputs)
    for h in hooks:
        h.remove()
    return model, inputs, seen, taps


@pytest.fixture(scope="module")
def ctx():
    from tt_gdino import ops

    dev = ttnn.open_device(device_id=0)
    yield ops.Ctx(dev)
    ttnn.close_device(dev)


def shapes():
    from tt_gdino.levels import spatial_shapes

    return spatial_shapes(480, 640)


def check(ctx, got, want):
    got = ctx.get(got).reshape(want.shape)
    value = pcc(got, want)
    assert value >= BAR, f"pcc {value}"


def test_swin(ctx, cpu):
    from tt_gdino.swin import Swin

    model, inputs, seen, _ = cpu
    swin = Swin(ctx, model.model.backbone.conv_encoder.model, 480, 640)
    feats = swin(inputs["pixel_values"])
    for (got, _), want in zip(feats, seen["backbone"][2].feature_maps):
        check(ctx, got, want.permute(0, 2, 3, 1))


def test_neck(ctx, cpu):
    from tt_gdino.neck import Neck

    model, _, seen, taps = cpu
    maps = seen["backbone"][2].feature_maps
    feats = []
    for f in maps:
        h, w = f.shape[-2:]
        feats.append((ctx.put(f.flatten(2).transpose(1, 2)[None]), (h, w)))
    got = ttnn.concat(Neck(ctx, model.model.input_proj_vision)(feats), dim=2)
    check(ctx, got, taps["vision_in"])


def test_bert_and_projection(ctx, cpu):
    from tt_gdino.bert import Bert
    from tt_gdino.model import text_constants

    model, inputs, _, taps = cpu
    position_ids, attend, _ = text_constants(inputs["input_ids"])
    got = Bert(ctx, model)(inputs["input_ids"], inputs["token_type_ids"], position_ids, attend)
    check(ctx, got, taps["text_in"])


def test_fusion(ctx, cpu):
    from tt_gdino.encoder import Fusion

    model, _, seen, _ = cpu
    _, kw, ((v, _), (t, _)) = seen["fusion"]
    block = Fusion(ctx, model.model.encoder.layers[0].fusion_layer)
    gv, gt = block(ctx.put(kw["vision_features"][None]), ctx.put(kw["text_features"][None]))
    check(ctx, gv, v)
    check(ctx, gt, t)


def test_text_enhancer(ctx, cpu):
    from tt_gdino.encoder import TextEnhancer
    from tt_gdino.model import text_constants
    from tt_gdino.ops import MINUS

    model, inputs, seen, _ = cpu
    _, kw, out = seen["text"]
    _, attend, pos = text_constants(inputs["input_ids"])
    block = TextEnhancer(ctx, model.model.encoder.layers[0].text_enhancer_layer)
    mask = ctx.put(torch.where(attend, 0.0, MINUS)[None])
    got = block(ctx.put(kw["hidden_states"][None]), ctx.put(pos[None]), mask)
    check(ctx, got, out[0])


def test_deformable_layer(ctx, cpu):
    from tt_gdino.encoder import DeformableLayer
    from tt_gdino.model import encoder_refs, vision_positions

    model, _, seen, _ = cpu
    _, kw, out = seen["deform"]
    block = DeformableLayer(ctx, model.model.encoder.layers[0].deformable_layer, shapes())
    refs = ctx.put(encoder_refs(shapes()), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
    got = block(ctx.put(kw["hidden_states"][None]), ctx.put(vision_positions(model, shapes())[None]), refs)
    check(ctx, got, out[0])


def test_decoder_layer(ctx, cpu):
    from tt_gdino.decoder import DecoderLayer

    model, _, seen, _ = cpu
    _, kw, out = seen["decoder"]
    block = DecoderLayer(ctx, model.model.decoder.layers[0], shapes())
    ref = kw["reference_points"]  # (1,900,4,4): the same box for the four levels
    refs_xy = ctx.put(ref[..., :2].contiguous(), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
    wh = ctx.put(ref[:, :, 0, 2:].contiguous()[None])
    got = block(
        ctx.put(kw["hidden_states"][None]),
        ctx.put(kw["position_embeddings"][None]),
        ctx.put(kw["vision_encoder_hidden_states"][None]),
        ctx.put(kw["text_encoder_hidden_states"][None]),
        refs_xy,
        wh,
    )
    check(ctx, got, out[0])


def test_whole_model_with_the_cpu_proposals(ctx, cpu):
    from tt_gdino.model import TTGroundingDino

    model, inputs, _, taps = cpu
    out = TTGroundingDino(ctx.device, model)(inputs, forced_idx=taps["topk"])
    assert pcc(out["logits"], taps["logits"]) >= 0.99
    assert pcc(out["pred_boxes"], taps["pred_boxes"]) >= BAR
