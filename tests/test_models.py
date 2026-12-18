import pytest
import torch

from ran.models import AttentionModule, build_model, count_parameters


@pytest.mark.parametrize("name", ["baseline", "attention", "naive_attention"])
def test_model_output_shape(name: str) -> None:
    model = build_model(name, width=8, modules_per_stage=1)
    logits = model(torch.randn(2, 3, 32, 32))
    assert logits.shape == (2, 10)
    assert count_parameters(model) > 0


def test_mask_is_soft_and_input_sized() -> None:
    module = AttentionModule(channels=8, mask_depth=2)
    x = torch.randn(2, 8, 16, 16)
    output = module(x)
    assert output.shape == x.shape
    assert module.last_mask is not None
    assert module.last_mask.shape == x.shape
    assert torch.all(module.last_mask >= 0)
    assert torch.all(module.last_mask <= 1)


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        build_model("mystery")
