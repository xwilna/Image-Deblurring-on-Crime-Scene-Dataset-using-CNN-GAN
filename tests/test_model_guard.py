"""Model code must import cleanly with or without PyTorch installed."""
import pytest

from src import model


def test_torch_flag_is_bool():
    assert isinstance(model.TORCH_AVAILABLE, bool)


def test_builders_behave_according_to_torch_availability():
    if model.TORCH_AVAILABLE:
        import torch
        generator = model.build_generator(base_channels=8)
        out = generator(torch.randn(1, 3, 128, 128))
        assert out.shape == (1, 3, 128, 128)
        discriminator = model.build_discriminator(base_channels=8)
        assert discriminator(torch.randn(1, 3, 128, 128)).shape[1] == 1
    else:
        with pytest.raises(ImportError, match="requirements-torch"):
            model.build_generator()
