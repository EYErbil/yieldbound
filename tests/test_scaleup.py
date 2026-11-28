"""The PyTorch networks of src.scaleup (skipped where PyTorch is not installed)."""
import numpy as np

try:
    import torch
    from src import scaleup as su
except ImportError:                                        # the base environment has no PyTorch
    torch = None


def test_torch_profile_matches_the_numpy_model():
    if torch is None:
        return
    rng = np.random.default_rng(0)
    th = np.c_[rng.uniform(0.02, 0.9, 50), rng.uniform(0.25, 1.1, 50), rng.uniform(-5, 2, 50), rng.uniform(0, 2, 50)]
    x = torch.as_tensor(su.X8, device=su.DEV)
    for model, d in (("noslip", 3), ("slip", 4)):
        ref = su.get_spec(model)["fn"](su.X8, th[:, :d])[0]
        v = su.profile(x, torch.as_tensor(th[:, :d], device=su.DEV), model == "slip").cpu().numpy()
        assert np.allclose(v, ref, rtol=1e-11, atol=1e-13)


def test_profile_gradient_is_finite_at_the_plug_edge():
    if torch is None:
        return
    th = torch.tensor([[su.X8[3], 0.5, -1.0]], dtype=torch.float64, device=su.DEV, requires_grad=True)
    su.profile(torch.as_tensor(su.X8, device=su.DEV), th, False).sum().backward()
    assert torch.isfinite(th.grad).all()


def test_members_of_one_pass_do_not_depend_on_each_other():
    if torch is None:
        return
    lo, hi = np.array([0.0, 0.2, -7.0]), np.array([0.95, 1.2, 3.0])
    x = torch.randn(1, 11, 9, generator=torch.Generator().manual_seed(0)).to(su.DEV)
    for arch in su.ARCH.values():
        three = su.Net((0, 1, 2), 9, lo, hi, **arch).to(su.DEV)
        alone = su.Net((1,), 9, lo, hi, **arch).to(su.DEV)
        assert torch.allclose(three(x.expand(3, -1, -1))[1], alone(x)[0], atol=1e-6)


def test_network_sizes():
    if torch is None:
        return
    lo, hi = np.zeros(3), np.ones(3)
    assert su.Net((0,), 9, lo, hi, **su.ARCH["2 x 64"]).n_weights() == 4995            # the paper's network
    assert su.Net((0,), 9, lo, hi, **su.ARCH["res 6 x 512"]).n_weights() == 1319939
