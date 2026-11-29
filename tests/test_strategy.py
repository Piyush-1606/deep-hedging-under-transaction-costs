"""Deterministic tests for causal features and the DeepHedge policy."""

import math

import torch

from deephedge.models.features import make_features_bs, make_features_heston
from deephedge.models.strategy import DeepHedge


def test_fixed_feature_standardizations_use_current_dates_only():
    S = torch.tensor(
        [[[100.0, 1.0], [110.0, 2.0], [90.0, 3.0], [120.0, 4.0]]],
        dtype=torch.float64,
    )
    V = torch.tensor([[0.04, 0.05, 0.02, 0.03]], dtype=torch.float64)
    heston = make_features_heston(S, V, s0=100.0, b=0.04)
    expected = torch.tensor(
        [[[0.0, 0.0], [math.log(1.1), 0.25], [math.log(0.9), -0.5]]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(heston, expected)
    bs = make_features_bs(S, s0=100.0)
    torch.testing.assert_close(bs, heston[:, :, :1])
    assert heston.shape == (1, 3, 2)
    assert bs.shape == (1, 3, 1)


def test_output_shape_dtype_and_finiteness_for_float32_and_float64():
    for dtype in (torch.float32, torch.float64):
        model = DeepHedge(n_steps=5, feature_dim=2, d=2).to(dtype=dtype).eval()
        features = torch.randn(11, 5, 2, dtype=dtype, generator=torch.Generator().manual_seed(5))
        output = model(features)
        assert output.shape == (11, 5, 2)
        assert output.dtype == dtype
        assert torch.isfinite(output).all()


def test_each_time_step_has_a_separate_network_and_parameters():
    model = DeepHedge(n_steps=6, feature_dim=2, d=2)
    assert len(model.networks) == 6
    seen_storage = set()
    for network in model.networks:
        for parameter in network.parameters():
            assert parameter.data_ptr() not in seen_storage
            seen_storage.add(parameter.data_ptr())


def _parameter_count_per_step(input_dim: int, hidden: int, d: int) -> int:
    # Linear weights and biases plus affine BatchNorm weights/biases; running
    # means, variances, and batch counters are buffers, not parameters.
    linear_params = input_dim * hidden + hidden + hidden * hidden + hidden + hidden * d + d
    batch_norm_params = 2 * (2 * hidden)
    return linear_params + batch_norm_params


def test_parameter_count_matches_heston_and_black_scholes_architectures():
    n_steps = 30
    heston = DeepHedge(n_steps=n_steps, feature_dim=2, d=2, recurrent=True)
    heston_hidden = 2 + 15
    assert sum(p.numel() for p in heston.parameters()) == n_steps * _parameter_count_per_step(
        input_dim=4, hidden=heston_hidden, d=2
    )

    black_scholes = DeepHedge(n_steps=n_steps, feature_dim=1, d=1, recurrent=True)
    bs_hidden = 1 + 15
    assert sum(p.numel() for p in black_scholes.parameters()) == n_steps * _parameter_count_per_step(
        input_dim=2, hidden=bs_hidden, d=1
    )


def test_no_future_leakage_for_every_decision_time():
    torch.manual_seed(17)
    model = DeepHedge(n_steps=5, feature_dim=2, d=2, recurrent=True).eval()
    features = torch.randn(9, 5, 2)
    baseline = model(features)
    for k in range(5):
        perturbed = features.clone()
        if k + 1 < 5:
            perturbed[:, k + 1 :, :] += 100.0
        changed = model(perturbed)
        torch.testing.assert_close(changed[:, : k + 1, :], baseline[:, : k + 1, :])


def test_recurrence_uses_previous_holding_only_when_enabled():
    torch.manual_seed(23)
    recurrent = DeepHedge(n_steps=3, feature_dim=2, d=2, recurrent=True).eval()
    nonrecurrent = DeepHedge(n_steps=3, feature_dim=2, d=2, recurrent=False).eval()
    features = torch.randn(16, 3, 2)
    changed = features.clone()
    changed[:, 0, :] += 20.0

    recurrent_change = (recurrent(features)[:, 1, :] - recurrent(changed)[:, 1, :]).abs().max()
    assert recurrent_change > 0
    nonrecurrent_change = nonrecurrent(features)[:, 1, :] - nonrecurrent(changed)[:, 1, :]
    torch.testing.assert_close(nonrecurrent_change, torch.zeros_like(nonrecurrent_change))


def test_eval_batch_independence_and_train_batch_normalization_dependence():
    torch.manual_seed(31)
    model = DeepHedge(n_steps=3, feature_dim=2, d=2)
    features = torch.randn(8, 3, 2)
    model.eval()
    batch_output = model(features)[0]
    single_output = model(features[:1])[0]
    torch.testing.assert_close(batch_output, single_output)

    # In train mode BatchNorm uses current batch statistics, so adding other
    # paths to the batch changes this path's output; eval mode avoids that.
    model.train()
    train_batch_output = model(features)[0]
    train_single_path_batch = model(features[:2])[0]
    assert not torch.allclose(train_batch_output, train_single_path_batch)


def test_gradients_reach_every_step_network():
    torch.manual_seed(41)
    model = DeepHedge(n_steps=5, feature_dim=2, d=2)
    model.train()
    features = torch.randn(32, 5, 2)
    loss = model(features).square().sum()
    loss.backward()
    for network in model.networks:
        gradients = [parameter.grad for parameter in network.parameters()]
        assert all(gradient is not None for gradient in gradients)
        assert sum(gradient.abs().sum().item() for gradient in gradients) > 0


def test_output_scale_multiplies_each_instrument_output():
    torch.manual_seed(53)
    unscaled = DeepHedge(n_steps=4, feature_dim=2, d=2, recurrent=False).eval()
    scaled = DeepHedge(
        n_steps=4, feature_dim=2, d=2, recurrent=False, output_scale=[2.0, 0.25]
    ).eval()
    scaled.networks.load_state_dict(unscaled.networks.state_dict())
    features = torch.randn(7, 4, 2)
    base_output = unscaled(features)
    scaled_output = scaled(features)
    torch.testing.assert_close(scaled_output, base_output * torch.tensor([2.0, 0.25]))


def test_recurrent_holding_scale_is_fixed_and_only_changes_recurrent_inputs():
    torch.manual_seed(71)
    baseline=DeepHedge(4,2,2,recurrent=True,output_scale=(1.,25.),
                       normalization="layernorm")
    normalized=DeepHedge(4,2,2,recurrent=True,output_scale=(1.,25.),
                         normalization="layernorm",recurrent_scale=(1.,25.))
    normalized.networks.load_state_dict(baseline.networks.state_dict())
    x=torch.randn(12,4,2)
    baseline.eval(); normalized.eval()
    a=baseline(x); b=normalized(x)
    # The first decision has no previous position, so normalization cannot
    # affect it. Later decisions receive prior positions in fixed instrument
    # units; this changes inputs without imposing a cap on generated holdings.
    torch.testing.assert_close(a[:,0],b[:,0],rtol=0,atol=0)
    assert not torch.allclose(a[:,1:],b[:,1:])
    assert torch.equal(normalized.recurrent_scale,torch.tensor([1.,25.]))


def test_recurrent_scale_rejects_nonpositive_or_wrong_dimension():
    import pytest
    with pytest.raises(ValueError,match="recurrent_scale"):
        DeepHedge(2,2,2,recurrent_scale=(1.,0.))
    with pytest.raises(ValueError,match="recurrent_scale"):
        DeepHedge(2,2,2,recurrent_scale=(1.,2.,3.))


def test_default_recurrent_model_preserves_legacy_state_dict_structure():
    model=DeepHedge(3,2,2,recurrent=True,normalization="layernorm")
    assert model.recurrent_scale is None
    assert "recurrent_scale" not in model.state_dict()


def test_forward_step_matches_full_recurrent_forward():
    torch.manual_seed(79)
    model=DeepHedge(4,2,2,output_scale=(1.,25.),normalization="layernorm",
                    recurrent_scale=(1.,25.)).eval()
    x=torch.randn(7,4,2)
    with torch.no_grad():
        full=model(x)
        previous=torch.zeros(7,2)
        for k in range(4):
            one=model.forward_step(k,x[:,k],previous)
            torch.testing.assert_close(one,full[:,k])
            previous=full[:,k]
