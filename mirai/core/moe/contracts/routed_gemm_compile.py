"""Compiler and static CUDA Graph bucket contracts for routed GEMM."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

from mirai.core.moe.runtime.routed_gemm_graph import RoutedGemmGraphBucket


_REMOTE_GPU = bool(torch.cuda.is_available()) and __import__("os").environ.get(
    "MIRAI_REMOTE_GPU_TESTS"
) == "1"


def test_registered_operator_has_fake_shape_contract() -> None:
    from mirai.core.moe.runtime.routed_gemm_ops import routed_projection_op
    from torch._subclasses.fake_tensor import FakeTensorMode

    mode = FakeTensorMode()
    with mode:
        activation = torch.empty(5, 17, device="cuda", dtype=torch.bfloat16)
        weight = torch.empty(3, 17, 23, device="cuda", dtype=torch.bfloat16)
        boundaries = torch.empty(3, device="cuda", dtype=torch.int32)
        empty = torch.empty(0, device="cuda", dtype=torch.int64)
        output = routed_projection_op(activation, weight, boundaries, empty, empty, 5)
    assert output.shape == (5, 23)
    assert output.dtype == torch.bfloat16
    assert output.device.type == "cuda"


def test_weighted_operator_has_fake_shape_contract() -> None:
    from mirai.core.moe.runtime.routed_gemm_ops import routed_weighted_projection_op
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        output = routed_weighted_projection_op(
            torch.empty(8, 17, device="cuda", dtype=torch.bfloat16),
            torch.empty(3, 17, 23, device="cuda", dtype=torch.bfloat16),
            torch.empty(3, device="cuda", dtype=torch.int32),
            torch.empty(8, device="cuda", dtype=torch.int64),
            torch.empty(8, device="cuda", dtype=torch.int64),
            torch.empty(8, device="cuda", dtype=torch.bfloat16),
            4,
        )
    assert output.shape == (4, 23)
    assert output.dtype == torch.bfloat16


def test_graph_bucket_rejects_shape_or_fusion_drift() -> None:
    bucket = RoutedGemmGraphBucket(4, 8, 3, 17, 23, True, False)
    activation = torch.empty(4, 17)
    weight = torch.empty(3, 17, 23)
    gather = torch.empty(8, dtype=torch.int64)
    empty = torch.empty(0, dtype=torch.int64)
    bucket.validate_call(activation, weight, gather, empty)
    with pytest.raises(ValueError, match="does not match"):
        bucket.validate_call(activation, weight, gather[:7], empty)
    with pytest.raises(ValueError, match="cannot gather and scatter"):
        RoutedGemmGraphBucket(4, 8, 3, 17, 23, True, True)


def test_prewarm_is_forbidden_during_capture() -> None:
    from mirai.core.moe.runtime.routed_gemm_graph import prewarm_routed_gemm_bucket

    bucket = RoutedGemmGraphBucket(4, 4, 3, 17, 23, False, False)
    with mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
        with pytest.raises(RuntimeError, match="before CUDA Graph capture"):
            prewarm_routed_gemm_bucket(
                bucket, torch.empty(4, 17), torch.empty(3, 17, 23),
                torch.empty(3, dtype=torch.int32),
                torch.empty(0, dtype=torch.int64),
                torch.empty(0, dtype=torch.int64),
            )


@pytest.mark.skipif(not _REMOTE_GPU, reason="requires leased remote CUDA GPU")
def test_routed_projection_compiles_forward_and_backward_without_graph_break() -> None:
    from mirai.core.moe.runtime.routed_gemm_triton import routed_projection

    torch.manual_seed(41)
    activation = torch.randn(12, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(3, 32, 48, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    boundaries = torch.tensor([3, 7, 12], device="cuda", dtype=torch.int32)

    def run(x, w):
        return routed_projection(x, w, boundaries).float().square().mean()

    eager = run(activation, weight)
    eager_grads = torch.autograd.grad(eager, (activation, weight))
    compiled = torch.compile(run, backend="inductor", fullgraph=True)
    candidate = compiled(activation, weight)
    candidate_grads = torch.autograd.grad(candidate, (activation, weight))
    torch.testing.assert_close(candidate, eager, rtol=2e-2, atol=2e-2)
    for actual, expected in zip(candidate_grads, eager_grads):
        torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)


@pytest.mark.skipif(not _REMOTE_GPU, reason="requires leased remote CUDA GPU")
def test_routed_projection_cuda_graph_replays_updated_static_inputs() -> None:
    from mirai.core.moe.runtime.routed_gemm_graph import prewarm_routed_gemm_bucket
    from mirai.core.moe.runtime.routed_gemm_triton import routed_projection

    activation = torch.randn(12, 32, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(3, 32, 48, device="cuda", dtype=torch.bfloat16)
    boundaries = torch.tensor([3, 7, 12], device="cuda", dtype=torch.int32)
    empty = torch.empty(0, device="cuda", dtype=torch.int64)
    bucket = RoutedGemmGraphBucket.from_tensors(
        activation, weight, routed_rows=12, gather=False, scatter=False
    )
    prewarm_routed_gemm_bucket(bucket, activation, weight, boundaries, empty, empty)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = routed_projection(activation, weight, boundaries)
    graph.replay()
    first = captured.clone()
    activation.copy_(torch.randn_like(activation))
    expected = routed_projection(activation, weight, boundaries)
    graph.replay()
    torch.testing.assert_close(captured, expected, rtol=2e-2, atol=2e-2)
    assert not torch.equal(first, captured)


@pytest.mark.skipif(not _REMOTE_GPU, reason="requires leased remote CUDA GPU")
def test_persistent_int4_graph_replays_changed_ragged_groups() -> None:
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import grouped_int4_projection
    from mirai.core.models.compressed_weights.quantization.int4_quant import quantize_int4

    activations = torch.randn(625, 64, dtype=torch.bfloat16, device="cuda")
    ends = torch.tensor([0, 40, 610, 625], dtype=torch.int32, device="cuda")
    parts = [quantize_int4(weight) for weight in torch.randn(4, 64, 96, device="cuda")]
    codes, scales = (torch.stack(part) for part in zip(*parts, strict=True))

    def project(persistent):
        return grouped_int4_projection(
            activations, codes, scales, ends, columns=96, max_group_rows=625,
            transposed=False, persistent=persistent,
        )

    torch.testing.assert_close(project(True), project(False), rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = project(True)
    for route in ([507, 507, 507, 625], [111, 305, 625, 625]):
        ends.copy_(torch.tensor(route, dtype=ends.dtype, device=ends.device))
        activations.normal_()
        graph.replay()
        torch.testing.assert_close(captured, project(False), rtol=0, atol=0)


@pytest.mark.parametrize("cuda_path", [False, True])
def test_sorted_gather_backward_fake_and_dispatch(monkeypatch, cuda_path):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from mirai.core.moe.runtime import routed_gemm_ops as ops, routed_gemm_triton as rt

    with FakeTensorMode():
        dx = torch.empty(4, 8, device="cuda", dtype=torch.bfloat16)
        result = torch.ops.mirai.sorted_gather_backward(dx, torch.empty(4, device="cuda", dtype=torch.long), 3)
        assert result.shape == (3, 8) and result.device == dx.device and result.dtype == dx.dtype

    class CudaGradient(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def mm(x, w, ends, *, gather_rows, **kwargs):
        y = (x if gather_rows is None else x[gather_rows]) @ w[0]
        return y.as_subclass(CudaGradient) if cuda_path and kwargs["role"] == "dx" else y

    def launch(grad, order, ends, out, *args, **kwargs):
        assert order.tolist() == [1, 0, 2, 3] and ends.tolist() == [1, 4, 4]
        out[0] = grad[order[0]]
        out[1] = grad[order[1:]].sum(0)

    kernel = mock.MagicMock()
    kernel.__getitem__.return_value.side_effect = launch
    triton = mock.Mock()
    triton.next_power_of_2.return_value = 2
    triton.cdiv.return_value = 1
    monkeypatch.setattr(rt, "_sorted_gather_backward_kernel", lambda: (kernel, triton))
    if cuda_path:
        monkeypatch.setattr(torch.cuda, "device", mock.MagicMock())

    monkeypatch.setattr(rt, "triton_routed_grouped_mm", mm)
    x = torch.arange(6.).reshape(3, 2).requires_grad_()
    w = torch.tensor([[[1., 2.], [3., 4.]]])
    ids = torch.tensor([1, 0, 1, 1])
    grad = torch.arange(8.).reshape(4, 2)
    ref = torch.autograd.grad(x[ids] @ w[0], x, grad)[0]
    with mock.patch.object(rt, "sorted_gather_backward", wraps=rt.sorted_gather_backward) as spy:
        y = ops.routed_projection_op(x, w, torch.tensor([4]), ids, ids[:0], 4)
        torch.testing.assert_close(torch.autograd.grad(y, x, grad)[0], ref)
        spy.assert_called_once()
        assert kernel.__getitem__.return_value.call_count == int(cuda_path)
    if not cuda_path:
        def project(value):
            return ops.routed_projection_op(value, w, torch.tensor([4]), ids, ids[:0], 4)

        compiled = torch.compile(project, backend="aot_eager", fullgraph=True)
        torch.testing.assert_close(torch.autograd.grad(compiled(x), x, grad)[0], ref)


@pytest.mark.parametrize("train_router", [False, True])
@pytest.mark.parametrize("direct", [True, False])
def test_weighted_replay_is_lazy(monkeypatch, train_router, direct):
    from mirai.core.moe.runtime import routed_gemm_ops as ops, routed_gemm_triton as rt

    calls = []

    def mm(x, w, ends, **kwargs):
        calls.append((kwargs.get("role"), kwargs.get("max_group_rows")))
        return x @ w[0]

    def reduce(y, order, ids, coeff, count):
        return y.new_zeros(count, y.size(1)).index_add(0, ids[order], y * coeff[order, None])

    monkeypatch.setattr(rt, "triton_routed_grouped_mm", mm)
    monkeypatch.setattr(rt, "triton_grouped_dw", lambda x, dy, *a, **k: (x.T @ dy).unsqueeze(0))
    monkeypatch.setattr(rt, "_weighted_reduce", reduce)
    x = torch.arange(8.).reshape(4, 2).requires_grad_()
    w = torch.arange(6.).reshape(1, 2, 3).requires_grad_()
    coeff = torch.tensor([.25, .75, .5, -.5], requires_grad=train_router)
    order, ids = torch.tensor([3, 0, 2, 1]), torch.tensor([0, 0, 1, 1])
    inputs = (x, w, coeff) if train_router else (x, w)
    expected = reduce(x @ w[0], order, ids, coeff, 2)
    ref = torch.autograd.grad(expected.square().sum(), inputs)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda v: saved.append(v.shape) or v, lambda v: v):
        if direct:
            y = ops.routed_weighted_projection_op(x, w, torch.tensor([4]), order, ids, coeff, 2)
        else:
            y = rt.routed_weighted_projection(x, w, torch.tensor([4]), grouped_to_assignment=order,
                                              assignment_to_token=ids, coefficients=coeff,
                                              token_rows=2, max_group_rows=4)
    torch.testing.assert_close(y, expected)
    assert (4, 3) not in saved
    assert calls.pop()[1] == (None if direct else 4)
    for actual, target in zip(torch.autograd.grad(y.square().sum(), inputs), ref, strict=True):
        torch.testing.assert_close(actual, target)
    assert sorted(calls) == [(role, None if direct else 4) for role in (["dx", "weighted"] if train_router else ["dx"])]
