from unittest.mock import Mock

import pytest
import torch

from mirai.core.training.residency.tape_sac import TapeSACController, _Tape


def test_online_forward_budget():
    x = torch.ones(16, requires_grad=True)
    controller = TapeSACController(2 * x.nbytes)
    for _ in range(2):
        with controller.context((x,)) as tape:
            loss = 0
            for i in range(6):
                loss = loss + (x * (i + 1)).square().sum()
                assert sum(saved.tensor.nbytes for saved in tape._retained.values()) <= x.nbytes
            tape.set_output(loss)
        loss.backward()
        torch.testing.assert_close(x.grad, 182 * x)
        x.grad = None


def test_shared_replay_budget():
    x = torch.ones(16)
    controller = TapeSACController(3 * x.nbytes)
    with controller.context((x,)) as tape:
        base = x.sin()
        values = [base * i for i in range(1, 5)]
        for value in values:
            tape.pack(value)
    assert tape.plan.transient_bytes == 2 * x.nbytes
    assert tape.plan.recompute_slots == (0, 1, 2, 3)
    producer = tape.nodes[0]
    producer.func = Mock(wraps=producer.func)
    for i in (0, 2, 1, 3):
        torch.testing.assert_close(tape._replay(i), values[i])
    assert producer.func.call_count == 1
    assert not tape._replay_cache


def test_random_target_device_replay(monkeypatch):
    x = torch.ones(8)
    tape = _Tape(TapeSACController(1024), (x,), None, None)
    generator = torch.Generator().manual_seed(7)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: generator.get_state())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, device: generator.set_state(state))
    tape.plan = Mock(recompute_slots=())

    class Random:
        _schema = torch.ops.aten.rand_like.default._schema

        def __str__(self):
            return "aten.rand_like.default"

        def __call__(self, tensor, *, device):
            assert device == torch.device("cuda:1")
            return torch.rand(tensor.shape, generator=generator)

    out = tape.__torch_dispatch__(Random(), (), (x,), {"device": torch.device("cuda:1")})
    tape.pack(out)
    state = generator.get_state()
    torch.testing.assert_close(tape._replay(0), out)
    assert torch.equal(generator.get_state(), state)


def test_shared_replay_accounts_for_interleaved_closures():
    x = torch.ones(16)
    tape = _Tape(TapeSACController(4 * x.nbytes), (x,), None, None)
    tape.nodes = [Mock(sizes=(x.nbytes,), time_ns=1) for _ in range(6)]
    closures = [{0, 1}, {3, 4}, {0, 2}, {3, 5}]
    assert tape._replay_cost(closures, 3 * x.nbytes) == (3 * x.nbytes, 6, {0: 2, 3: 2})
    assert tape._replay_cost(closures, 2 * x.nbytes) == (2 * x.nbytes, 8, {})


def test_mandatory_save_displaces_replayable_storage_online():
    x = torch.ones(8)
    opaque = torch.zeros_like(x)
    controller = TapeSACController(3 * x.nbytes)
    with controller.context((x,)) as tape:
        first = tape.pack(x.sin())
        second = tape.pack(x.cos())
        assert first.saved is not None and second.saved is not None
        mandatory = tape.pack(opaque)
        assert second.saved is None
        assert tape._resident_bytes == controller.budget_bytes
    torch.testing.assert_close(tape.unpack(first), x.sin())
    torch.testing.assert_close(tape.unpack(second), x.cos())
    torch.testing.assert_close(tape.unpack(mandatory), opaque)


def test_reused_storage_after_online_eviction(monkeypatch):
    from mirai.core.training.residency import tape_sac

    x = torch.ones(8)
    opaque = torch.zeros_like(x)
    replacement = torch.zeros_like(x)
    controller = TapeSACController(3 * x.nbytes)
    original = tape_sac._storage
    for iteration in range(2):
        with controller.context((x,)) as tape:
            tape.pack(x.sin())
            ticket = tape.pack(x.cos())
            tape.pack(opaque)
            assert ticket.saved is None and tape.slots[1].tensor_ref() is None
            raw = tape.slots[1].storage[:2]
            with monkeypatch.context() as patch:
                if iteration == 0:
                    patch.setattr(tape_sac, "_storage", lambda t, raw=raw: raw if t is replacement else original(t))
                replacement.add_(1)
        torch.testing.assert_close(tape.unpack(ticket), x.cos())


def test_evicted_live_view_mutation_is_unsafe():
    x = torch.ones(8)
    opaque = torch.zeros_like(x)
    controller = TapeSACController(3 * x.nbytes)
    with pytest.raises(RuntimeError, match="discarded storage became unsafe"):
        with controller.context((x,)) as tape:
            tape.pack(x.sin())
            value = x.cos()
            alias = value.view(-1)
            ticket = tape.pack(value)
            tape.pack(opaque)
            assert ticket.saved is None
            alias.add_(1)


def test_random_factory_replay_restores_default_generator():
    x = torch.ones(8)
    controller = TapeSACController(2 * x.nbytes)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(17)
        with controller.context((x,)) as tape:
            values = [torch.rand(x.shape, device=x.device) for _ in range(3)]
            tickets = [tape.pack(value) for value in values]
        state = torch.get_rng_state()
        assert tape.plan.recompute_slots == (0, 1, 2)
        for ticket, value in zip(reversed(tickets), reversed(values), strict=True):
            torch.testing.assert_close(tape.unpack(ticket), value)
            assert torch.equal(torch.get_rng_state(), state)
