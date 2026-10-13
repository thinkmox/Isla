"""生产注册顺序、状态故障恢复与表达身份幂等的回归。"""
import sqlite3
from types import SimpleNamespace

import pytest

from test_authoritative_settlement import BASE, Harness, _iso_s


@pytest.mark.parametrize("source", ["wake", "exploration"])
def test_loop_recovers_after_all_plugins_register(tmp_path, source):
    first = Harness(tmp_path, source=source)
    expr = f"{source}:startup"
    first.prepare_share(expr)
    first.broadcast(expr, "delivered")  # 崩溃前仅 history/mirror 已注册
    state_id = first.state_id
    resumed = Harness(tmp_path, source=source)
    assert resumed.coordinator.recover_unfinished() == 0
    assert source not in resumed.store.get_settlement(expr)["consumers_done"]
    resumed.loop.register_plugin(resumed.plugin)
    # 与生产 run()/首个正常回合使用相同的初始化生命周期。
    resumed.loop._ensure_plugins_initialized()
    assert source in resumed.store.get_settlement(expr)["consumers_done"]
    assert resumed.states.get_state(state_id)["status"] == "expressed"
    assert len(resumed.push_log()) == 1
    resumed.loop._ensure_plugins_initialized()
    assert len(resumed.push_log()) == 1


@pytest.mark.parametrize("source", ["wake", "exploration"])
def test_state_failure_stays_retryable(tmp_path, monkeypatch, source):
    h = Harness(tmp_path, source=source)
    h.wire()
    expr = f"{source}:state-failure"
    h.prepare_share(expr)
    before = h.states.get_state(h.state_id)
    original = h.states.apply_expression

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("state storage unavailable")

    monkeypatch.setattr(h.states, "apply_expression", fail)
    h.broadcast(expr, "delivered")
    assert source not in h.store.get_settlement(expr)["consumers_done"]
    assert h.states.get_state(h.state_id) == before
    assert not h.push_log()
    assert h.gov.pushes_today(BASE) == 0
    assert h.coordinator.recover_unfinished() == 0
    monkeypatch.setattr(h.states, "apply_expression", original)
    h.coordinator.recover_unfinished()
    assert source in h.store.get_settlement(expr)["consumers_done"]
    assert h.states.get_state(h.state_id)["last_expressed_at"] == _iso_s(BASE)
    assert len(h.push_log()) == 1


@pytest.mark.parametrize("source", ["wake", "exploration"])
def test_old_result_retry_does_not_overwrite_new_expression(
        tmp_path, monkeypatch, source):
    h = Harness(tmp_path, source=source)
    h.wire()
    expr = f"{source}:old"
    h.prepare_share(expr)
    original = h.affect.record_push

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("affect storage unavailable")

    monkeypatch.setattr(h.affect, "record_push", fail)
    h.broadcast(expr, "delivered")  # 状态已应用，后续消费者动作失败
    assert source not in h.store.get_settlement(expr)["consumers_done"]
    h.states.update_state(h.state_id, status="active", now=BASE + 10)
    h.states.apply_expression(h.state_id, expression_id="new-expression",
                              delivered_epoch=BASE + 20)
    h.states.record_response(h.state_id, responded=True, now=BASE + 30)
    before = h.states.get_state(h.state_id)
    monkeypatch.setattr(h.affect, "record_push", original)
    h.coordinator.recover_unfinished()
    assert h.states.get_state(h.state_id) == before
    assert len(h.push_log()) == 1
    assert source in h.store.get_settlement(expr)["consumers_done"]


@pytest.mark.parametrize("source", ["wake", "exploration"])
def test_state_uses_delivery_time_instead_of_recovery_clock(tmp_path, source):
    h = Harness(tmp_path, source=source)
    h.wire()
    h.prepare_share(f"{source}:time")
    h.plugin._clock = lambda: BASE + 86400
    h.broadcast(f"{source}:time", "delivered")
    assert h.states.get_state(h.state_id)["last_expressed_at"] == _iso_s(BASE)


def test_state_update_and_identity_record_are_atomic(tmp_path):
    h = Harness(tmp_path)
    h.prepare_share("wake:atomic")
    before = h.states.get_state(h.state_id)
    h.states._conn.execute("""
        CREATE TRIGGER fail_application BEFORE INSERT
        ON state_expression_applications BEGIN
            SELECT RAISE(ABORT, 'application unavailable');
        END
    """)
    h.states._conn.commit()
    with pytest.raises(sqlite3.IntegrityError):
        h.states.apply_expression(h.state_id, expression_id="wake:atomic",
                                  delivered_epoch=BASE)
    assert h.states.get_state(h.state_id) == before
    h.states._conn.execute("DROP TRIGGER fail_application")
    h.states._conn.commit()
    assert h.states.apply_expression(
        h.state_id, expression_id="wake:atomic", delivered_epoch=BASE) == "applied"
    assert h.states.apply_expression(
        h.state_id, expression_id="wake:atomic", delivered_epoch=BASE + 100) == "duplicate"


def test_late_older_expression_preserves_newer_response_window(tmp_path):
    h = Harness(tmp_path)
    h.prepare_share("wake:late")
    h.states.apply_expression(h.state_id, expression_id="newer",
                              delivered_epoch=BASE + 100)
    h.states.record_response(h.state_id, responded=True, now=BASE + 120)
    before = h.states.get_state(h.state_id)
    assert h.states.apply_expression(
        h.state_id, expression_id="older", delivered_epoch=BASE) == "superseded"
    assert h.states.get_state(h.state_id) == before


@pytest.mark.parametrize("source", ["wake", "exploration"])
def test_missing_delivery_time_is_not_replaced_with_current_time(tmp_path, source):
    h = Harness(tmp_path, source=source)
    h.prepare_share(f"{source}:missing-time")
    before = h.states.get_state(h.state_id)
    result = SimpleNamespace(source_kind=source, status="delivered",
                             expression_id=f"{source}:missing-time",
                             state_id=h.state_id, delivered_epoch=None)
    with pytest.raises(ValueError, match="delivered_at"):
        h.plugin._on_settlement_result(result)
    assert h.states.get_state(h.state_id) == before
    assert not h.push_log()
    assert h.gov.pushes_today(BASE) == 0
