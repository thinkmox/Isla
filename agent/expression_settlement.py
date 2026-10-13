"""表达投递权威结算协调器（PLAN-proactive-authoritative-settlement）。

最终规则：所有新主动分享的成功事实和副作用，只能由事件权威接受的
结算结果驱动。原始 transport 回执是待验证输入，不是成功事实——订阅
顺序、单个回调异常、旧正文缓存都不能改变这个规则。

职责与消费者分界（§一/§二）：

- 协调器是**新 share 路径唯一的原始回执终态消费者**：订阅 bus 原始
  回执，先经 SessionStore.settle_share_with_result 在同一事务内完成
  事件权威核验（稳定事件 ID、表达 ID、目标、类别、状态转移）与结算
  结果持久；rejected（deleted/missing/身份歧义/conflict/事件库故障）
  只有诊断日志，不写成功镜像、不推进副作用、不回退正文缓存。
- 镜像同步（表达账本 expression_deliveries + share_records）由协调
  器统一负责（§四「统一镜像写入责任」）；账本是镜像，写失败留重试
  进度，不反向改变事件事实。
- wake/exploration/AgentLoop（历史注入）订阅**已验证结果**
  （ValidatedExpressionSettlement），不复用原始回执订阅列表；结果处
  理器先校验 source 与结果类型再处理本插件责任范围。交换订阅者顺序
  结果相同（每个消费者动作按表达身份幂等）。
- 同值重复回执复用已存在结算结果，允许补完未完成消费者，但不重新
  生成投递时间、不重复计数。
- 旧 programmatic（非 final expression）路径：仅当 prepare 记录显式
  登记 delivery_mode="programmatic" 时走限定兼容结算
  （settle_compat_programmatic）；未知表达一律拒绝，不自动降级。
- 事件 INSERT 之前的生成失败（空稿/provider 失败）经内部入口
  record_generation_failure（可信准备记录核验）记录；任意 raw 回执
  的 missing 不当合法成功或合法生成失败。

生成的结算结果持久于 SessionStore 同库 expression_settlements 表
（与表达终态同一事务）；consumers_done 记录每个消费者完成进度，
recover_unfinished 在装配后补完未完成项（镜像中断/重启窗口）。
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from agent.expression_delivery import (
    STATUS_DELIVERED,
    STATUS_DELIVERY_FAILED,
    STATUS_GENERATED,
    STATUS_GENERATION_FAILED,
)
from agent.session_store import (
    SETTLE_CONFLICT,
    SETTLE_DUPLICATE,
    SETTLE_MISSING,
    SETTLE_SETTLED,
    SessionStore,
)

logger = logging.getLogger(__name__)

# 原始回执的可消费终态（generated 是流水线状态，只推进账本镜像）
_TERMINAL_RECEIPTS = (STATUS_DELIVERED, STATUS_DELIVERY_FAILED,
                      STATUS_GENERATION_FAILED)

# 镜像消费者名（协调器自营；插件/loop 消费者名由订阅方提供）
_MIRROR_CONSUMER = "mirror"

# 表达来源（share_sources.source_kind / 账本 source 的合法域）
_KNOWN_SOURCE_KINDS = ("wake", "exploration")


@dataclass(frozen=True)
class ValidatedExpressionSettlement:
    """事件权威已接受的结算结果（§一权威结果类型）。

    身份与目标取事件库；source_kind 优先取持久 share_sources；
    state/intent 引用取 prepare 记录（同一表达且 source 校验一致）。
    delivered_at 仅 delivered 非空（事件权威时刻——重复回执不重新生
    成）。event 为权威事件行快照（历史注入消费面；事件其后被删为
    None——正文不复活）。"""

    settlement_id: str
    event_id: int | None
    expression_id: str
    channel: str
    chat_id: str
    source_kind: str
    state_id: str
    intent_id: str
    mode: str                 # share / programmatic_compat / generation
    status: str               # 已接受的 delivered / 合法失败终态
    delivered_at: str | None
    created_at: str
    event: object | None = None  # OutboundMessage（share 模式且事件在场）

    @property
    def delivered_epoch(self) -> float | None:
        """delivered_at → epoch 秒（归属日期/冷却的真实锚）；缺失或
        损坏返回 None（调用方回退处理时刻，不搬动已确定事实）。"""
        if not self.delivered_at:
            return None
        try:
            return datetime.fromisoformat(self.delivered_at).timestamp()
        except (TypeError, ValueError):
            return None


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).isoformat(timespec="milliseconds")


class ExpressionSettlementCoordinator:
    """绑定 SessionStore + 表达账本 + MessageBus 的唯一结算权威。

    main 装配同一实例并注入 loop/wake/exploration（keyword-only 尾
    参）；没有协调器的生产新模式启动是装配错误，不静默退回插件原始
    成功结算（main 侧显式断言）。"""

    def __init__(self, session_store: SessionStore,
                 expression_ledger, bus, *,
                 clock: Callable[[], float] | None = None) -> None:
        self._store = session_store
        self._ledger = expression_ledger
        self._bus = bus
        self._clock = clock or time.time
        # 待结算映射：expression_id → event_id（加速索引——每次终态
        # 回执仍以事件库核验为准；同 AgentLoop._pending_shares 上限
        # 语义，超限淘汰最旧）
        self._pending: dict[str, int | None] = {}
        # 已验证结果订阅（name → callback；name=消费者完成进度键，
        # 重复注册 fail-loud——一个消费者名一个进度键）
        self._result_handlers: dict[str, Callable] = {}
        subscribe = getattr(bus, "subscribe_receipt", None)
        if callable(subscribe):
            subscribe(self._on_raw_receipt)

    # ── 订阅与登记 ────────────────────────────────────────────────

    def subscribe_result(self, name: str,
                         callback: Callable) -> None:
        """订阅已验证结算结果（§二：内部结算结果订阅 API，不复用原始
        回执订阅列表）。name 是消费者完成进度键——同名重复注册视为装
        配错误（fail-loud，防消费者被静默顶替）。"""
        key = str(name)
        if key in self._result_handlers:
            raise ValueError(
                f"结算结果消费者重复注册: {key!r}")
        self._result_handlers[key] = callback

    def register_pending(self, expression_id: str,
                         event_id: int | None) -> None:
        """pending 分享登记（AgentLoop 落 pending 事件后调用）——内
        存映射只作 event_id 交叉核验的加速索引。"""
        if len(self._pending) >= 64:
            self._pending.pop(next(iter(self._pending)))
        self._pending[str(expression_id)] = (
            int(event_id) if event_id is not None else None)

    # ── 原始回执入口（唯一终态消费者） ────────────────────────────

    async def _on_raw_receipt(self, expression_id: str,
                              status: str) -> None:
        """bus 原始回执：generated 只推进账本生命周期镜像；终态回执
        走权威核验。本方法异常不外抛（bus fail-open 语义）。"""
        try:
            self._consume_raw_receipt(str(expression_id), str(status))
        except Exception as e:
            logger.error(
                "原始回执权威结算失败（fail-closed，不写成功镜像）:"
                " expression=%s status=%s: %s",
                expression_id, status, e)

    def _consume_raw_receipt(self, expression_id: str,
                             status: str) -> None:
        if status == STATUS_GENERATED:
            # 流水线状态：只推进账本生命周期镜像，不创建成功结果、
            # 不执行成功副作用（§三）
            try:
                self._ledger.mark_generated(expression_id,
                                            now=float(self._clock()))
            except Exception as e:
                logger.warning("账本 generated 镜像推进失败（回执忽略"
                               "，不产生结果）: expression=%s: %s",
                               expression_id, e)
            return
        if status not in _TERMINAL_RECEIPTS:
            return  # 非终态回执零消费
        now_epoch = float(self._clock())
        delivered_at = _iso(now_epoch) if status == STATUS_DELIVERED \
            else None
        expected_event_id = self._pending.pop(expression_id, None)
        # 可信关联（share_sources 持久来源 + prepare 记录 state/intent，
        # source 交叉校验——不以任意缓存内容决定哪个插件可处理）
        assoc = self._trusted_association(expression_id)
        try:
            outcome, record = self._store.settle_share_with_result(
                expression_id, status,
                expected_event_id=expected_event_id,
                delivered_at=delivered_at,
                source_kind=assoc.get("source_kind", ""),
                state_id=assoc.get("state_id", ""),
                intent_id=assoc.get("intent_id", ""))
        except Exception as e:
            # 事件读取/结算故障：保守停止本次结算（fail-closed，不猜
            # 成功、不 ledger-only 绕过）；恢复后只按权威事实处理
            logger.warning(
                "分享事件结算故障（fail-closed，本次回执不产生结果）:"
                " expression=%s status=%s: %s", expression_id, status, e)
            return
        if outcome in (SETTLE_MISSING, SETTLE_CONFLICT):
            if outcome == SETTLE_MISSING and self._is_registered_legacy(
                    expression_id):
                # share 事件缺席但 prepare 记录显式登记 delivery_mode=
                # "programmatic"：旧 programmatic 路径的限定兼容结算
                # （§五——降级前提是显式登记，不是「没找到 share 事件」）
                self._consume_compat_receipt(expression_id, status)
                return
            # 拒绝：只有诊断日志；不写成功镜像、不推进副作用、不回
            # 退正文缓存。拒绝结果不是失败终态，不给不存在的表达补
            # 造失败事实。
            logger.info(
                "回执被事件权威拒绝（outcome=%s，expression=%s status"
                "=%s）——零镜像零副作用", outcome, expression_id, status)
            return
        self._accept(record, now_epoch)

    def _is_registered_legacy(self, expression_id: str) -> bool:
        """prepare 记录是否显式登记了 programmatic 交付模式（§五旧模
        式分类的唯一证据；无记录/其他模式一律 False）。"""
        try:
            row = self._ledger.get(expression_id)
        except Exception:
            return False
        if row is None:
            return False
        metadata = row.get("metadata") or {}
        return str(metadata.get("delivery_mode") or "") == "programmatic"

    def _trusted_association(self, expression_id: str) -> dict:
        """可信关联：source_kind 取持久 share_sources；state/intent 取
        账本 prepare 记录并校验 source 一致。缺失/冲突留痕，不伪造引
        用（空 source 的结果无人认领，保持待修复）。"""
        out = {"source_kind": "", "state_id": "", "intent_id": ""}
        try:
            src = self._store.get_share_source(expression_id)
            if src is not None:
                out["source_kind"] = str(src.get("source_kind") or "")
        except Exception as e:
            logger.warning("持久来源读取失败（关联按缺失处理）: "
                           "expression=%s: %s", expression_id, e)
        try:
            row = self._ledger.get(expression_id)
            if row is not None:
                ledger_source = str(row.get("source") or "")
                if out["source_kind"] and ledger_source \
                        and ledger_source != out["source_kind"]:
                    logger.warning(
                        "来源关联冲突（share_sources=%s 账本=%s）——"
                        "state/intent 引用不传播，留痕待修复: "
                        "expression=%s", out["source_kind"],
                        ledger_source, expression_id)
                else:
                    out["state_id"] = str(row.get("state_id") or "")
                    out["intent_id"] = str(row.get("intent_id") or "")
                    if not out["source_kind"]:
                        out["source_kind"] = ledger_source
        except Exception as e:
            logger.warning("prepare 记录读取失败（引用按缺失处理）: "
                           "expression=%s: %s", expression_id, e)
        return out

    # ── 接受与分发 ────────────────────────────────────────────────

    def _accept(self, record: dict, now_epoch: float) -> None:
        """权威接受的结算结果：同步镜像（幂等）+ 分发给未完成的消费
        者（同值重复复用已存在结果——不重新生成投递时间、不重复计数）。"""
        result = self._build_result(record)
        done = set(record.get("consumers_done") or ())
        if _MIRROR_CONSUMER not in done:
            self._sync_mirrors(result, now_epoch)
        self._dispatch(result)

    def _build_result(self, record: dict) -> ValidatedExpressionSettlement:
        event = None
        if record.get("event_id") is not None:
            try:
                event = self._store.get_event_by_expression(
                    record["expression_id"])
            except Exception as e:
                logger.warning("权威事件回读失败（历史注入按缺失处理）"
                               ": expression=%s: %s",
                               record["expression_id"], e)
        return ValidatedExpressionSettlement(
            settlement_id=record["settlement_id"],
            event_id=record.get("event_id"),
            expression_id=record["expression_id"],
            channel=record.get("channel") or "",
            chat_id=record.get("chat_id") or "",
            source_kind=record.get("source_kind") or "",
            state_id=record.get("state_id") or "",
            intent_id=record.get("intent_id") or "",
            mode=record.get("mode") or "share",
            status=record["status"],
            delivered_at=record.get("delivered_at"),
            created_at=record.get("created_at") or "",
            event=event,
        )

    def _sync_mirrors(self, result: ValidatedExpressionSettlement,
                      now_epoch: float) -> None:
        """统一镜像写入责任（§四「表达账本/来源缓存」消费面）：成功
        终态 + 真实投递时间（首写保留）；失败只写失败镜像。镜像与权
        威状态冲突时报告并按权威证据修复（repair_from_authority，不
        静默吞掉真实结果）。账本写失败留重试进度（不标 done），由
        recover_unfinished 补完。"""
        mirror_epoch = result.delivered_epoch
        if mirror_epoch is None:
            mirror_epoch = now_epoch
        if result.status == STATUS_DELIVERED:
            settled = self._ledger.settle_delivered(
                result.expression_id, now=mirror_epoch,
                detail=f"settlement:{result.settlement_id}")
            if not settled:
                row = self._ledger.get(result.expression_id)
                if row is None or row.get("status") != STATUS_DELIVERED:
                    logger.warning(
                        "账本镜像与权威状态冲突（按权威证据修复）: "
                        "expression=%s 镜像=%s 权威=delivered",
                        result.expression_id,
                        (row or {}).get("status"))
                    self._ledger.repair_from_authority(
                        result.expression_id, STATUS_DELIVERED,
                        now=mirror_epoch,
                        detail=f"settlement:{result.settlement_id}")
            # share_records 镜像（seq/目标/投递时间；seq 缺失=事件行
            # 缺席，空位回填语义原样）
            seq = result.event.seq if result.event is not None else None
            self._ledger.mark_share_delivered(
                result.expression_id,
                channel=result.channel, chat_id=result.chat_id,
                seq=seq, now=mirror_epoch)
        else:
            failed = self._ledger.settle_failed(
                result.expression_id, stage=result.status,
                now=now_epoch)
            if not failed:
                row = self._ledger.get(result.expression_id)
                if row is None or row.get("status") != result.status:
                    logger.warning(
                        "账本失败镜像与权威状态冲突（按权威证据修复）:"
                        " expression=%s 镜像=%s 权威=%s",
                        result.expression_id, (row or {}).get("status"),
                        result.status)
                    self._ledger.repair_from_authority(
                        result.expression_id, result.status,
                        now=now_epoch,
                        detail=f"settlement:{result.settlement_id}")
        self._store.settlement_mark_consumers(
            result.settlement_id, [_MIRROR_CONSUMER])

    def _dispatch(self, result: ValidatedExpressionSettlement) -> None:
        """分发给未完成消费者（§二：订阅者异常继续不影响 transport，
        但形成消费者失败记录；完成进度持久——重试不重复增量）。"""
        if not result.source_kind:
            # 关联缺失：保留待修复结果、留痕，不伪造引用、不让另一
            # 个插件代结算（recover_unfinished 会再次尝试）
            logger.warning(
                "结算结果无可信来源关联（保留待修复，无消费者认领）:"
                " settlement=%s expression=%s",
                result.settlement_id, result.expression_id)
            return
        if result.source_kind not in _KNOWN_SOURCE_KINDS:
            logger.warning(
                "结算结果来源类型未知（不分发）: settlement=%s source=%s",
                result.settlement_id, result.source_kind)
            return
        for name, handler in list(self._result_handlers.items()):
            done = self._store.get_settlement(result.expression_id) or {}
            if name in set(done.get("consumers_done") or ()):
                continue  # 已完成消费者跳过（同值重复/重试不重复增量）
            try:
                handler(result)
            except Exception as e:
                logger.error(
                    "结算结果消费者失败（留重试进度，不影响其余消费"
                    "者与 transport）: consumer=%s settlement=%s "
                    "expression=%s: %s",
                    name, result.settlement_id, result.expression_id, e)
                continue
            self._store.settlement_mark_consumers(
                result.settlement_id, [name])

    # ── 内部生成失败入口（§三） ───────────────────────────────────

    def record_generation_failure(self, expression_id: str, *,
                                  detail: str = "") -> None:
        """事件 INSERT 之前的生成失败（final expression 空稿——可信
        准备记录核验后记录失败；不来自任意 raw 回执的 missing）。"""
        expr = str(expression_id or "")
        if not expr:
            return
        try:
            row = self._ledger.get(expr)
        except Exception as e:
            logger.warning("生成失败核验读取失败（不记录失败事实）: "
                           "expression=%s: %s", expr, e)
            return
        if row is None:
            # 无可信准备记录：未知表达一律拒绝，不补造失败事实
            logger.info(
                "生成失败入口拒绝（无可信准备记录）: expression=%s", expr)
            return
        try:
            existing = self._store.get_event_by_expression(expr)
        except Exception as e:
            logger.warning("生成失败入口事件核验失败（fail-closed）: "
                           "expression=%s: %s", expr, e)
            return
        if existing is not None:
            # 事件已落库：失败/成功事实归事件权威（终态回执照常核
            # 验），不并行补造生成失败结果
            logger.info(
                "生成失败入口跳过（事件已在场，事实归事件权威）: "
                "expression=%s event_id=%s status=%s",
                expr, existing.event_id, existing.delivery_status)
            return
        assoc = self._trusted_association(expr)
        try:
            outcome, record = self._store.record_generation_failure(
                expr, source_kind=assoc.get("source_kind", ""),
                state_id=assoc.get("state_id", ""),
                intent_id=assoc.get("intent_id", ""))
        except Exception as e:
            logger.warning("生成失败结算故障（fail-closed）: "
                           "expression=%s: %s", expr, e)
            return
        if outcome in (SETTLE_SETTLED, SETTLE_DUPLICATE) and record:
            self._accept(record, float(self._clock()))
        logger.info("内部生成失败已记录（%s，expression=%s）",
                    detail or "final_expression_empty", expr)

    # ── 旧 programmatic 限定兼容（§五） ───────────────────────────

    def _consume_compat_receipt(self, expression_id: str,
                                status: str) -> None:
        """旧 programmatic 路径（prepare 显式登记 delivery_mode=
        "programmatic"）的限定兼容结算：无 share 事件不是自动降级理
        由——降级前提是显式登记；未知表达仍拒绝。"""
        now_epoch = float(self._clock())
        delivered_at = _iso(now_epoch) if status == STATUS_DELIVERED \
            else None
        try:
            row = self._ledger.get(expression_id)
        except Exception as e:
            logger.warning("兼容结算核验读取失败（拒绝）: expression=%s"
                           ": %s", expression_id, e)
            return
        if row is None:
            logger.info(
                "回执被拒绝（未知表达，不自动降为旧模式）: expression="
                "%s status=%s", expression_id, status)
            return
        metadata = row.get("metadata") or {}
        if str(metadata.get("delivery_mode") or "") != "programmatic":
            logger.info(
                "回执被拒绝（prepare 未登记 programmatic 交付模式）: "
                "expression=%s status=%s", expression_id, status)
            return
        channel = chat_id = ""
        try:
            share = self._ledger.get_share(expression_id)
            if share is not None:
                channel = str(share.get("channel") or "")
                chat_id = str(share.get("chat_id") or "")
        except Exception:
            pass
        try:
            outcome, record = self._store.settle_compat_programmatic(
                expression_id, status, delivered_at=delivered_at,
                source_kind=str(row.get("source") or ""),
                state_id=str(row.get("state_id") or ""),
                intent_id=str(row.get("intent_id") or ""),
                channel=channel, chat_id=chat_id)
        except Exception as e:
            logger.warning("兼容结算故障（fail-closed）: expression=%s:"
                           " %s", expression_id, e)
            return
        if outcome in (SETTLE_MISSING, SETTLE_CONFLICT):
            logger.info("兼容回执被拒绝（outcome=%s，expression=%s）",
                        outcome, expression_id)
            return
        self._accept(record, now_epoch)

    # ── 恢复（§四：重启/镜像中断窗口） ───────────────────────────

    def recover_unfinished(self) -> int:
        """补完未完成消费者：从已持久结算结果重建（事件已删的结果行
        照常恢复——成功事实不反转、正文不复活），分发给未完成项。返
        回实际补完的结果条数。启动恢复在全部插件注册后执行。"""
        recovered = 0
        try:
            rows = self._store.list_settlements()
        except Exception as e:
            logger.error("结算恢复读取失败（不补造）: %s", e)
            return 0
        for record in rows:
            done = set(record.get("consumers_done") or ())
            expected = set(self._result_handlers) | {_MIRROR_CONSUMER}
            # 成功结果的必需消费者由持久来源决定，不随当前注册列表
            # 缩减；晚注册的插件不能使未完成结果被误判为已完成。
            if record.get("source_kind") in _KNOWN_SOURCE_KINDS:
                expected.add(record["source_kind"])
            if done >= expected:
                continue
            result = self._build_result(record)
            try:
                if _MIRROR_CONSUMER not in done:
                    self._sync_mirrors(
                        result,
                        result.delivered_epoch
                        or float(self._clock()))
                self._dispatch(result)
                current = self._store.get_settlement(record["expression_id"])
                completed = set((current or {}).get("consumers_done") or ())
                if completed >= expected:
                    recovered += 1
                    logger.info("结算恢复完成: settlement=%s",
                                record["settlement_id"])
                else:
                    logger.warning("结算恢复仍有未完成消费者: settlement=%s pending=%s",
                                   record["settlement_id"],
                                   sorted(expected - completed))
            except Exception as e:
                logger.error(
                    "结算恢复失败（下次启动重试）: settlement=%s: %s",
                    record.get("settlement_id"), e)
        return recovered

    # ── 读端（插件日计数从权威成功记录重建） ─────────────────────

    def success_settlements(self, source_kind: str) -> list[dict]:
        """某来源已接受的 delivered 结算结果（expression_id +
        delivered_at）——插件内存日计数的权威重建源。"""
        out = []
        for record in self._store.list_settlements(
                status=STATUS_DELIVERED, source_kind=str(source_kind)):
            out.append({"expression_id": record["expression_id"],
                        "delivered_at": record.get("delivered_at"),
                        "mode": record.get("mode")})
        return out

    @property
    def consumer_names(self) -> list[str]:
        return list(self._result_handlers)
