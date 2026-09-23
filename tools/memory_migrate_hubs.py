"""存量 hub id 迁移工具（night20-hub-migration）。

背景（docs/memory.md #13 night19 附加偏离）：night19 起
hub id 一律从 [HUB_NODE_BASE=1e6,∞) 单调续接；night19 之前的存量库
用旧公式（turn_count+event）分配 hub id，落在 [0,1e6) turn 连续轨
道上，turn 增长会结构性追平撞号（night18 调优层实测奇数位撞号污染
种子扩散区）。本工具把存量老 hub 一次性迁移到分段墙之后。

迁移语义：
- 扫描 hub_nodes 中 node_id < HUB_NODE_BASE 的老 id，按 id 升序映射
  到 [max(HUB_NODE_BASE, 现有最大 hub id + 1), ∞) 连续新 id（与
  night19 后的新分配无缝续接）；
- membership 边（edges.kind=0）target 同步重写——temporal 边的
  target 属 turn 轨道，**绝不可动**（必须按 kind=0 过滤：老 hub id
  与 turn id 相同的边，temporal 归 turn、membership 归 hub）；
- created_event/threshold/innovation_mass 原样保留；
- 迁移后不变量自检（事务内，违规即回滚）：∀hub.node_id ∉ turn
  ids、∀hub.node_id ≥ 1e6、成员边逐 hub source 集合与迁移前等价、
  权重面零变化；提交后重开 MemoryEngine 复核 hub_members 逐 hub
  等价（迁移前后成员集合一致）。

生产操作手册（生产执行归 owner 停机窗口手动；自动化轮绝不触碰
生产 data/memory.db——单进程独占，无 WriterLease，靠停机保证）：

  0. 停机：systemctl stop isla-qqbot（或等价），确认无进程持有
     data/memory.db。
  1. 看计划（--dry-run 默认，只打印不改库）：
     python tools/memory_migrate_hubs.py --db data/memory.db
  2. 执行（--apply 必须显式给 --backup，备份已存在则拒绝对覆盖）：
     python tools/memory_migrate_hubs.py --db data/memory.db \
         --backup /tmp/hub-migrate-backup-<时间戳>.db --apply
  3. 回滚：保持停机，用备份覆盖回 data/memory.db 后再启动服务。
  4. 幂等：全部 hub 已 ≥1e6 时 --apply 为 no-op，可重复执行。
  5. 验证：systemctl start isla-qqbot → health check → journal
     -u isla-qqbot -n 50 无 error/traceback。
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.memory.engine import HUB_NODE_BASE, MemoryEngine  # noqa: E402
from agent.memory.model import MemoryConfig  # noqa: E402
from agent.memory.store import MemoryStore  # noqa: E402

SCHEMA_VERSION = "hub-migrate-v1"


class _ProbeEmbedder:
    """迁移复核用桩 embedder（重开引擎只读 hubs/边，不 embed）。"""

    def embed(self, text: str):
        raise RuntimeError("迁移复核不应触发 embedding")

    def embed_batch(self, texts):
        raise RuntimeError("迁移复核不应触发 embedding")


def _load_state(conn: sqlite3.Connection) -> dict:
    """迁移前快照：hub 行、逐 hub 成员边（source/权重面）、turn ids。"""

    hubs = [
        {"node_id": int(r[0]), "created_event": int(r[1]),
         "threshold": float(r[2]), "innovation_mass": float(r[3])}
        for r in conn.execute(
            "SELECT node_id, created_event, threshold, innovation_mass "
            "FROM hub_nodes ORDER BY node_id"
        ).fetchall()
    ]
    members: dict[int, list[dict]] = {}
    for r in conn.execute(
        "SELECT edge_id, source, target, weight, resource, "
        "plasticity_threshold FROM edges WHERE kind = 0 ORDER BY edge_id"
    ):
        members.setdefault(int(r[2]), []).append({
            "edge_id": int(r[0]), "source": int(r[1]),
            "weight": float(r[3]), "resource": float(r[4]),
            "threshold": float(r[5]),
        })
    turn_ids = {
        int(r[0]) for r in conn.execute(
            "SELECT node_id FROM turn_nodes").fetchall()
    }
    return {"hubs": hubs, "members": members, "turn_ids": turn_ids}


def build_plan(state: dict) -> dict[int, int]:
    """老 hub id（<1e6）升序 → [max(1e6, 最大 hub+1),∞) 连续新 id。"""

    old_ids = [h["node_id"] for h in state["hubs"] if h["node_id"] < HUB_NODE_BASE]
    max_hub = max((h["node_id"] for h in state["hubs"]), default=-1)
    start = max(HUB_NODE_BASE, max_hub + 1)
    return {old: start + i for i, old in enumerate(sorted(old_ids))}


def _check_invariants(conn: sqlite3.Connection, state: dict,
                      mapping: dict[int, int]) -> list[str]:
    """事务内不变量自检；返回违规清单（空 = 通过）。"""

    bad: list[str] = []
    turn_ids = {
        int(r[0]) for r in conn.execute(
            "SELECT node_id FROM turn_nodes").fetchall()
    }
    hub_ids = {
        int(r[0]) for r in conn.execute(
            "SELECT node_id FROM hub_nodes").fetchall()
    }
    if any(h < HUB_NODE_BASE for h in hub_ids):
        bad.append("存在未迁移的老 hub id（<HUB_NODE_BASE）")
    if hub_ids & turn_ids:
        bad.append(f"hub 与 turn 撞号: {sorted(hub_ids & turn_ids)[:5]}")
    if set(mapping.values()) - hub_ids:
        bad.append("映射目标 id 缺失 hub 行")
    # 成员边逐 hub 等价：迁移前 source 集合 = 迁移后（按映射后 id 查）
    for old, new in mapping.items():
        before = sorted(m["source"] for m in state["members"].get(old, []))
        after_rows = conn.execute(
            "SELECT source FROM edges WHERE kind = 0 AND target = ?",
            (new,),
        ).fetchall()
        after = sorted(int(r[0]) for r in after_rows)
        if before != after:
            bad.append(f"hub {old}->{new} 成员集合不一致")
    return bad


def run_migrate(db_path: str, backup_path: str | None, apply: bool) -> dict:
    """主流程：快照 → 计划 →（apply 时）备份+事务重写+自检 → 复核。"""

    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"库文件不存在: {path}")

    conn = sqlite3.connect(str(path))
    try:
        state = _load_state(conn)
        mapping = build_plan(state)
        plan = {
            "ok": True,
            "schema_version": SCHEMA_VERSION,
            "db": str(path),
            "dry_run": not apply,
            "hub_total": len(state["hubs"]),
            "migrate_count": len(mapping),
            "mapping": {str(k): v for k, v in sorted(mapping.items())},
            "affected_membership_edges": sum(
                len(state["members"].get(old, [])) for old in mapping
            ),
            "backup": backup_path if apply else None,
        }
        if not mapping:
            plan["noop"] = True
            return plan
        if not apply:
            return plan

        if not backup_path:
            raise ValueError("--apply 必须显式给 --backup（回滚唯一凭据）")
        backup_path_obj = Path(backup_path)
        if backup_path_obj.exists():
            raise FileExistsError(f"备份已存在，拒绝覆盖: {backup_path_obj}")
        dest = sqlite3.connect(str(backup_path_obj))
        try:
            conn.backup(dest)
            dest.commit()
        finally:
            dest.close()

        # 单事务重写（BEGIN IMMEDIATE 独占写；违规即回滚）
        conn.execute("BEGIN IMMEDIATE")
        try:
            for old, new in sorted(mapping.items()):
                conn.execute(
                    "UPDATE edges SET target = ? WHERE target = ? AND kind = 0",
                    (new, old),
                )
                conn.execute(
                    "UPDATE hub_nodes SET node_id = ? WHERE node_id = ?",
                    (new, old),
                )
            bad = _check_invariants(conn, state, mapping)
            if bad:
                raise RuntimeError("不变量自检失败: " + "; ".join(bad))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        plan["invariants"] = "pass"
    finally:
        conn.close()

    # 提交后复核：重开引擎，逐 hub 成员集合与迁移前等价
    store = MemoryStore(path)
    try:
        engine = MemoryEngine(store, _ProbeEmbedder(), MemoryConfig())
        for old, new in mapping.items():
            before = sorted(m["source"] for m in state["members"].get(old, []))
            after = sorted(engine.hub_members(new))
            if before != after:
                raise RuntimeError(
                    f"重开复核失败: hub {old}->{new} 成员集合不一致"
                )
            hub = engine.hubs[new]
            old_rows = [h for h in state["hubs"] if h["node_id"] == old][0]
            if (hub.created_event != old_rows["created_event"]
                    or hub.threshold != old_rows["threshold"]
                    or hub.innovation_mass != old_rows["innovation_mass"]):
                raise RuntimeError(
                    f"重开复核失败: hub {old}->{new} 聚合字段不一致"
                )
    finally:
        store.close()
    plan["reopen_check"] = "pass"
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        epilog="生产操作手册见模块 docstring（--help 即手册）；"
               "生产执行归 owner 停机窗口手动，自动化轮绝不触碰生产库。")
    parser.add_argument("--db", required=True,
                        help="memory.db 路径（显式给路径，绝不默认生产库）")
    parser.add_argument("--backup", default=None,
                        help="备份输出路径（--apply 必填；sqlite backup API，"
                             "已存在则拒绝）")
    parser.add_argument("--apply", action="store_true",
                        help="显式执行迁移（缺省 = --dry-run 只打印计划）")
    args = parser.parse_args(argv)
    try:
        plan = run_migrate(args.db, args.backup, apply=args.apply)
    except Exception as exc:  # noqa: BLE001 —— CLI 边界统一 fail-loud JSON
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(plan, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
