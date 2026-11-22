"""EventMailStore 进料封装（night27-feed-kernel）。

条目进料语义（对照 feed_watch 水位先例 + eventmail 幂等事实）：
- 事件身份 = (source_id, event_id=url, revision)——eventmail 信封
  UNIQUE 约束承载跨轮幂等；FeedStore 进料前按 url 过滤已入箱条目
  （envelope 查询即水位，零额外状态库），同批重复进料不产生重复
  信封，已入箱 url 的内容更新不重灌（identity conflict 免疫）。
- batch_id 由本批 url 指纹派生：进料后崩溃重跑 → 同批回执幂等
  （dedup），与 feed_watch 同款手法。
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime

from feeds.normalize import to_mail_item

# 已入箱 url 查询（kind=content 信封；settled 与否不影响 url 幂等）
_SEEN_URLS_SQL = (
    "SELECT event_id FROM mail_envelopes"
    " WHERE kind = 'content' AND source_id = ? AND event_id IN "
    "({placeholders})"
)

_IN_CLAUSE_BATCH = 100  # sqlite 变量上限内的分片大小


def _iso(now: float | None) -> str:
    if now is None:
        now = datetime.now().timestamp()
    return datetime.fromtimestamp(now).isoformat(timespec="seconds")


def _batch_id(entries: list[dict]) -> str:
    """本批条目 url 集合指纹（同集合同内容 → 同批回执幂等）。"""
    fingerprint = hashlib.sha256(",".join(sorted(
        str(e.get("url") or "") for e in entries)).encode("utf-8")
    ).hexdigest()[:12]
    return f"feeds-{fingerprint}"


class FeedStore:
    """EventMailStore 进料门面：url 幂等过滤 + 按 source 分组提交。"""

    def __init__(self, eventmail, *, revisions_enabled=False) -> None:
        self._em = eventmail
        self.revisions_enabled=revisions_enabled

    def _seen_urls(self, source: str, urls: list[str]) -> set[str]:
        seen: set[str] = set()
        for i in range(0, len(urls), _IN_CLAUSE_BATCH):
            chunk = urls[i:i + _IN_CLAUSE_BATCH]
            sql = _SEEN_URLS_SQL.replace(
                "{placeholders}", ",".join("?" * len(chunk)))
            for row in self._em._conn.execute(sql, (source, *chunk)):
                seen.add(row[0])
        return seen

    def submit(self, entries: list[dict],
               now: float | None = None) -> list[dict]:
        """规范条目进料。按 source 分组，每组一条 submit_content；
        返回逐组回执 [{source, submitted, dedup, skipped}]（结构化日
        志面直接序列化）。"""
        if self.revisions_enabled:return self._submit_revisions(entries,now)
        groups: dict[str, list[dict]] = {}
        for entry in entries:
            groups.setdefault(str(entry.get("source") or "unknown"),
                              []).append(entry)

        receipts: list[dict] = []
        for source in sorted(groups):
            items = groups[source]
            urls = [str(e.get("url") or "") for e in items]
            seen = self._seen_urls(source, urls)
            fresh = [e for e, u in zip(items, urls) if u not in seen]
            skipped = len(items) - len(fresh)
            if not fresh:
                receipts.append({"source": source, "submitted": 0,
                                 "dedup": False, "skipped": skipped})
                continue
            mail_items = [to_mail_item(e) for e in fresh]
            receipt = self._em.submit_content(
                source, _batch_id(fresh), mail_items, now=now)
            receipts.append({
                "source": source,
                "submitted": receipt["count"],
                "dedup": bool(receipt.get("dedup")),
                "skipped": skipped,
            })
        return receipts

    def _submit_revisions(self,entries,now):
        from agent.autonomy import canonical_material
        from feeds.normalize import experience_body, entry_summary
        groups={}
        for entry in entries:
            source=str(entry.get('source') or 'unknown')
            root=canonical_material(str(entry.get('url') or ''))
            if not root:raise ValueError('revisioned feed requires a material URL')
            summary=entry.get('summary') if 'summary' in entry else entry_summary(entry)
            payload=dict(title=str(entry.get('title') or '').strip(),url=root,summary=summary)
            digest=hashlib.sha256(' '.join(experience_body(payload).split()).encode()).hexdigest()
            payload['_material_revision']=digest
            groups.setdefault(source,{})[(root,digest)]=payload
        receipts=[]
        for source,wanted in sorted(groups.items()):
            with self._em._conn:
                self._em._conn.execute('BEGIN IMMEDIATE')
                seen=set()
                for row in self._em._conn.execute("SELECT event_id,payload_json FROM mail_envelopes WHERE kind='content' AND source_id=?",(source,)):
                    root=canonical_material(row[0])
                    body=experience_body(json.loads(row[1]))
                    key=(root,hashlib.sha256(' '.join(body.split()).encode()).hexdigest())
                    if key in wanted:seen.add(key)
                fresh=[wanted[key] for key in sorted(wanted) if key not in seen]
                if fresh:
                    fingerprint=hashlib.sha256(json.dumps(fresh,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
                    receipt=self._em.submit_content(source,'feed-revisions:'+fingerprint,fresh,now=now,revisioned=True)
                    count=receipt['count'];dedup=bool(receipt.get('dedup'))
                else:count=0;dedup=False
                receipts.append(dict(source=source,submitted=count,dedup=dedup,skipped=len(seen)))
        return receipts
