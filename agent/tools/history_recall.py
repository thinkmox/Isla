"""Read original conversation evidence within the trusted active target."""
import json

from agent.tools.base import Tool


class HistoryRecallTool(Tool):
    name = "recall_history"
    description = (
        "查本会话普通聊天原文。用户询问之前的计划、说过的话或记忆摘录不足时，"
        "先用简短关键词 query 查找，再用返回的 event_id 读取原文；"
        "next_offset 非空时继续用该 offset 读取后页。"
        "不能把 mem 节点编号当成 event_id。无结果不代表用户没说过。"
    )
    parameters = {"type": "object", "properties": {
        "query": {"type": "string"},
        "event_id": {"type": "integer", "minimum": 1},
        "offset": {"type": "integer", "minimum": 0},
        "limit": {"type": "integer", "minimum": 1, "maximum": 10},
    }}

    def __init__(self, store, target_provider):
        self.store = store
        self.target_provider = target_provider

    async def execute(self, query="", event_id=None, offset=0, limit=5):
        scope = self.target_provider()
        if not scope or not all(scope) or (not query.strip() and event_id is None):
            return json.dumps({"items": [], "error": "缺少当前会话或查询条件"}, ensure_ascii=False)
        rows = self.store.recall_history(str(scope[0]), str(scope[1]),
            query=query, event_id=event_id, offset=offset, limit=limit)
        return json.dumps({"items": rows, "note": "event_id 用于后续读取原文；next_offset 表示仍有后页"}, ensure_ascii=False)
