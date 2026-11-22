"""Background lookup inherits identity from the direct-message plugin only."""
import contextvars
import json
from agent.tools.base import Tool

active_user=contextvars.ContextVar('user_context_identity',default=None)
background_budget=contextvars.ContextVar('user_context_background_budget',default=0)

class UserBackgroundTool(Tool):
    name='user_background'
    description='按属性或主题查询当前用户背景及来源；周末活动建议前可查询 residence。history=true 包括旧事实。'
    parameters={'type':'object','properties':{'query':{'type':'string'},'history':{'type':'boolean'}}}

    def __init__(self, service):self.service=service

    async def execute(self, query='', history=False):
        user=active_user.get()
        if not user:return json.dumps({'error':'no trusted user identity'})
        from agent.autonomy import token_bound
        budget=background_budget.get()
        items=[]
        for row in self.service.query(user,query,history,limit=20):
            item={key:row[key] for key in ('id','kind','key','body','status','source','quote','explicit','version','replaces') if key in row}
            trial=json.dumps(dict(items=items+[item],archive=[]),ensure_ascii=False)
            if token_bound(trial)<=budget:items.append(item)
        archives=[]
        if history:
            for item in self.service.query_archive(user,query):
                trial=json.dumps(dict(items=items,archive=archives+[item]),ensure_ascii=False)
                if token_bound(trial)<=budget:archives.append(item)
        result=json.dumps(dict(items=items,archive=archives),ensure_ascii=False)
        if token_bound(result)>budget:
            result='{}' if budget>=2 else ''
        background_budget.set(budget-token_bound(result))
        return result
