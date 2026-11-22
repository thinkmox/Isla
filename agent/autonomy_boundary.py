"""Explicit whole-message delivery commands; never inferred from silence or external text."""
import hashlib
from agent.plugins.base import Plugin

STOP={'停止推送','不要主动发消息','别再主动发消息','不要再推送','stop sending proactive messages','stop proactive messages'}
RESUME={'恢复推送','可以继续主动发消息','resume proactive messages'}


def apply_delivery_boundary(store,msg,eid=None):
    if msg.metadata.get('programmatic'):return
    command=msg.content.strip().rstrip('。！!').casefold()
    if command not in STOP|RESUME:return
    if eid is None:
        identity=hashlib.sha256((msg.session_key+'\0'+' '.join(msg.content.split())).encode()).hexdigest()
        eid=store.record(source='chat',trace=str(msg.metadata.get('message_id') or f'{msg.session_key}:{msg.timestamp.isoformat()}'),material=f'chat:{identity}',body=msg.content,happened=msg.timestamp)
    store.set_state('delivery_boundary','proactive','stop' if command in STOP else 'allow',[eid])


class AutonomyBoundaryPlugin(Plugin):
    name='autonomy_delivery_boundary'
    def __init__(self,store):self.store=store
    async def before_turn(self,turn):apply_delivery_boundary(self.store,turn.msg)
