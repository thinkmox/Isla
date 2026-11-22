"""Bound existing self_states in place, preserving history without a second attention store."""
import json
from agent.autonomy import clip


def bounded_selection_context(contract, self_text, states, feedback, *, attention_excerpt_bytes=100):
    """Budget serialized fields, omitting whole optional entries."""
    encode=lambda value:json.dumps(value,ensure_ascii=False,separators=(',',':'))
    result=dict(contract=contract,self=self_text,attention=[],relationship=[])
    included=[];omitted=[];feedback_omitted=[]
    for key,body in feedback:
        entry=dict(key=key,body=clip(body,100))
        proposed=result['relationship']+[entry]
        if len(encode(proposed).encode())<=300:result['relationship']=proposed
        else:feedback_omitted.append(key)
    for state in states:
        entry=dict(id=state['state_id'],content=clip(state['content'],attention_excerpt_bytes))
        if state.get('stance'):
            entry['stance']=clip(state['stance'],100)
        focus = state.get('metadata', {}).get('focus')
        if focus:
            entry['focus'] = focus
        progress = state.get('metadata', {}).get('research_progress')
        if progress:
            entry['research_progress'] = progress
        proposed=result['attention']+[entry]
        if len(encode(proposed).encode())<=1300:
            result['attention']=proposed;included.append(state['state_id'])
        else:omitted.append(state['state_id'])
    while len(encode(result).encode())>3000:
        if result['attention']:
            omitted.append(result['attention'].pop()['id']);included.pop()
        elif result['relationship']:feedback_omitted.append(result['relationship'].pop()['key'])
        else:raise ValueError('identity alone exceeds selection context budget')
    return result,dict(used=len(encode(result).encode()),included_attention=included,omitted_attention=omitted,omitted_relationship=feedback_omitted)


def configure_attention_bounds(states):
    db=states._conn
    live=db.execute("SELECT count(*) FROM self_states WHERE status!='dropped'").fetchone()[0]
    if live>8:
        raise ValueError('existing attention exceeds 8; retire or merge before enabling')
    if db.execute("SELECT 1 FROM self_states WHERE status!='dropped' AND (length(CAST(content||stance||unresolved_question AS BLOB))>1000 OR length(CAST(COALESCE(metadata_json,'') AS BLOB))>2000 OR length(CAST(related_memory_ids AS BLOB))>1000) LIMIT 1").fetchone():
        raise ValueError('existing attention text exceeds bound; migrate before enabling')
    db.executescript('''
        CREATE TABLE IF NOT EXISTS self_state_history (
            id INTEGER PRIMARY KEY, state_id TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TRIGGER IF NOT EXISTS bounded_attention_insert BEFORE INSERT ON self_states
        WHEN NEW.status!='dropped'
        BEGIN
            SELECT CASE WHEN (SELECT count(*) FROM self_states WHERE status!='dropped')>=8
                THEN RAISE(ABORT,'attention capacity reached') END;
            SELECT CASE WHEN length(CAST(NEW.content||NEW.stance||NEW.unresolved_question AS BLOB))>1000
                OR length(CAST(COALESCE(NEW.metadata_json,'') AS BLOB))>2000
                OR length(CAST(NEW.related_memory_ids AS BLOB))>1000
                THEN RAISE(ABORT,'attention content budget exceeded') END;
        END;
        CREATE TRIGGER IF NOT EXISTS bounded_attention_update BEFORE UPDATE ON self_states
        BEGIN
            SELECT CASE WHEN NEW.status!='dropped' AND OLD.status='dropped'
                AND (SELECT count(*) FROM self_states WHERE status!='dropped')>=8
                THEN RAISE(ABORT,'attention capacity reached') END;
            SELECT CASE WHEN NEW.status!='dropped' AND (
                length(CAST(NEW.content||NEW.stance||NEW.unresolved_question AS BLOB))>1000
                OR length(CAST(COALESCE(NEW.metadata_json,'') AS BLOB))>2000
                OR length(CAST(NEW.related_memory_ids AS BLOB))>1000)
                THEN RAISE(ABORT,'attention content budget exceeded') END;
            INSERT INTO self_state_history(state_id,payload) VALUES(OLD.state_id,
                json_object('content',OLD.content,'stance',OLD.stance,'status',OLD.status,
                            'metadata',OLD.metadata_json,'memory_ids',OLD.related_memory_ids));
        END;
    ''')
    db.commit()


def current_attention(states):
    rows=states._conn.execute("SELECT * FROM self_states WHERE status!='dropped' ORDER BY last_updated_at DESC LIMIT 8").fetchall()
    return [states._row_to_state(row) for row in rows]


def attention_context(states):
    return attention_context_with_report(states)[0]


def attention_context_with_report(states):
    # Whole entries only; no half assertion or unbounded appendix.
    lines=[];remaining=1294;included=[];omitted=[]
    for row in current_attention(states):
        line=row['content'] + (': '+row['stance'] if row['stance'] else '')
        for key in ('focus', 'research_progress'):
            value = row.get('metadata', {}).get(key)
            if value:
                line += '\n' + key + ': ' + json.dumps(value, ensure_ascii=False, separators=(',', ':'))
        size=len(line.encode('utf-8'))+1
        if size<=remaining:
            lines.append(line);remaining-=size;included.append(row['state_id'])
        else:omitted.append(row['state_id'])
    text='\n'.join(lines)
    return text,dict(used=len(text.encode('utf-8')),clipped=bool(omitted),included_ids=included,omitted_ids=omitted)
