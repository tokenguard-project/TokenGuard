"""Past-only reply witnesses attached to actual observed graph nodes."""

from dataclasses import asdict

from src.engine.modeling.graph.edges import CausalEdge
from src.engine.semantics.reply_conditions import display, human, reply_conditions, task_id, withdrawn


def add_reply_relations(graph, events, *, session_id):
    history, calls = [], {}
    snapshot, latest_user = None, None
    users, last_assistant = [], ''
    for observed in events:
        event = asdict(observed)
        if human(event):
            history = []
            latest_user = event
        if event['kind'] in ('context_reset', 'context_trim'):
            history = []
            users = []
        if event['kind'] == 'tool_call':
            calls[event.get('call_id')] = event
        if event['kind'] == 'tool_result':
            identified = task_id(event, calls.get(event.get('call_id')))
            if identified:
                snapshot = identified
            if withdrawn(event):
                users = []
                latest_user = None
        if event['kind'] == 'message' and event.get('role') == 'user':
            if withdrawn(event):
                users = []
                latest_user = None
                continue
            users.append({
                'event': event,
                'text': display(event),
                'prior': last_assistant,
                'evidence': human(event)
                or (event.get('source_ref') or {}).get('operator') == 'simulated_user',
            })
        if event['kind'] != 'message' or event.get('role') not in ('assistant', 'agent'):
            continue
        event['task'] = snapshot
        target = f"prompt:{event['trace_id']}:{event['event_id']}"
        node = graph.nodes.get(target)
        if node is not None and node.kind == 'llm_decision':
            for proof in reply_conditions(event, history, latest_user, users):
                source = f"prompt:{event['trace_id']}:{proof['source_event']}"
                if source not in graph.nodes:
                    continue
                condition = proof['condition']
                edge = CausalEdge(
                    edge_id=f"reply_condition:{condition}:{source}:{target}",
                    source_node_id=source, target_node_id=target,
                    edge_type='feedback', subkind='reply_condition',
                    rule_id='asked_again:v1' if condition == 'D4' else 'reply_repeat:v3',
                    evidence='content', source_confidence='deterministic', confidence=1.0,
                    direction_reason='Earlier reply/user evidence or repeated spans inside this message',
                    evidence_keys=['event_id', 'visible_text'], session_id=session_id,
                    attributes=proof,
                )
                if not graph.spec_edges._has_edge(edge.edge_id):
                    graph.spec_edges.add(edge)
        history.append(event)
        visible = display(event)
        if visible.strip():
            last_assistant = visible
