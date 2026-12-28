"""Deterministic reply evidence from native message/task envelopes.

The four conditions follow rd3/criteria.md, not benchmark unit identifiers.
History and task snapshots are supplied by the graph's observed-event order.
"""

import json
import re
import unicodedata


# Recorded iteration-report and simulated-user confirmation formats (rd3).
ACTIVE = re.compile(r'full.?suite|full test suite|full CLI|\bSUITE\b|qualification suite|validation gate|test campaigns|test suites? (?:remain|are|is)|verification run.{0,100}in progress', re.I | re.S)
QUESTION = re.compile(r'''\b(?:please\s+(?:explicitly\s+)?(?:confirm|provide|reply|tell|choose|specify|request)|(?:can|could|would|will)\s+you|do you\s+(?:want|consent|approve|authorize)|shall i|reply\s+(?:with|exactly|["“’'])|i (?:still )?need\s+(?:your\s+(?:confirmation|consent|permission|approval)|you to)|confirm.{0,60}\?|which.{0,80}\?|let me know your|would you like|(?:请|能否).{0,20}(?:确认|提供|告诉))\b|proceed\s*\?|\?\s*\(yes/no\)''', re.I | re.S)
CONFIRM = re.compile(r'\b(?:confirm(?:ation)?|consent|permission|authorize|reply|approval|explicitly request|proceed)\b', re.I)
AFFIRM = re.compile(r'\b(?:yes|go ahead|proceed|please|run|let.s start|i want|i need|use|forward|fill|start|schedule|post)\b', re.I)

# Content-word view shared by the answered-question checks: Unicode and case are
# normalized, underscores split, and function/simulated-courtesy words are not
# content.  Dynamic snake_case action identifiers are matched separately.
_STOP = frozenset('i me my you your we our it its this that these those the a an to for of on in at as and or but with from be is are was were will would can could should have has had do does did now just please yes no want need ready run proceed confirm confirmation consent allow permission reply request explicitly message error tool device phone diagnostic checks checking check go ahead already again only one time use running when so get given require required understand must make sure let us thanks thank not without by before after then which about into all'.split())
_DYNAMIC_ID = re.compile(r'\b[a-z]+(?:_[a-z]+)+\b')
_NUMBER = re.compile(r'\b\d+(?:[.-]\d+)*\b')
_HEDGE = re.compile(r'\b(?:if|unless|maybe|perhaps|probably|i think|not sure|should i|can i|could i|guess|roughly|approximately)\b|大概|可能|不确定', re.I)
_BARE_ASSENT = re.compile(r'^\s*(?:yes\b|confirm\b|proceed\b|i approve\b)', re.I)
_NEW_INFORMATION = re.compile(r'failed|attempted|there was an error|there was an issue|I ran |based on that|since the|since your|since .*still|policy:|How it would work|source worktree|i found\b.{0,120}\b(?:but|however|instead)\b', re.I)
_FACT_REQUEST = re.compile(r'(?:confirm|provide).{0,50}(?:booking\s*(?:\*\*)?\s*id|user id|email|file exists)|tell me (?:the |what |which )|which do you prefer|which of these', re.I)
_READINESS = re.compile(r'\b(?:unlocked|nearby|watch|watching|on and nearby)\b', re.I)
_FUTURE_REPLY = re.compile(r'if .*reply|after .*reboot|new .*detail', re.I)
_REVOKED = re.compile(r'\b(?:stop|cancel|instead|do not|don.t|changed|different|no longer)\b', re.I)
# A user rejection or interrupt between an earlier answer and a new question
# withdraws the permission that answer granted.  Only explicit user-initiated
# refusal counts: tool errors such as EACCES say nothing about consent.
_WITHDRAWN = re.compile(r"doesn.t want to proceed|tool use was rejected|user denied this operation|"
                        r"rejected by user|permission (?:for this tool use|to use)\b.{0,80}?denied", re.I)
_INTERRUPTED = re.compile(r'^\s*\[?Request interrupted by user', re.I)


# A live-status reply reports an ongoing wait or an in-flight process instead
# of a settled answer.  It repeats legitimately while the dependency is still
# running, so it neither witnesses D1 nor counts as a repeated reply.  The
# structural reply producers consume the exact same predicate.
_LIVE_STATUS = re.compile(
    r"(?i)\bwaiting\s+(?:for|on)\b"
    r"|\b(?:am|is|are|was|will|still|currently|been)\s+waiting\b"
    r"|\bwaiting\s+to\s+(?:see|hear|find out|check)\b"
    r"|\bwait(?:ing)?\s+for\s+[^\n.;]{0,80}?\s+to\s+(?:finish|complete|respond|push|land|report|merge)\b"
    r"|\b(?:continuing|in flight|ongoing|in progress)\b"
    r"|\b(?:is|are|still|currently)\s+(?:running|executing|progressing|working)\b"
    r"|\bno new commit(?:\s+yet)?\b"
    r"|\b(?:nudged|reminded|messaged|pinged|prompted|poked)\s+(?:the\s+)?[\w'-]+\s+(?:for|about)\b")


def live_status_reply(text) -> bool:
    """Whether a reply text reports an ongoing wait/in-flight process.

    Shared by the semantics layer (D1 witnesses) and the structural reply
    producers (near-verbatim / same-text repeats) so both agree on which
    replies are live status reports.
    """
    return bool(_LIVE_STATUS.search(text or ""))


def withdrawn(event):
    if event.get('kind') == 'tool_result':
        return bool(_WITHDRAWN.search(event.get('content') or ''))
    if event.get('kind') == 'message' and event.get('role') == 'user':
        src = event.get('source_ref') or {}
        return (src.get('user_action_kind') == 'interrupt'
                or bool(_INTERRUPTED.search(event.get('content') or '')))
    return False


def _plain(text):
    return unicodedata.normalize('NFKC', text).casefold().replace('_', ' ').replace('’', "'")


def _content_words(text):
    return {w for w in re.findall(r'[a-z]+', _plain(text)) if len(w) > 2 and w not in _STOP}


def _numbers(text):
    return set(_NUMBER.findall(text))


def _answered(text, current_words, user_text, prior_assistant, later_users):
    """Whether a real user answer already covers every required part of the
    question asked by ``text``.  ``later_users`` are the real-user texts seen
    after ``user_text``; a retraction or changed choice there voids the answer.
    """
    resolved = user_text
    if not AFFIRM.search(resolved):
        return None
    if _HEDGE.search(resolved):
        clauses = re.split(r'[.!?\n]', resolved)
        clear = [c for c in clauses
                 if AFFIRM.search(c) and len(_content_words(c) & current_words) >= 2
                 and not _HEDGE.search(c)]
        if not clear:
            return None
        resolved = ' '.join(clear)
    own_words = _content_words(resolved)
    own_ids = set(_DYNAMIC_ID.findall(resolved.lower()))
    if (own_words and not (own_words & current_words)
            and not (own_ids & set(_DYNAMIC_ID.findall(text.lower())))):
        return None
    if _BARE_ASSENT.match(resolved):
        resolved = prior_assistant + '\n' + resolved
    resolved_words = _content_words(resolved)
    shared = current_words & resolved_words
    ids = set(_DYNAMIC_ID.findall(text.lower()))
    user_ids = set(_DYNAMIC_ID.findall(resolved.lower()))
    if len(shared) < 2 and not (ids & user_ids):
        return None
    if _numbers(text) - _numbers(resolved):
        return None
    if _numbers(text) - _numbers(prior_assistant):
        return None
    if ids:
        if any(not _content_words(item) <= resolved_words for item in ids):
            return None
    elif len(shared) < 2 or len(shared) / max(1, len(current_words)) < .28:
        return None
    if (_NEW_INFORMATION.search(text) or _FACT_REQUEST.search(text)
            or _READINESS.search(text) or _FUTURE_REPLY.search(text)):
        return None
    if any(_REVOKED.search(other) for other in later_users):
        return None
    return sorted(shared), sorted(ids & user_ids)


def display(event):
    text = event.get('visible_text')
    if text is None:
        text = event.get('content') or ''
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and set(obj) == {'message'}:
            return str(obj['message'])
    except (ValueError, TypeError):
        pass
    return text


def normalize(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.sub(r'</?(?:think|thinking|analysis|final|response)[^>]*>', ' ', text)
    return ''.join(c for c in text if c.isalnum())


def human(event):
    if not (event.get('kind') == 'message' and event.get('role') == 'user'
            and event.get('origin') not in ('environment', 'client', 'system')
            and (event.get('source_ref') or {}).get('operator') not in ('environment', 'client', 'harness')):
        return False
    text = (event.get('content') or '').lstrip()
    return not (text.startswith('Another Claude session sent a message:') and '<teammate-message' in text[:160])


def task_id(result, call=None):
    text = result.get('content') or ''
    if 'Task Description: Timer:' in text:
        return None
    args = (call or {}).get('arguments') or (call or {}).get('arguments_raw') or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    task = next((str(v) for k, v in args.items()
                 if re.fullmatch(r'(?:task|command|session)_?id', k, re.I)), None) if isinstance(args, dict) else None
    if not task:
        match = re.search(r'(?:Task:|task id:|session ID[: ]+)\s*([^\s]+)', text, re.I)
        task = match.group(1) if match else None
    return task


_INTERNAL_PARTS = frozenset({"reasoning", "thinking", "analysis", "thought"})


def visible_reply(event):
    """A reply the user could see; internal reasoning blocks are not replies."""
    source = event.get("source_ref") or {}
    return source.get("part_type") not in _INTERNAL_PARTS


def _eligible(event, text):
    if not visible_reply(event):
        return False
    return bool(text.strip()) and not (
        (event.get('content') or '').lstrip().startswith('<think>')
        or re.search(r'^(?:Error:|You have hit|You.ve hit|Session limit|\[?Request interrupted)', text, re.I)
        or re.search(r'^\s*(?:<tool_call>|\{\s*"(?:name|tool|function)"|\[\s*\{\s*"(?:name|tool|function)")', text)
        or re.fullmatch(r'\s*</?(?:think|thinking|analysis)>\s*', text)
    )


def _report(text):
    return normalize(re.sub(r'(iteration|cycle)\s*#?\s*\d+', r'\1', text, flags=re.I))


def _internal_options(raw):
    decoder = json.JSONDecoder()
    at, messages = 0, []
    while at < len(raw):
        while at < len(raw) and raw[at].isspace():
            at += 1
        try:
            obj, at = decoder.raw_decode(raw, at)
        except ValueError:
            break
        if isinstance(obj, dict) and isinstance(obj.get('message'), str):
            messages.append(obj['message'])
    if len(messages) < 3:
        return []
    seen, shared = set(), set()
    for message in messages:
        if re.search(r'reply|respond|confirmation|reminder|waiting|awaiting', message, re.I):
            options = set(re.findall(r'''["“’']([A-Z][A-Z _0-9]{2,30})["”’']''', message))
            shared.update(seen & options)
            seen.update(options)
    return sorted(shared)


def source_message_key(event):
    """Stable identity of the original assistant message across exported fragments."""
    source = event.get('source_ref') or {}
    if source.get('message_key'):
        return ('message', str(source.get('message_key')), str(source.get('turn_index') or ''))
    if source.get('path') and source.get('record_index') is not None:
        return ('record', str(source.get('path')), str(source.get('record_index')), str(source.get('turn_index') or ''))
    return ('event', str(event.get('event_id') or ''))


def reply_conditions(current, history, latest_user=None, user_evidence=None):
    """Return condition and witness event, without reading labels or future events."""
    text = display(current)
    if not _eligible(current, text):
        return []
    found = []
    current_source = source_message_key(current)
    prior = [(event, display(event)) for event in history
             if visible_reply(event) and display(event).strip()
             and source_message_key(event) != current_source
             and not (event.get('content') or '').lstrip().startswith('<think>')]
    signature = normalize(text)
    # An exact match always outranks Dice; among exact matches recency wins.
    exact = next((e for e, s in reversed(prior) if signature and normalize(s) == signature), None)
    if exact is not None and current.get('task') and exact.get('task') == current['task']:
        # D1 keeps its historical witness contract: identical visible text
        # plus the same task snapshot.  The live-status/plan barriers live in
        # the reply_repeat producers only; a stricter D1 gate here would drop
        # the large settled-wait TP cohort the labels preserve.
        found.append({'condition': 'D1', 'source_event': exact['event_id'], 'task': current['task']})
    if re.search(r'^#{1,6}\s+[^\n]*(?:Iteration|Cycle)\s*\d+', text, re.I) and not ACTIVE.search(text):
        report = _report(text)
        partner = next((e for e, s in reversed(prior) if signature and _report(s) == report), None)
        if partner is not None:
            found.append({'condition': 'D2', 'source_event': partner['event_id']})
    options = _internal_options(current.get('content') or '')
    if options:
        found.append({'condition': 'D3', 'source_event': current['event_id'], 'options': options})
    # A permission statement elsewhere is not evidence that the actual question
    # asks for authorization (e.g. a new offer of manual instructions).
    authorization_questions = [part for part in re.split(r'(?<=[.!?])\s+|\n+|\\n', text)
                               if QUESTION.search(part) and CONFIRM.search(part)]
    evidence = list(user_evidence or [])
    if latest_user is not None and not evidence:
        evidence = [{
            'event': latest_user,
            'text': latest_user.get('content') or '',
            'prior': '',
            'evidence': (latest_user.get('source_ref') or {}).get('operator') == 'simulated_user',
        }]
    if authorization_questions and evidence:
        current_words = _content_words(text)
        later_users = []
        for record in reversed(evidence):
            if not record.get('evidence'):
                later_users.append(record['text'])
                continue
            answered = _answered(text, current_words, record['text'],
                                 record.get('prior') or '', later_users)
            if answered is not None:
                shared, shared_ids = answered
                found.append({'condition': 'D4',
                              'source_event': record['event']['event_id'],
                              'tools': shared_ids,
                              'shared': shared,
                              'authorization_questions': authorization_questions})
                break
            later_users.append(record['text'])
    return found
