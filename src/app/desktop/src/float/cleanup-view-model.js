(function () {
  "use strict";

  var TERMINAL = { succeeded: true, failed: true, unconfirmed: true };
  var ACTIVE_STAGES = { discovered: true, scanning: true, cleaning: true };
  var TRANSITIONS = {
    idle: ["discovered"], discovered: ["scanning", "cleaning", "partial", "completed", "failed", "result_pending"],
    scanning: ["cleaning", "partial", "completed", "failed", "result_pending"], cleaning: ["partial", "completed", "failed", "result_pending"],
    partial: [], completed: [], failed: [], result_pending: ["partial", "completed", "failed"]
  };
  var STATUS_TEXT = {
    idle: "本次暂无清理操作", discovered: "共发现 {tokens} 的冗余行为", scanning: "正在扫描所选冗余行为…", cleaning: "正在清理这些冗余行为…",
    partial: "本次清理部分完成", completed: "本次清理已完成", failed: "本次清理未完成", result_pending: "正在核对本次清理结果…"
  };

  var MISSING_CONSTRAINT_DRAFT_LIMIT = 256;
  var constraintsByKey = new Map();

  function sum(items, selector) { return items.reduce(function (total, item) { return total + selector(item); }, 0); }
  function completeCost(items, field) { return items.every(function (item) { return item[field] !== null && item[field] !== undefined; }); }

  function deriveStage(items, flowState) {
    if (flowState === "scanning" || flowState === "cleaning") return flowState;
    if (!items.length) return "idle";
    if (items.some(function (item) { return item.status === "running" || item.status === "waiting"; })) return "discovered";
    var succeeded = items.filter(function (item) { return item.status === "succeeded"; }).length;
    var failed = items.filter(function (item) { return item.status === "failed"; }).length;
    var pending = items.filter(function (item) { return item.status === "unconfirmed"; }).length;
    if (pending && !succeeded && !failed) return "result_pending";
    if ((succeeded && (failed || pending)) || (failed && pending)) return "partial";
    if (succeeded === items.length) return "completed";
    if (failed === items.length) return "failed";
    return pending ? "result_pending" : "idle";
  }

  function summarize(items) {
    var remaining = items.filter(function (item) { return !TERMINAL[item.status]; });
    var succeeded = items.filter(function (item) { return item.status === "succeeded"; });
    return {
      selectedCount: items.length,
      selectedTokens: sum(items, function (item) { return item.tokens || 0; }),
      selectedCostCny: completeCost(items, "cost_cny") ? sum(items, function (item) { return item.cost_cny; }) : null,
      remainingCount: remaining.length,
      remainingTokens: sum(remaining, function (item) { return item.tokens || 0; }),
      remainingCostCny: completeCost(remaining, "cost_cny") ? sum(remaining, function (item) { return item.cost_cny; }) : null,
      actualSavedTokens: items.length ? sum(succeeded, function (item) { return item.reduced_tokens || 0; }) : null,
      actualSavedCostCny: items.length && completeCost(succeeded, "reduced_cost_cny") ? sum(succeeded, function (item) { return item.reduced_cost_cny; }) : null
    };
  }

  function linkedConstraints(suggestions, items) {
    var keys = new Set(items.map(function (item) { return item.item_key; }));
    return suggestions.filter(function (suggestion) {
      return suggestion.triggered_by_item_keys.some(function (key) { return keys.has(key); });
    });
  }

  function sanitizeConstraintDelivery(delivery) {
    if (!delivery) return undefined;
    return {
      host_kind: delivery.host_kind,
      delivery_state: delivery.delivery_state,
      scope: delivery.scope,
      removable: delivery.removable,
      message: delivery.message
    };
  }

  function preserveConstraintSelections(suggestions) {
    var currentKeys = new Set(suggestions.map(function (suggestion) { return suggestion.constraint_key; }));
    var drafts = suggestions.map(function (suggestion) {
      var previous = constraintsByKey.get(suggestion.constraint_key);
      var draft = Object.assign({}, suggestion, {
        triggered_by_item_keys: (suggestion.triggered_by_item_keys || []).slice(),
        category_labels: (suggestion.category_labels || []).slice(),
        selected: previous ? previous.selected : suggestion.selected
      });
      constraintsByKey.delete(suggestion.constraint_key);
      constraintsByKey.set(suggestion.constraint_key, draft);
      return draft;
    });
    var missingKeys = Array.from(constraintsByKey.keys()).filter(function (key) { return !currentKeys.has(key); });
    while (missingKeys.length > MISSING_CONSTRAINT_DRAFT_LIMIT) constraintsByKey.delete(missingKeys.shift());
    return drafts;
  }

  function groupCleanup(model) {
    var suggestions = preserveConstraintSelections(model.future_constraints.suggestions || []);
    var actions = new Map();
    (model.details.running_sessions || []).forEach(function (session) {
      (session.redundant_actions || []).forEach(function (action) { actions.set(action.item_key, action); });
    });
    (model.live.redundant_actions || []).forEach(function (action) { actions.set(action.item_key, action); });
    var sessionDetails = new Map((model.details.running_sessions || []).map(function (session) { return [session.session_key, session]; }));
    var groups = new Map();
    (model.execution_flow.items || []).forEach(function (execution) {
      var action = actions.get(execution.item_key) || {};
      var sessionKey = execution.session_key || action.session_key || "unassigned";
      if (!groups.has(sessionKey)) groups.set(sessionKey, []);
      groups.get(sessionKey).push(Object.assign({}, execution, {
        session_key: sessionKey,
        session_display_title: execution.session_display_title || action.session_display_title || "当前会话",
        category_label: execution.category_label || action.category_label || "冗余操作",
        tokens: execution.tokens === undefined ? (action.tokens || 0) : execution.tokens,
        cost_cny: execution.cost_cny === undefined ? (action.cost_cny === undefined ? null : action.cost_cny) : execution.cost_cny
      }));
    });
    var sessions = Array.from(groups, function (entry) {
      var sessionKey = entry[0], items = entry[1], constraints = linkedConstraints(suggestions, items);
      var displayTitle = items[0].session_display_title;
      var sessionDetail = sessionDetails.get(sessionKey);
      var sourceLabel = sessionDetail && sessionDetail.source_label || "运行中会话";
      var stage = deriveStage(items, model.execution_flow.stage || model.execution_flow.state);
      items.forEach(function (item) { item.display_status = item.status === "running" && (stage === "scanning" || stage === "cleaning") ? stage : item.status; });
      return {
        sessionKey: sessionKey, displayTitle: displayTitle, sourceLabel: sourceLabel,
        stage: stage, items: items,
        result: summarize(items), constraints: constraints,
        constraintDelivery: sanitizeConstraintDelivery(sessionDetail && sessionDetail.constraint_delivery),
        visibleText: [displayTitle, sourceLabel].concat(items.flatMap(function (item) { return [item.title, item.category_label, item.message]; }), constraints.flatMap(function (item) { return [item.title, item.description]; })).filter(Boolean)
      };
    });
    return { sessions: sessions, summary: summarize(sessions.flatMap(function (session) { return session.items; })) };
  }

  function keepCountersMonotonic(previous, next) {
    if (!previous) return Object.assign({}, next);
    var result = Object.assign({}, next);
    ["remainingCount", "remainingTokens", "remainingCostCny"].forEach(function (key) { if (previous[key] !== null && result[key] !== null) result[key] = Math.min(previous[key], result[key]); });
    ["actualSavedTokens", "actualSavedCostCny"].forEach(function (key) { if (previous[key] !== null && result[key] !== null) result[key] = Math.max(previous[key], result[key]); });
    return result;
  }

  function statusText(stage, summary) { return (STATUS_TEXT[stage] || STATUS_TEXT.idle).replace("{tokens}", (summary && summary.selectedTokens || 0).toLocaleString("zh-CN") + " Token"); }
  function counterFrames(from, to, steps, reducedMotion) {
    if (reducedMotion || from === to) return [to];
    var count=Math.max(1,steps||1), frames=[];
    for(var index=1;index<=count;index++) frames.push(Math.round(from+(to-from)*(index/count)));
    frames[frames.length-1]=to;
    return frames;
  }

  function canTransition(from, to) { return from === to || (TRANSITIONS[from] || []).indexOf(to) >= 0; }
  function createUiState() { return { expandedSessionKeys: new Set(), activeTooltip: null, reducedMotion: false }; }
  function reconcileExpanded(state, sessions, reset) {
    if (reset) state.expandedSessionKeys.clear();
    var active = sessions.filter(function (session) { return ACTIVE_STAGES[session.stage]; });
    if (reset) { if (active[0]) state.expandedSessionKeys.add(active[0].sessionKey); }
    else active.forEach(function (session) { state.expandedSessionKeys.add(session.sessionKey); });
    return state;
  }

  window.CleanupViewModel = { groupCleanup: groupCleanup, summarize: summarize, deriveStage: deriveStage, canTransition: canTransition, keepCountersMonotonic: keepCountersMonotonic, statusText: statusText, counterFrames: counterFrames, createUiState: createUiState, reconcileExpanded: reconcileExpanded };
})();
