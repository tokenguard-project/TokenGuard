(function () {
  "use strict";

  var ROUTES = ["live", "details", "execution", "settings"];
  var DELIVERY_STATES = ["prepared", "launched", "observe", "injected_soft", "advisory", "shadow", "pending_restart", "enforced", "unsupported", "failed", "removed"];
  var DELIVERY_KEYS = ["host_kind", "delivery_state", "scope", "removable", "message"];
  var SAFE_SHADOW_MESSAGES = ["约束处于影子模式，未强制执行。", "未强制执行", "Constraint delivery is in shadow mode; not enforced.", "not enforced", "已进入 Hook 影子验证，尚未拦截工具调用"];
  var TOP_KEYS = ["schema_version", "scenario", "source", "observed_at", "collection_metadata", "orb", "navigation", "live", "details", "execution_flow", "future_constraints", "settings", "pricing"];
  // Allowed but not required: the recorded scenarios predate the delivery build.
  var OPTIONAL_TOP_KEYS = ["flavor", "constraint_assist_enabled", "cleanup_records"];
  var FORBIDDEN = /(?:span|finding|node|trace)_id|utilization_score|pressure|trend|peak/i;
  var INTERNAL_COPY = /最近\s*10\s*秒|沿用上一时刻|没有用\s*0|不沿用已失效|统计中/;
  var STATUS_LABELS = { active: "实时数据", recent: "最近一次数据", empty: "当前没有运行中的会话", unavailable: "暂时无法获取实时数据" };

  function clone(value) { return JSON.parse(JSON.stringify(value)); }
  function fail(errors, message) { errors.push(message); }
  function sum(items, selector) { return items.reduce(function (total, item) { return total + selector(item); }, 0); }

  function scan(value, path, errors) {
    if (value === null || value === undefined) return;
    if (typeof value === "string" && INTERNAL_COPY.test(value)) fail(errors, path + ": 含内部说明");
    if (Array.isArray(value)) return value.forEach(function (item, index) { scan(item, path + "[" + index + "]", errors); });
    if (typeof value !== "object") return;
    Object.keys(value).forEach(function (key) {
      if (FORBIDDEN.test(key)) fail(errors, path + ": 禁止字段 " + key);
      scan(value[key], path + "." + key, errors);
    });
  }

  function checkTokenUsage(usage, path, errors) {
    if (!usage) return;
    var keys = ["input", "output", "cache_hit_input", "cache_hit_output"];
    keys.concat(["total"]).forEach(function (key) {
      if (!usage[key] || !Number.isInteger(usage[key].tokens) || usage[key].tokens < 0) fail(errors, path + "." + key + ": Token 非法");
      if (usage[key] && usage[key].cost_cny !== null && (typeof usage[key].cost_cny !== "number" || usage[key].cost_cny < 0)) fail(errors, path + "." + key + ": 金额非法");
    });
    if (usage.total && usage.total.tokens !== sum(keys, function (key) { return usage[key].tokens; })) fail(errors, path + ": Token 总数不一致");
  }

  function normalizeCleanupStage(flow) {
    var explicit = flow && flow.stage;
    var stages = ["idle", "discovered", "scanning", "cleaning", "partial", "completed", "failed", "result_pending"];
    // scanning/cleaning 只能来自后端明确事件；旧响应或未知值按现有执行状态降级。
    if (stages.indexOf(explicit) >= 0) return explicit;
    if (!flow || flow.state === "idle") return "idle";
    if (flow.state === "preview" || flow.state === "running") return "discovered";
    if (flow.result && flow.result.status === "success") return "completed";
    if (flow.result && flow.result.status === "failed") return "failed";
    if (flow.items && flow.items.length && flow.items.every(function (item) { return item.status === "unconfirmed"; })) return "result_pending";
    return "partial";
  }

  function checkConstraintDelivery(delivery, path, errors) {
    if (delivery === undefined) return;
    if (!delivery || typeof delivery !== "object" || Array.isArray(delivery)) { fail(errors, path + ": invalid constraint delivery"); return; }
    Object.keys(delivery).forEach(function (key) { if (DELIVERY_KEYS.indexOf(key) < 0) fail(errors, path + ": forbidden field " + key); });
    if (DELIVERY_STATES.indexOf(delivery.delivery_state) < 0) fail(errors, path + ".delivery_state: invalid");
    if (!(delivery.host_kind === null || delivery.host_kind === "claude")) fail(errors, path + ".host_kind: invalid");
    if (typeof delivery.removable !== "boolean") fail(errors, path + ".removable: invalid");
    if (!(delivery.scope === null || delivery.scope === "cwd")) fail(errors, path + ".scope: invalid");
    if (typeof delivery.message !== "string") fail(errors, path + ".message: invalid");
    else if (delivery.delivery_state === "shadow" && SAFE_SHADOW_MESSAGES.indexOf(delivery.message) < 0) fail(errors, path + ": shadow delivery message is not safely allowlisted");
    if (["shadow", "pending_restart", "removed"].indexOf(delivery.delivery_state) >= 0 && delivery.removable !== false) fail(errors, path + ": delivery state cannot be removable");
    if (delivery.delivery_state === "enforced" && delivery.removable !== true) fail(errors, path + ": enforced delivery must be removable");
  }

  function normalizeViewModel(raw) {
    var errors = [];
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return { _errors: ["输入必须是对象"] };
    Object.keys(raw).forEach(function (key) { if (TOP_KEYS.indexOf(key) < 0 && OPTIONAL_TOP_KEYS.indexOf(key) < 0) fail(errors, "不认识的顶层字段 " + key); });
    TOP_KEYS.forEach(function (key) { if (!Object.prototype.hasOwnProperty.call(raw, key)) fail(errors, "缺少顶层字段 " + key); });
    if (raw.schema_version !== 2) fail(errors, "schema_version 必须为 2");
    scan(raw, "root", errors);
    if (raw.orb && Object.keys(raw.orb).some(function (key) { return /cost|amount|cny|price/i.test(key); })) fail(errors, "悬浮球不得包含金额");
    if (!raw.navigation || raw.navigation.items.map(function (item) { return item.route; }).join(",") !== ROUTES.join(",")) fail(errors, "导航必须固定为四页面");
    checkTokenUsage(raw.live && raw.live.token_usage, "live.token_usage", errors);
    var cumulative = raw.live && raw.live.cumulative_cleanup;
    if (cumulative !== null) {
      if (!cumulative || !Number.isInteger(cumulative.confirmed_reduced_tokens) || cumulative.confirmed_reduced_tokens < 0) {
        fail(errors, "live.cumulative_cleanup：累计清理量非法");
      }
      if (!cumulative || !Number.isInteger(cumulative.confirmed_cleanup_count) || cumulative.confirmed_cleanup_count < 0) {
        fail(errors, "live.cumulative_cleanup.confirmed_cleanup_count：累计清理次数非法");
      }
      if (cumulative && Object.prototype.hasOwnProperty.call(cumulative, "estimated_saved_cny") && cumulative.estimated_saved_cny !== null && (!Number.isFinite(cumulative.estimated_saved_cny) || cumulative.estimated_saved_cny < 0)) {
        fail(errors, "live.cumulative_cleanup.estimated_saved_cny：累计节省金额非法");
      }
    }

    var liveActions = raw.live && Array.isArray(raw.live.redundant_actions) ? raw.live.redundant_actions : [];
    var sessions = raw.details && Array.isArray(raw.details.running_sessions) ? raw.details.running_sessions : [];
    var flat = [];
    sessions.forEach(function (session, sessionIndex) {
      if (session.status !== "running" || session.ended_at !== null) fail(errors, "details.running_sessions[" + sessionIndex + "]: 不是运行中会话");
      checkTokenUsage(session.token_usage, "details.running_sessions[" + sessionIndex + "].token_usage", errors);
      if (!Array.isArray(session.redundant_actions)) fail(errors, "运行中会话缺少冗余操作");
      else session.redundant_actions.forEach(function (action) { if (action.session_key !== session.session_key) fail(errors, "操作归属错误"); flat.push(action); });
    });
    sessions.forEach(function (session, sessionIndex) {
      checkConstraintDelivery(session.constraint_delivery, "details.running_sessions[" + sessionIndex + "].constraint_delivery", errors);
    });
    var detailKeys = new Set(flat.map(function (item) { return item.item_key; }));
    liveActions.forEach(function (action) {
      if (!detailKeys.has(action.item_key)) fail(errors, "实况操作缺少明细证据");
      if (action.selectable !== true) fail(errors, "实况操作不可清理");
    });

    var succeeded = raw.execution_flow && raw.execution_flow.items.filter(function (item) { return item.status === "succeeded"; });
    if (succeeded && (raw.execution_flow.result.reduced_tokens || 0) !== sum(succeeded, function (item) { return item.reduced_tokens || 0; })) fail(errors, "执行结果只能汇总成功项");
    var executionItems = raw.execution_flow && Array.isArray(raw.execution_flow.items) ? raw.execution_flow.items : [];
    var evidence = new Set(flat.concat(executionItems).map(function (item) { return item.item_key; }));
    var categories = new Set(flat.map(function (item) { return item.category_label; }));
    (raw.future_constraints && raw.future_constraints.suggestions || []).forEach(function (suggestion) {
      var linked = suggestion.triggered_by_item_keys.some(function (key) { return evidence.has(key); }) || suggestion.category_labels.some(function (label) { return categories.has(label); });
      if (!linked) fail(errors, "未来约束缺少当前证据关联");
    });

    if (errors.length) return { _errors: errors };
    var vm = clone(raw);
    vm.execution_flow.stage = normalizeCleanupStage(raw.execution_flow);
    vm.stateLabel = STATUS_LABELS[vm.live.state];
    vm.routes = ROUTES.map(function (route, index) { return { route: route, label: vm.navigation.items[index].label }; });
    vm.costUnavailableLabel = "费用暂无法估算";
    vm._errors = [];
    return vm;
  }

  window.LiveConsumptionViewModel = { normalizeViewModel: normalizeViewModel, normalizeCleanupStage: normalizeCleanupStage, ROUTES: ROUTES.slice() };
})();
