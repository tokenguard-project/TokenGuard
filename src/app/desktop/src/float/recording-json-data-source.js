(function () {
  "use strict";
  var ViewModel = window.LiveConsumptionViewModel;
  var KNOWN_SCENARIOS = ["active", "recent", "empty", "unavailable", "unknown-cost", "long-list", "multiple-running", "execution"];
  var EXECUTION_STATES = ["waiting", "running", "succeeded", "failed", "unconfirmed"];
  var scenarioData = null;

  if (!ViewModel || typeof ViewModel.normalizeViewModel !== "function") throw new Error("RecordingJsonDataSource 依赖 LiveConsumptionViewModel");

  function clone(value) { return JSON.parse(JSON.stringify(value)); }
  function assertKnownScenario(name) { if (KNOWN_SCENARIOS.indexOf(name) < 0) throw new Error("未知的录制场景: \"" + name + "\""); }

  function setScenarioData(map) {
    if (!map || typeof map !== "object") throw new Error("scenarioData 必须是对象");
    scenarioData = map;
  }

  function fromJsonData(data) {
    if (!data || data.schema_version !== 2 || data.source !== "recording_fixture") throw new Error("录制数据必须使用合同 v2 且来源为 recording_fixture");
    assertKnownScenario(data.scenario);
    if (typeof window.LiveConsumptionJsonValidator === "function" && !window.LiveConsumptionJsonValidator(data)) throw new Error("录制数据未通过 JSON Schema");
    var vm = ViewModel.normalizeViewModel(data);
    if (vm._errors && vm._errors.length) throw new Error("录制数据归一化失败:\n  - " + vm._errors.join("\n  - "));
    vm._source = "recording_fixture";
    vm._isRecording = true;
    return vm;
  }

  function withExecutionState(data, state) {
    if (!state) return clone(data);
    if (EXECUTION_STATES.indexOf(state) < 0) throw new Error("不支持的执行状态: " + state);
    var next = clone(data);
    next.navigation.current_route = "execution";
    next.execution_flow.state = state === "waiting" ? "preview" : state === "running" ? "running" : "completed";
    next.execution_flow.items.forEach(function (item) {
      item.status = state;
      if (state !== "succeeded") { item.reduced_tokens = null; item.reduced_cost_cny = null; }
      if (state === "succeeded") {
        var source = next.live.redundant_actions.find(function (action) { return action.item_key === item.item_key; });
        item.reduced_tokens = source ? source.tokens : 0;
        item.reduced_cost_cny = source ? source.cost_cny : null;
      }
    });
    var succeeded = next.execution_flow.items.filter(function (item) { return item.status === "succeeded"; });
    next.execution_flow.result = {
      status: state === "running" || state === "waiting" ? "running" : state === "succeeded" ? "success" : state === "failed" ? "failed" : "partial_success",
      success_count: succeeded.length,
      failure_count: state === "failed" ? next.execution_flow.items.length : 0,
      unconfirmed_count: state === "unconfirmed" ? next.execution_flow.items.length : 0,
      reduced_tokens: succeeded.reduce(function (total, item) { return total + (item.reduced_tokens || 0); }, 0),
      reduced_cost_cny: succeeded.every(function (item) { return item.reduced_cost_cny !== null; }) ? succeeded.reduce(function (total, item) { return total + item.reduced_cost_cny; }, 0) : null
    };
    return next;
  }

  function fromScenarioMap(map, name, executionState) {
    assertKnownScenario(name);
    if (!map || !Object.prototype.hasOwnProperty.call(map, name)) throw new Error("场景 \"" + name + "\" 不在 scenarioMap 中");
    return fromJsonData(withExecutionState(map[name], executionState));
  }

  function getLiveConsumptionViewModel(name, options) {
    return Promise.resolve().then(function () {
      if (!scenarioData) throw new Error("RecordingJsonDataSource 未初始化");
      return fromScenarioMap(scenarioData, name, options && options.executionState);
    });
  }

  window.RecordingJsonDataSource = { KNOWN_SCENARIOS: KNOWN_SCENARIOS.slice(), EXECUTION_STATES: EXECUTION_STATES.slice(), setScenarioData: setScenarioData, fromJsonData: fromJsonData, fromScenarioMap: fromScenarioMap, getLiveConsumptionViewModel: getLiveConsumptionViewModel, availableScenarios: function () { return KNOWN_SCENARIOS.filter(function (name) { return scenarioData && Object.prototype.hasOwnProperty.call(scenarioData, name); }); } };
})();
