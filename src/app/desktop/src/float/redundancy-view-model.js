(function () {
  "use strict";

  function summarizeSelection(actions, selectedKeys) {
    var selected = actions.filter(function (action) { return selectedKeys.indexOf(action.item_key) >= 0; });
    var complete = selected.every(function (action) { return action.cost_cny !== null; });
    return {
      count: selected.length,
      tokens: selected.reduce(function (total, action) { return total + action.tokens; }, 0),
      cost_cny: complete ? selected.reduce(function (total, action) { return total + action.cost_cny; }, 0) : null,
      cost_complete: complete,
      items: selected,
    };
  }

  function mergeExecution(model, response) {
    if (!response || response.ok !== true || !response.execution_flow) throw new Error("执行结果不可用");
    var next = JSON.parse(JSON.stringify(model));
    next.execution_flow = response.execution_flow;
    if (response.settings) next.settings = response.settings;
    next.navigation.current_route = "execution";
    return next;
  }

  function linkedConstraints(model) {
    var keys = new Set(model.live.redundant_actions.map(function (action) { return action.item_key; }));
    return model.future_constraints.suggestions.filter(function (suggestion) {
      return suggestion.triggered_by_item_keys.some(function (key) { return keys.has(key); });
    });
  }

  window.RedundancyViewModel = { summarizeSelection: summarizeSelection, mergeExecution: mergeExecution, linkedConstraints: linkedConstraints };
})();
