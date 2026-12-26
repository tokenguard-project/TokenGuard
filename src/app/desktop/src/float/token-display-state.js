(function () {
  "use strict";

  var SNAPSHOT_TTL_MS = 60_000;

  function createStore() {
    return {
      sessionId: null,
      snapshot: null,
    };
  }

  function reset(store) {
    store.sessionId = null;
    store.snapshot = null;
  }

  function finiteNumber(value) {
    return typeof value === "number" && Number.isFinite(value) ? value : null;
  }

  function tokenValues(pressure) {
    return {
      total: finiteNumber(pressure.current_total_tokens),
      input: finiteNumber(pressure.current_input_tokens),
      output: finiteNumber(pressure.current_output_tokens),
      cacheRead: finiteNumber(pressure.current_cache_read_tokens),
      cacheWrite: finiteNumber(pressure.current_cache_write_tokens),
    };
  }

  function resourceText(pressure) {
    var cpu = finiteNumber(pressure.cpu_percent);
    var disk = finiteNumber(pressure.disk_rw_mbps);
    return {
      cpuText: cpu === null
        ? "暂未取得 CPU 采样"
        : "最近可用 CPU 采样 " + cpu.toFixed(2) + "%",
      diskText: disk === null
        ? "暂未取得磁盘采样"
        : "最近可用磁盘采样 " + disk.toFixed(1) + "MB/s",
    };
  }

  function basePresentation(sessionId, pressure) {
    var resources = resourceText(pressure);
    return {
      sessionId: sessionId,
      tokenState: "pending",
      values: null,
      isCarried: false,
      sourceObservedAt: null,
      headline: "会话正在运行",
      detail: "Token 数据将在本次请求完成后更新",
      cpuText: resources.cpuText,
      diskText: resources.diskText,
    };
  }

  function validSnapshot(store, sessionId, nowMs) {
    var snapshot = store.snapshot;
    return Boolean(
      snapshot &&
      snapshot.sessionId === sessionId &&
      nowMs >= snapshot.observedAtMs &&
      nowMs - snapshot.observedAtMs <= SNAPSHOT_TTL_MS
    );
  }

  function derivePresentation(store, pressure, nowMs) {
    var now = typeof nowMs === "number" && Number.isFinite(nowMs)
      ? nowMs
      : Date.now();
    var incomingSessionId = typeof pressure.latest_session_id === "string" &&
      pressure.latest_session_id
      ? pressure.latest_session_id
      : null;
    var isError = pressure.status_level === "error";

    if (incomingSessionId && store.sessionId !== incomingSessionId) {
      reset(store);
      store.sessionId = incomingSessionId;
    } else if (!incomingSessionId && !isError) {
      reset(store);
    }

    var sessionId = incomingSessionId || (isError ? store.sessionId : null);
    var presentation = basePresentation(sessionId, pressure);
    var tokenState = pressure.current_token_state;

    if (!sessionId) {
      presentation.tokenState = isError ? "error" : "idle";
      presentation.headline = isError ? "暂时无法取得 Token 数据" : "当前没有活动会话";
      presentation.detail = isError ? "连接恢复后更新" : "检测到会话后自动更新";
      return presentation;
    }

    if (isError) {
      if (validSnapshot(store, sessionId, now)) {
        presentation.tokenState = "carried";
        presentation.values = store.snapshot.values;
        presentation.isCarried = true;
        presentation.sourceObservedAt = store.snapshot.observedAt;
        presentation.headline = "沿用最近一次已接收的 Token 数据";
        presentation.detail = "连接恢复后更新";
        return presentation;
      }
      presentation.tokenState = "error";
      presentation.headline = "暂时无法取得 Token 数据";
      presentation.detail = "连接恢复后更新";
      return presentation;
    }

    if (tokenState === "observed") {
      var values = tokenValues(pressure);
      var observedAtMs = Date.parse(pressure.sampled_at);
      var observedAt = Number.isFinite(observedAtMs) ? pressure.sampled_at : null;
      presentation.tokenState = "observed";
      presentation.values = values;
      presentation.sourceObservedAt = observedAt;
      presentation.headline = "已取得最近 10 秒 Token 数据";
      presentation.detail = observedAt ? "数据已更新" : "本次数据未提供有效采样时间";
      if (observedAt) {
        store.snapshot = {
          sessionId: sessionId,
          observedAt: observedAt,
          observedAtMs: observedAtMs,
          values: values,
        };
      }
      return presentation;
    }

    if (tokenState === "idle") {
      presentation.tokenState = "idle";
      presentation.values = tokenValues(pressure);
      presentation.sourceObservedAt = Number.isFinite(Date.parse(pressure.sampled_at))
        ? pressure.sampled_at
        : null;
      presentation.headline = "最近 10 秒无新增 Token";
      presentation.detail = "当前窗口已结算为 0";
      return presentation;
    }

    if (validSnapshot(store, sessionId, now)) {
      presentation.tokenState = "carried";
      presentation.values = store.snapshot.values;
      presentation.isCarried = true;
      presentation.sourceObservedAt = store.snapshot.observedAt;
      presentation.headline = "沿用最近一次已接收的 Token 数据";
      presentation.detail = "等待本次请求完成后更新";
      return presentation;
    }

    return presentation;
  }

  window.TokenDisplayState = {
    createStore: createStore,
    derivePresentation: derivePresentation,
    reset: reset,
  };
})();
