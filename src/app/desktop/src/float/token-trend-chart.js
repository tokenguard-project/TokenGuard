(function () {
  "use strict";

  var SIX_HOURS_MS = 6 * 60 * 60 * 1000;
  var MAX_RAW_POINTS = 10_800;
  var MAX_RENDER_POINTS = 120;
  var BUCKET_SECONDS = [2, 10, 60, 300];

  function createStore() {
    return {
      sessionId: null,
      points: [],
    };
  }

  function finiteNonNegative(value) {
    return typeof value === "number" && Number.isFinite(value) && value >= 0
      ? value
      : null;
  }

  function pointFromPressure(pressure, sampledAtMs) {
    return {
      sessionId: pressure.latest_session_id,
      sampledAt: pressure.sampled_at,
      sampledAtMs: sampledAtMs,
      windowSeconds: finiteNonNegative(pressure.current_window_seconds) || 10,
      total: finiteNonNegative(pressure.current_total_tokens),
      input: finiteNonNegative(pressure.current_input_tokens),
      output: finiteNonNegative(pressure.current_output_tokens),
      cacheRead: finiteNonNegative(pressure.current_cache_read_tokens),
      cacheWrite: finiteNonNegative(pressure.current_cache_write_tokens),
      state: pressure.current_token_state,
    };
  }

  function appendPressurePoint(store, pressure) {
    var sessionId = typeof pressure.latest_session_id === "string" &&
      pressure.latest_session_id
      ? pressure.latest_session_id
      : null;
    var state = pressure.current_token_state;
    var sampledAtMs = Date.parse(pressure.sampled_at);
    if (!sessionId) return false;
    if (store.sessionId !== sessionId) {
      store.sessionId = sessionId;
      store.points = [];
    }
    if (
      (state !== "observed" && state !== "idle") ||
      !Number.isFinite(sampledAtMs)
    ) {
      return false;
    }

    var point = pointFromPressure(pressure, sampledAtMs);
    var existingIndex = store.points.findIndex(function (item) {
      return item.sampledAtMs === sampledAtMs;
    });
    if (existingIndex >= 0) {
      store.points[existingIndex] = point;
    } else {
      store.points.push(point);
    }
    store.points.sort(function (left, right) {
      return left.sampledAtMs - right.sampledAtMs;
    });

    var newestMs = store.points[store.points.length - 1].sampledAtMs;
    var cutoffMs = newestMs - SIX_HOURS_MS;
    store.points = store.points.filter(function (item) {
      return item.sampledAtMs >= cutoffMs;
    });
    if (store.points.length > MAX_RAW_POINTS) {
      store.points = store.points.slice(-MAX_RAW_POINTS);
    }
    return true;
  }

  function chooseBucketSeconds(rangeMs) {
    var preferred = rangeMs <= 5 * 60 * 1000
      ? 2
      : rangeMs <= 30 * 60 * 1000
        ? 10
        : rangeMs <= 2 * 60 * 60 * 1000
          ? 60
          : 300;
    var startIndex = BUCKET_SECONDS.indexOf(preferred);
    for (var index = startIndex; index < BUCKET_SECONDS.length; index += 1) {
      var seconds = BUCKET_SECONDS[index];
      if (Math.floor(rangeMs / (seconds * 1000)) + 1 <= MAX_RENDER_POINTS) {
        return seconds;
      }
    }
    return BUCKET_SECONDS[BUCKET_SECONDS.length - 1];
  }

  function aggregatePoints(points, bucketSeconds) {
    if (bucketSeconds === 2) return points.slice();
    var bucketMs = bucketSeconds * 1000;
    var anchorMs = points[0].sampledAtMs;
    var buckets = new Map();

    points.forEach(function (point) {
      var bucketIndex = Math.floor((point.sampledAtMs - anchorMs) / bucketMs);
      var existing = buckets.get(bucketIndex);
      var pointTotal = point.total === null ? -1 : point.total;
      var existingTotal = !existing || existing.total === null ? -1 : existing.total;
      if (
        !existing ||
        pointTotal > existingTotal ||
        (pointTotal === existingTotal && point.sampledAtMs > existing.sampledAtMs)
      ) {
        buckets.set(bucketIndex, point);
      }
    });

    return Array.from(buckets.keys())
      .sort(function (left, right) { return left - right; })
      .map(function (key) { return buckets.get(key); });
  }

  function buildSeries(store, nowMs) {
    var fallbackNow = store.points.length
      ? store.points[store.points.length - 1].sampledAtMs
      : 0;
    var now = typeof nowMs === "number" && Number.isFinite(nowMs)
      ? nowMs
      : fallbackNow;
    var cutoffMs = now - SIX_HOURS_MS;
    var rawPoints = store.points.filter(function (point) {
      return point.sampledAtMs >= cutoffMs && point.sampledAtMs <= now;
    });
    if (!rawPoints.length) {
      return {
        sessionId: store.sessionId,
        points: [],
        bucketSeconds: 2,
        aggregated: false,
        rangeMs: 0,
      };
    }

    var rangeMs = rawPoints[rawPoints.length - 1].sampledAtMs -
      rawPoints[0].sampledAtMs;
    var bucketSeconds = chooseBucketSeconds(rangeMs);
    var points = aggregatePoints(rawPoints, bucketSeconds);
    return {
      sessionId: store.sessionId,
      points: points.slice(-MAX_RENDER_POINTS),
      bucketSeconds: bucketSeconds,
      aggregated: bucketSeconds > 2,
      rangeMs: rangeMs,
    };
  }

  function formatRangeLabel(series) {
    if (!series.points.length) return "暂无趋势";
    if (series.rangeMs <= 5 * 60 * 1000) return "最近 5 分钟";
    if (series.rangeMs <= 30 * 60 * 1000) return "最近 30 分钟";
    if (series.rangeMs <= 2 * 60 * 60 * 1000) return "最近 2 小时";
    return "最近 6 小时";
  }

  function pathFor(points, width, height) {
    if (!points.length) return "";
    var padding = 12;
    var drawableWidth = Math.max(width - padding * 2, 1);
    var drawableHeight = Math.max(height - padding * 2, 1);
    var firstMs = points[0].sampledAtMs;
    var lastMs = points[points.length - 1].sampledAtMs;
    var timeRange = Math.max(lastMs - firstMs, 1);
    var maxTotal = Math.max.apply(
      null,
      points.map(function (point) {
        return point.total === null ? 0 : point.total;
      }).concat([1]),
    );

    return points.map(function (point, index) {
      var x = points.length === 1
        ? width / 2
        : padding + (point.sampledAtMs - firstMs) / timeRange * drawableWidth;
      var total = point.total === null ? 0 : point.total;
      var y = padding + drawableHeight - total / maxTotal * drawableHeight;
      return (index === 0 ? "M " : "L ") + x.toFixed(2) + " " + y.toFixed(2);
    }).join(" ");
  }

  function escapeXml(value) {
    return String(value === null || value === undefined ? "暂未取得" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&apos;");
  }

  function pointTooltip(point, aggregated) {
    return (aggregated ? "区间峰值；" : "") + "采样时间 " + point.sampledAt +
      "；输入 " + (point.input === null ? "暂未取得" : point.input) +
      "；输出 " + (point.output === null ? "暂未取得" : point.output) +
      "；缓存读取 " + (point.cacheRead === null ? "暂未取得" : point.cacheRead) +
      "；缓存写入 " + (point.cacheWrite === null ? "暂未取得" : point.cacheWrite);
  }

  function render(svgRoot, series, options) {
    var width = options && finiteNonNegative(options.width) || 320;
    var height = options && finiteNonNegative(options.height) || 140;
    var path = pathFor(series.points, width, height);
    svgRoot.setAttribute("viewBox", "0 0 " + width + " " + height);
    svgRoot.setAttribute("data-bucket-seconds", series.bucketSeconds);
    svgRoot.setAttribute("data-aggregated", series.aggregated ? "true" : "false");

    if (!series.points.length) {
      svgRoot.innerHTML = "";
      return { path: "" };
    }

    var circles = series.points.map(function (point) {
      var pointIndex = series.points.indexOf(point);
      var pathSegments = path.split(/[ML] /).filter(Boolean);
      var coordinates = pathSegments[pointIndex].trim().split(" ");
      return '<circle cx="' + coordinates[0] +
        '" cy="' + coordinates[1] +
        '" r="3" fill="currentColor" tabindex="0" data-sampled-at="' + escapeXml(point.sampledAt) +
        '" data-total="' + (point.total === null ? "" : point.total) +
        '"><title>' + escapeXml(pointTooltip(point, series.aggregated)) + '</title></circle>';
    }).join("");
    svgRoot.innerHTML = '<path d="' + path + '"></path>' + circles;
    return { path: path };
  }

  window.TokenTrendChart = {
    createStore: createStore,
    appendPressurePoint: appendPressurePoint,
    buildSeries: buildSeries,
    render: render,
    formatRangeLabel: formatRangeLabel,
  };
})();
