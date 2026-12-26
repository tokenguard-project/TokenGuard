(function () {
  "use strict";
  function create(tag, className, content) { var node = document.createElement(tag); if (className) node.className = className; if (content !== undefined) node.textContent = content; return node; }

  var STATUS_CLASS = { waiting: "is-waiting", running: "is-running", scanning: "is-scanning", cleaning: "is-cleaning", succeeded: "is-succeeded", failed: "is-failed", unconfirmed: "is-unconfirmed" };

  /**
   * CompactActionRow — 具体操作行（plan-12 §5 三级视觉层级中的第三级）。
   * options: {
   *   name, sub, tokenText, costText,
   *   mode: "checkbox" | "status",
   *   checked, disabled, onToggle,   // mode:"checkbox"
   *   status,                        // mode:"status"，取值同 STATUS_CLASS 的 key
   *   indent,                        // 是否作为会话/清理块子项额外内缩
   *   selected                       // 是否显示选中态浅背景强调
   * }
   */
  function CompactActionRow(options) {
    var opts = options || {};
    var row = create("div", "compact-row");
    if (opts.indent) row.classList.add("is-indented");
    if (opts.selected) row.classList.add("is-selected");

    if (opts.mode === "status") {
      var dot = create("span", "status-dot");
      dot.classList.add(STATUS_CLASS[opts.status] || "is-waiting");
      row.appendChild(dot);
      if (opts.status === "succeeded") row.classList.add("is-succeeded");
    } else {
      var input = create("input", "chk");
      input.type = "checkbox";
      input.checked = !!opts.checked;
      input.disabled = !!opts.disabled;
      input.setAttribute("aria-label", opts.name || "");
      input.addEventListener("change", function () {
        row.classList.toggle("is-selected", input.checked);
        if (opts.onToggle) opts.onToggle(input.checked);
      });
      row.appendChild(input);
    }

    var main = create("div", "main");
    main.appendChild(create("div", "name", opts.name || ""));
    if (opts.sub) main.appendChild(create("div", "sub", opts.sub));
    row.appendChild(main);

    var num = create("div", "num");
    if (opts.tokenText) num.appendChild(create("span", "tok", opts.tokenText));
    if (opts.costText) num.appendChild(create("span", "cny", opts.costText));
    row.appendChild(num);

    return row;
  }

  /**
   * CompactActionList — 三级行的唯一外层容器，子项用 1px 分隔线区分，不逐项加边框/阴影。
   * rows: HTMLElement[]（通常是 CompactActionRow 的返回值）
   */
  function CompactActionList(rows, options) {
    var opts = options || {};
    var list = create("div", "compact-list");
    if (opts.className) list.classList.add(opts.className);
    (rows || []).forEach(function (row) { list.appendChild(row); });
    return list;
  }

  var CHEVRON_SVG = '<svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true" focusable="false"><path d="M3 2l6 4-6 4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>';

  /**
   * 会话标题行——SessionCard 与 SessionAccordion 共用的排版片段（plan-12 Task 7）。
   * 仅负责生成 .compact-session-title / .compact-session-tok，不关心容器行为。
   */
  function sessionTitleRow(title, tokenText) {
    var row = create("div", "compact-session-title-row");
    row.appendChild(create("div", "compact-session-title", title || ""));
    if (tokenText) row.appendChild(create("div", "compact-session-tok", tokenText));
    return row;
  }

  /**
   * SessionCard — 详情页会话卡片（二级容器，不折叠）。
   * options: { title, tokenText, metaApp, metaLeft, metaRight, resourceText, bodyNode }
   */
  function SessionCard(options) {
    var opts = options || {};
    var card = create("div", "compact-session-card");
    var head = create("div", "compact-session-head");
    head.appendChild(sessionTitleRow(opts.title, opts.tokenText));
    if (opts.metaApp || opts.metaLeft || opts.metaRight) {
      var meta = create("div", "compact-session-meta");
      if (opts.metaApp || opts.metaLeft) {
        var metaLeft = create("span", "meta-left");
        if (opts.metaApp) metaLeft.appendChild(create("b", "app", opts.metaApp));
        if (opts.metaLeft) metaLeft.appendChild(create("span", null, (opts.metaApp ? " · " : "") + opts.metaLeft));
        meta.appendChild(metaLeft);
      }
      if (opts.metaRight) meta.appendChild(create("span", "meta-right", opts.metaRight));
      head.appendChild(meta);
    }
    if (opts.resourceText) head.appendChild(create("div", "compact-session-res", opts.resourceText));
    card.appendChild(head);
    if (opts.bodyNode) card.appendChild(opts.bodyNode);
    return card;
  }

  /**
   * SessionAccordion — 清理页可折叠会话块（plan-12 §6.3）。
   * options: { title, tokenText, expanded, onToggle, bodyNode, id }
   * 组件自带点击/键盘（Enter、Space）折叠行为与图标旋转；
   * 上层（Task 19）可通过 expanded/onToggle 接入按会话 key 管理的展开集合。
   */
  function SessionAccordion(options) {
    var opts = options || {};
    var expanded = !!opts.expanded;
    var wrap = create("div", "compact-accordion");
    var head = create("div", "compact-accordion-head");
    head.setAttribute("role", "button");
    head.setAttribute("tabindex", "0");
    var bodyId = opts.id ? (opts.id + "-body") : ("compact-accordion-body-" + Math.random().toString(36).slice(2));
    head.setAttribute("aria-controls", bodyId);
    head.setAttribute("aria-expanded", expanded ? "true" : "false");

    var chevron = create("span", "chevron");
    chevron.innerHTML = CHEVRON_SVG;
    head.appendChild(chevron);
    head.appendChild(sessionTitleRow(opts.title, opts.tokenText));

    var body = create("div", "compact-accordion-body");
    body.setAttribute("id", bodyId);
    body.hidden = !expanded;
    if (opts.bodyNode) body.appendChild(opts.bodyNode);

    function toggle() {
      expanded = !expanded;
      head.setAttribute("aria-expanded", expanded ? "true" : "false");
      body.hidden = !expanded;
      if (opts.onToggle) opts.onToggle(expanded);
    }
    head.addEventListener("click", toggle);
    head.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " " || event.key === "Spacebar") {
        if (event.preventDefault) event.preventDefault();
        toggle();
      }
    });

    wrap.append(head, body);
    wrap.setExpanded = function (next) { if (next !== expanded) toggle(); };
    wrap.isExpanded = function () { return expanded; };
    return wrap;
  }

  /**
   * SettingsRow — 整行可点击的独立卡设置行（v5 board .set：图标块 + 标题/描述 + 值 + 箭头）。
   * options: { icon, label, desc, valueText, onClick }
   */
  function SettingsRow(options) {
    var opts = options || {};
    var row = create("button", "compact-settings-row");
    row.type = "button";
    if (opts.icon) row.appendChild(create("span", "set-ic", opts.icon));
    var main = create("span", "set-main");
    main.appendChild(create("span", "label", opts.label || ""));
    if (opts.desc) main.appendChild(create("span", "desc", opts.desc));
    row.appendChild(main);
    var value = create("span", "value");
    if (opts.valueText) value.appendChild(create("span", null, opts.valueText));
    var arrow = create("span", "arrow");
    arrow.innerHTML = CHEVRON_SVG;
    value.appendChild(arrow);
    row.appendChild(value);
    if (opts.onClick) row.addEventListener("click", opts.onClick);
    return row;
  }

  /** SettingsList — 设置行的唯一外层容器，行间 1px 分隔线，不逐行加阴影/圆角。 */
  function SettingsList(rows) {
    var list = create("div", "compact-settings-list");
    (rows || []).forEach(function (row) { list.appendChild(row); });
    return list;
  }

  /**
   * LogAccordion — “日志”设置行，默认折叠、收起不占高度、展开后内部滚动（plan-12 §6.4）。
   * options: { icon, label, desc, countText, entries: [{time,event,result}], expanded, onToggle, id }
   */
  function LogAccordion(options) {
    var opts = options || {};
    var expanded = !!opts.expanded;
    var wrap = create("div", "compact-log-accordion");
    var head = create("button", "compact-settings-row compact-log-head");
    head.type = "button";
    var bodyId = opts.id ? (opts.id + "-body") : ("compact-log-body-" + Math.random().toString(36).slice(2));
    head.setAttribute("aria-controls", bodyId);
    head.setAttribute("aria-expanded", expanded ? "true" : "false");
    if (opts.icon) head.appendChild(create("span", "set-ic", opts.icon));
    var main = create("span", "set-main");
    main.appendChild(create("span", "label", opts.label || "日志"));
    if (opts.desc) main.appendChild(create("span", "desc", opts.desc));
    head.appendChild(main);
    var value = create("span", "value");
    if (opts.countText) value.appendChild(create("span", null, opts.countText));
    var chevron = create("span", "chevron");
    chevron.innerHTML = CHEVRON_SVG;
    value.appendChild(chevron);
    head.appendChild(value);

    var body = create("div", "compact-log-body");
    body.setAttribute("id", bodyId);
    body.hidden = !expanded;
    (opts.entries || []).forEach(function (entry) {
      var item = create("div", "compact-log-item");
      item.append(create("span", "t", entry.time || ""), create("span", "e", entry.event || ""), create("span", "r", entry.result || ""));
      body.appendChild(item);
    });

    function toggle() {
      expanded = !expanded;
      head.setAttribute("aria-expanded", expanded ? "true" : "false");
      body.hidden = !expanded;
      if (opts.onToggle) opts.onToggle(expanded);
    }
    head.addEventListener("click", toggle);

    wrap.append(head, body);
    wrap.setExpanded = function (next) { if (next !== expanded) toggle(); };
    wrap.isExpanded = function () { return expanded; };
    return wrap;
  }

  window.CompactComponents = window.CompactComponents || {};
  window.CompactComponents.CompactActionRow = CompactActionRow;
  window.CompactComponents.CompactActionList = CompactActionList;
  window.CompactComponents.SessionCard = SessionCard;
  window.CompactComponents.SessionAccordion = SessionAccordion;
  window.CompactComponents.SettingsRow = SettingsRow;
  window.CompactComponents.SettingsList = SettingsList;
  window.CompactComponents.LogAccordion = LogAccordion;
})();
