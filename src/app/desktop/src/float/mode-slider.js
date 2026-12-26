(function () {
  "use strict";
  function create(tag, className, content) { var node = document.createElement(tag); if (className) node.className = className; if (content !== undefined) node.textContent = content; return node; }

  var LEVEL_NAMES = { 1: "观察", 2: "轻提醒", 3: "平衡", 4: "严格", 5: "极省" };

  /**
   * InfoTooltip — 只渲染五档名称，不解释原理/风险/算法/推荐（plan-12 §7.2）。
   * 默认 hidden，由调用方（通常是 ModeSlider 内部）控制显隐。
   */
  function InfoTooltip() {
    var tip = create("div", "compact-info-tooltip");
    tip.setAttribute("role", "tooltip");
    tip.hidden = true;
    [1, 2, 3, 4, 5].forEach(function (level) {
      var row = create("div", "tooltip-row");
      row.append(create("span", "tooltip-level", "L" + level), create("span", null, LEVEL_NAMES[level]));
      tip.appendChild(row);
    });
    return tip;
  }

  function attachTooltip(button, tooltip) {
    function show() { tooltip.hidden = false; }
    function hide() { tooltip.hidden = true; }
    button.addEventListener("mouseenter", show);
    button.addEventListener("mouseleave", hide);
    button.addEventListener("focus", show);
    button.addEventListener("blur", hide);
    button.addEventListener("keydown", function (event) { if (event.key === "Escape") hide(); });
    return { show: show, hide: hide };
  }

  /**
   * ModeSlider — 五档模式条（plan-12 §7）。
   * 拖动/点击/键盘只改 draftLevel，不自动提交；提交需调用方在保存动作里调用 commit()。
   * options: { label, level, draftLevel, onDraftChange, onCommit }
   * 键盘 ±1/Home/End、拖动吸附、点击轨道跳档均由原生 <input type="range" step="1"> 提供，不重复实现。
   */
  function ModeSlider(options) {
    var opts = options || {};
    var level = opts.level || 3;
    var draft = opts.draftLevel != null ? opts.draftLevel : level;

    var wrap = create("div", "compact-mode-slider");
    var row = create("div", "mode-row");
    var labelGroup = create("span", "mode-label-group");
    labelGroup.appendChild(create("span", "mode-label", opts.label || "模式"));

    var infoBtn = create("button", "mode-info");
    infoBtn.type = "button";
    infoBtn.setAttribute("aria-label", "模式说明");
    infoBtn.textContent = "i";
    labelGroup.appendChild(infoBtn);
    row.appendChild(labelGroup);
    var levelText = create("span", "mode-level", "L" + draft);
    row.appendChild(levelText);
    wrap.appendChild(row);

    var tooltip = InfoTooltip();
    attachTooltip(infoBtn, tooltip);
    wrap.appendChild(tooltip);

    var track = create("div", "mode-track");
    var fill = create("span", "mode-fill");
    var input = create("input", "mode-range");
    input.type = "range"; input.min = "1"; input.max = "5"; input.step = "1";
    input.value = String(draft);
    input.setAttribute("aria-label", "省资源力度档位");
    track.append(fill, input);
    wrap.appendChild(track);

    var scale = create("div", "mode-scale");
    for (var i = 1; i <= 5; i++) scale.appendChild(create("span", "scale-mark", "L" + i));
    wrap.appendChild(scale);

    function paint() {
      levelText.textContent = "L" + input.value;
      fill.style.width = ((Number(input.value) - 1) / 4 * 100) + "%";
    }
    paint();

    input.addEventListener("input", function () {
      draft = Number(input.value);
      paint();
      if (opts.onDraftChange) opts.onDraftChange(draft, draft !== level);
    });

    wrap.getDraftLevel = function () { return draft; };
    wrap.isDirty = function () { return draft !== level; };
    wrap.commit = function () { level = draft; if (opts.onCommit) opts.onCommit(level); };
    wrap.setLevel = function (next) { level = next; draft = next; input.value = String(next); paint(); };
    return wrap;
  }

  window.ModeSlider = window.ModeSlider || {};
  window.ModeSlider.ModeSlider = ModeSlider;
  window.ModeSlider.InfoTooltip = InfoTooltip;
  window.ModeSlider.LEVEL_NAMES = LEVEL_NAMES;
})();
