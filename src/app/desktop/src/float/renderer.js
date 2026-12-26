(function () {
  "use strict";
  var api = window.tokenToolFloating || null;
  var client = document.querySelector(".client");
  var contextMenu = document.querySelector(".context-navigation");
  var model = null;
  var selectedKeys = new Set();
  var route = "live";
  var pendingPreviewId = null;
  var pendingBlock = null;
  var cleanupUiState = window.CleanupViewModel.createUiState();
  var cleanupRoundSignature = null;
  var modeState = {level:3,draftLevel:3,dirty:false};
  var modeSliderNode = null;
  var cleanupCounterState = null;
  var lastCleanupStage = null;
  var settingsUiState = {logsExpanded:false,modeExpanded:false};
  var modeStateInitialized = false;
  var ROUTE_LABELS = {live:"总览",details:"详情",execution:"清理",settings:"设置"};
  var LIVE_REFRESH_INTERVAL_MS = 2500;
  var refreshInFlight = false;
  var hasRendered = false;
  var DRAG_THRESHOLD = 6;
  var dragStart = null;
  var dragged = false;
  var orbCleanupInFlight = false;
  var orbFeedbackTimer = null;
  var orbTrackAnimation = null;
  var orbTrackFrame = null;
  var ORB_CLEANUP_MINIMUM_MS = 1200;
  var ORB_RESULT_HOLD_MS = 1800;

  function q(selector, parent) { return (parent || document).querySelector(selector); }
  function qa(selector, parent) { return Array.from((parent || document).querySelectorAll(selector)); }
  function text(selector, value, parent) { var node = q(selector, parent); if (node) node.textContent = value; }
  function formatTokens(value) { if (value === null || value === undefined) return "暂不可用"; if (value >= 1000000) return (value / 1000000).toFixed(value >= 10000000 ? 0 : 1) + "M Token"; if (value >= 1000) return (value / 1000).toFixed(value % 1000 === 0 ? 0 : 1) + "K Token"; return value.toLocaleString("zh-CN") + " Token"; }
  function formatCumulativeTokens(value) { return value>=1000000?(value/1000000).toFixed(2)+"M":formatTokens(value).replace(" Token",""); }
  function formatRate(value) { return value === null || value === undefined ? "暂不可用" : formatTokens(value).replace(" Token", "") + "/s"; }
  function formatCost(value) { return value === null || value === undefined ? "费用暂无法估算" : "¥" + Number(value).toFixed(value < .01 ? 4 : 2); }
  function formatBytes(value) { if (value === null || value === undefined) return "暂不可用"; if (value >= 1073741824) return (value / 1073741824).toFixed(1) + " GB"; if (value >= 1048576) return (value / 1048576).toFixed(1) + " MB"; if (value >= 1024) return (value / 1024).toFixed(1) + " KB"; return value + " B"; }
  function formatResourceNumber(value) { return Number(value.toFixed(1)).toLocaleString("zh-CN",{maximumFractionDigits:1}); }
  function formatMemoryUsage(used,total) { if (used===null||used===undefined||total===null||total===undefined) return "暂不可用"; return formatResourceNumber(used/1073741824)+" / "+formatResourceNumber(total/1073741824)+" GB"; }
  function formatOverviewMemoryUsage(used,total) { var value=formatMemoryUsage(used,total); return value==="暂不可用"?value:value.replace(" / ","/").replace(" GB",""); }
  function formatTransferRate(value) { if (value===null||value===undefined) return "暂不可用"; if(value>=1073741824)return formatResourceNumber(value/1073741824)+" GB/s";if(value>=1048576)return formatResourceNumber(value/1048576)+" MB/s";if(value>=1024)return Math.round(value/1024).toLocaleString("zh-CN")+" KB/s";return Math.round(value).toLocaleString("zh-CN")+" B/s"; }
  function create(tag, className, content) { var node = document.createElement(tag); if (className) node.className = className; if (content !== undefined) node.textContent = content; return node; }
  function safeUserMessage(value){return !value||/(?:item|session|constraint|span|trace)[_-]?(?:key|id)\b/i.test(value)?"可稍后重试":value;}
  function applyRouteLabels(){qa("[data-route]").forEach(function(node){node.textContent=ROUTE_LABELS[node.dataset.route];node.setAttribute("aria-label",ROUTE_LABELS[node.dataset.route]);});qa("[data-route-title]").forEach(function(node){node.textContent=ROUTE_LABELS[node.dataset.routeTitle];});qa("[data-route-page]").forEach(function(node){node.setAttribute("aria-label",ROUTE_LABELS[node.dataset.routePage]);});qa(".resource-orb").forEach(function(node){node.setAttribute("aria-label","一键清理当前冗余操作");});}

  function actionRow(action, selectable, context) {
    var tokens=action.tokens===undefined?action.reduced_tokens:action.tokens;
    var effectiveStatus=action.display_status||action.status||"waiting";
    var name=context==="preview"?"操作："+action.title:action.title;
    var sub=context==="details"||context==="cleanup"?[action.category_label,context==="cleanup"&&(effectiveStatus==="failed"||effectiveStatus==="unconfirmed")?safeUserMessage(action.message):null].filter(Boolean).join(" · "):context==="preview"?["会话："+action.session_display_title,action.category_label].filter(Boolean).join(" · "):[action.session_display_title,action.category_label].filter(Boolean).join(" · ");
    if(context==="details"&&action.selectable!==true)sub=[sub,"当前不可直接清理，仅供诊断/未来约束"].filter(Boolean).join(" · ");
    var tokenText=tokens===null||tokens===undefined?statusLabel(effectiveStatus):formatTokens(tokens).replace(" Token","");var costText=formatCost(action.cost_cny===undefined?action.reduced_cost_cny:action.cost_cny);if(context==="cleanup")costText=statusLabel(effectiveStatus)+" · "+costText;
    return window.CompactComponents.CompactActionRow({name:name,sub:sub,tokenText:tokenText,costText:costText,mode:selectable?"checkbox":"status",checked:selectedKeys.has(action.item_key),disabled:selectable&&!action.selectable,status:effectiveStatus,selected:selectable&&selectedKeys.has(action.item_key),onToggle:function(checked){checked?selectedKeys.add(action.item_key):selectedKeys.delete(action.item_key);renderSelection();}});
  }

  function renderTokenUsage(usage) {
    var grid = q("[data-token-grid]"); grid.replaceChildren();
    if (!usage) return;
    [["传入 Token","input"],["传出 Token","output"],["缓存读取","cache_hit_input"],["缓存创建","cache_hit_output"]].forEach(function (entry) {
      var cost=usage[entry[1]].cost_cny;
      var value=create("strong",null,formatTokens(usage[entry[1]].tokens).replace(" Token",""));
      if(cost!==null&&cost!==undefined)value.append(create("span",null," · "+formatCost(cost)));
      var cell=create("div","token-cell"); cell.append(create("span",null,entry[0]),value); grid.appendChild(cell);
    });
  }

  function renderResources(resources) {
    var grid=q("[data-resource-grid]"); grid.replaceChildren();
    var items = resources ? [["CPU",resources.cpu_percent===null?"暂不可用":formatResourceNumber(resources.cpu_percent)+"%"],["内存",formatOverviewMemoryUsage(resources.memory_used_bytes,resources.memory_total_bytes)],["磁盘读取",formatTransferRate(resources.disk_read_bytes_per_second)],["磁盘写入",formatTransferRate(resources.disk_write_bytes_per_second)]] : [["CPU","暂不可用"],["内存","暂不可用"],["磁盘读取","暂不可用"],["磁盘写入","暂不可用"]];
    items.forEach(function (item) { var node=create("div","resource-item"); node.append(create("span",null,item[0]),create("strong",null,item[1])); grid.appendChild(node); });
  }

  function renderLive() {
    var usage=model.live.token_usage;
    var cumulative=model.live.cumulative_cleanup;
    var cumulativeCard=q("[data-cumulative-cleanup]");
    cumulativeCard.hidden=!cumulative;
    if(cumulative){
      text("[data-cumulative-cleanup-value]",formatCumulativeTokens(cumulative.confirmed_reduced_tokens));
      var sub=q("[data-cumulative-cleanup-sub]");
      var subParts=[];
      if(typeof cumulative.estimated_saved_cny==="number")subParts.push("预计节省 "+formatCost(cumulative.estimated_saved_cny));
      subParts.push("已完成 "+cumulative.confirmed_cleanup_count+" 次清理");
      sub.textContent=subParts.join(" · ");
      sub.hidden=false;
    }
    text("[data-live-total]",usage?formatTokens(usage.total.tokens).replace(" Token",""):"暂不可用"); var unit=q("[data-live-unit]"); if(unit)unit.hidden=!usage;
    text("[data-live-cost]",usage?formatCost(usage.total.cost_cny):"费用暂无法估算");
    renderTokenUsage(usage); renderResources(model.live.system_resources);
    var list=q("[data-live-actions]");var rows=model.live.redundant_actions.map(function(action){return actionRow(action,true,"live");});list.replaceChildren(rows.length?window.CompactComponents.CompactActionList(rows):create("p","cleanup-empty","当前没有可清理的运行中进程"));
    text("[data-action-count]",model.live.redundant_actions.length+" 项"); renderSelection();
  }

  function renderSelection() {
    if (!model) return; var selected=model.live.redundant_actions.filter(function (action) { return selectedKeys.has(action.item_key); });
    var tokens=selected.reduce(function (total,action) { return total+action.tokens; },0); var complete=selected.every(function (action) { return action.cost_cny!==null; }); var cost=complete?selected.reduce(function (total,action) { return total+action.cost_cny; },0):null;
    var summary=q("[data-selection-summary]");
    if(!selected.length){summary.textContent="未选择操作";}
    else{summary.replaceChildren("已选 ",create("b",null,String(selected.length))," 项 · ",create("b",null,formatTokens(tokens).replace(" Token",""))," Token · "+formatCost(cost));}
    var button=q('[data-action="save-token"]'); if(button) button.disabled=selected.length===0;
  }

  function renderDetails() {
    var list=q("[data-detail-sessions]"); list.replaceChildren(); text("[data-running-count]",model.details.running_sessions.length+" 个会话");
    model.details.running_sessions.forEach(function (session) {
      var rows=session.redundant_actions.map(function(action){return actionRow(action,false,"details");});
      var actions=window.CompactComponents.CompactActionList(rows,{className:"session-action-list"});
      var resources=[["CPU",session.system_resources.cpu_percent+"%"],["内存",formatBytes(session.system_resources.memory_used_bytes)],["读取",formatBytes(session.system_resources.disk_read_bytes_per_second)+"/s"],["写入",formatBytes(session.system_resources.disk_write_bytes_per_second)+"/s"]].map(function(item){return item[0]+" "+item[1];}).join(" · ");
      list.appendChild(window.CompactComponents.SessionCard({title:"会话："+session.display_title,tokenText:formatTokens(session.token_usage.total.tokens).replace(" Token",""),metaApp:session.source_label,metaLeft:"正在运行",metaRight:formatCost(session.token_usage.total.cost_cny),resourceText:resources,bodyNode:actions}));
    });
  }

  function statusLabel(status){return {waiting:"等待处理",running:"正在处理",scanning:"正在扫描",cleaning:"正在清理",succeeded:"已完成",failed:"处理失败",unconfirmed:"结果待确认"}[status]||status;}
  function renderConstraintRows(items,sessionKey,constraintDelivery) {
    // future_constraints 是历史数据：只展示原文，不可勾选、保存或移除。
    var list=create("div","cleanup-constraints");
    items.forEach(function(item){var row=create("div","cleanup-constraint-row");var copy=create("span");copy.append(create("strong",null,item.title),create("small",null,item.description));row.append(copy);list.appendChild(row);});
    return list;
  }
  function renderCleanupSession(session,index) {
    // 历史 direct 会话只读：固定标签，绝不渲染任何会触发外部副作用的控件。
    var historicLegacy=session.items.some(function(item){return item.session_source_kind==="taowork_diagnostics";});
    var sessionTitle=session.displayTitle+(historicLegacy?" · 历史 TaoWork（只读）":"");
    var body=create("div","cleanup-session-body");
    var handling=create("section","cleanup-subsection");handling.append(create("h3",null,"本次处理"),window.CompactComponents.CompactActionList(session.items.map(function(item){return actionRow(item,false,"cleanup");}),{className:"session-action-list"}));
    var result=create("section","cleanup-subsection cleanup-result");result.append(create("h3",null,"本次结果"),create("p",null,"实际减少 "+(session.result.actualSavedTokens===null?"结果待确认":formatTokens(session.result.actualSavedTokens)+" · "+formatCost(session.result.actualSavedCostCny))));
    var constraints=create("section","cleanup-subsection");constraints.append(create("h3",null,"未来约束"),session.constraints.length?renderConstraintRows(session.constraints,session.sessionKey,session.constraintDelivery):create("p","cleanup-empty","暂无相关约束"));if(!session.constraints.length&&session.constraintDelivery)constraints.append(renderConstraintRows([],session.sessionKey,session.constraintDelivery));
    body.append(handling,result,constraints);
    return window.CompactComponents.SessionAccordion({id:"cleanup-session-"+(index+1),title:sessionTitle,tokenText:formatTokens(session.result.selectedTokens),expanded:cleanupUiState.expandedSessionKeys.has(session.sessionKey),bodyNode:body,onToggle:function(expanded){expanded?cleanupUiState.expandedSessionKeys.add(session.sessionKey):cleanupUiState.expandedSessionKeys.delete(session.sessionKey);}});
  }
  function animateCounter(node,from,to,reducedMotion) {
    var frames=window.CleanupViewModel.counterFrames(from,to,24,reducedMotion),index=0;
    function paint(){node.textContent=formatTokens(frames[index++]);if(index<frames.length)requestAnimationFrame(paint);}
    paint();
  }
  function renderCleanupCounters(summary,reset) {
    var next=reset?summary:window.CleanupViewModel.keepCountersMonotonic(cleanupCounterState,summary);var previous=reset||!cleanupCounterState?next:cleanupCounterState;cleanupCounterState=next;
    var host=q("[data-cleanup-summary]");var pending=create("div","cleanup-metric"),saved=create("div","cleanup-metric");var pendingValue=create("strong"),savedValue=create("strong");pending.append(create("span",null,"待处理"),pendingValue,create("small",null,formatCost(next.remainingCostCny)));saved.append(create("span",null,"实际减少"),savedValue,create("small",null,formatCost(next.actualSavedCostCny)));host.replaceChildren(pending,saved);
    animateCounter(pendingValue,previous.remainingTokens,next.remainingTokens,cleanupUiState.reducedMotion);if(next.actualSavedTokens===null)savedValue.textContent="结果待确认";else animateCounter(savedValue,previous.actualSavedTokens===null?0:previous.actualSavedTokens,next.actualSavedTokens,cleanupUiState.reducedMotion);
  }
  function renderCleanupStatus(stage,summary) {
    var node=q("[data-execution-state]");node.textContent=window.CleanupViewModel.statusText(stage,summary);
    if(stage!==lastCleanupStage&&!cleanupUiState.reducedMotion&&node.animate)node.animate([{opacity:1,transform:"translateY(0)"},{opacity:.2,transform:"translateY(-4px)",offset:.5},{opacity:1,transform:"translateY(0)"}],{duration:360,easing:"ease"});lastCleanupStage=stage;
  }
  function renderExecution() {
    var marklong=!!(model&&model.flavor==="marklong");
    // 交付形态的清理页只留「本次省下的记录 + 一个总开关」。节点全部保留、只切 hidden——
    // 现有像素基线测试量的就是这几个节点，删了会连带改 5 个测试文件。
    ["[data-cleanup-mode]","[data-cleanup-summary]","[data-cleanup-sessions]"].forEach(function(selector){var node=q(selector);if(node)node.hidden=marklong;});
    var saveConstraintsButton=q('[data-action="save-constraints"]');if(saveConstraintsButton)saveConstraintsButton.hidden=true;
    ["[data-cleanup-records]","[data-constraint-assist]"].forEach(function(selector){var node=q(selector);if(node)node.hidden=!marklong;});
    if(marklong){renderCleanupRecords();renderConstraintAssist();return;}
    var flow=model.execution_flow;var cleanup=window.CleanupViewModel.groupCleanup(model);var signature=flow.items.map(function(item){return item.item_key;}).join("|");var reset=!!signature&&signature!==cleanupRoundSignature;cleanupUiState.reducedMotion=!!((window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches)||(window.localStorage&&window.localStorage.getItem("reduce-motion")==="true"));window.CleanupViewModel.reconcileExpanded(cleanupUiState,cleanup.sessions,reset);cleanupRoundSignature=signature||cleanupRoundSignature;
    var stage=window.CleanupViewModel.deriveStage(cleanup.sessions.flatMap(function(session){return session.items;}),flow.stage||flow.state);renderCleanupStatus(stage,cleanup.summary);
    renderCleanupCounters(cleanup.summary,reset);
    var list=q("[data-cleanup-sessions]");list.replaceChildren();cleanup.sessions.forEach(function(session,index){list.appendChild(renderCleanupSession(session,index));});
  }

  function cleanupRecordRow(record){
    var when=record.confirmed_at?logTime(record.confirmed_at):"";
    var blocked=record.blocked_count>0?"已拦截 "+record.blocked_count+" 次":"尚未再次触发";
    return window.CompactComponents.CompactActionRow({name:record.title,sub:[when,record.category_label,blocked].filter(Boolean).join(" · "),mode:"status",status:record.blocked_count>0?"succeeded":"waiting"});
  }
  function renderCleanupRecords(){
    var host=q("[data-cleanup-records]");if(!host)return;
    var records=Array.isArray(model.cleanup_records)?model.cleanup_records:[];
    text("[data-execution-state]",records.length?"本次已省下 "+records.length+" 项":"本次还没有省下的操作");
    host.replaceChildren(window.CompactComponents.CompactActionList(records.map(cleanupRecordRow),{className:"cleanup-record-list"}));
  }
  function renderConstraintAssist(){
    var host=q("[data-constraint-assist]");if(!host)return;var enabled=model.constraint_assist_enabled!==false;
    host.replaceChildren(window.CompactComponents.SettingsList([window.CompactComponents.SettingsRow({icon:"◆",label:"智能约束相关冗余",desc:"关闭后不再向会话补充省资源提示",valueText:enabled?"开":"关",onClick:function(){setConstraintAssist(!enabled);}})]));
  }
  async function setConstraintAssist(next){
    try{
      var response=api&&api.performAction?await api.performAction({kind:"set-constraint-assist",enabled:next}):null;
      if(!response||response.ok!==true)throw new Error(response&&response.error||"保存失败");
      model.constraint_assist_enabled=response.enabled!==false;renderConstraintAssist();
      showToast(model.constraint_assist_enabled?"已开启智能约束相关冗余":"已关闭智能约束相关冗余");
    }catch(error){showToast(safeUserMessage(error&&error.message));}
  }

  function mountModeSlider(host){modeSliderNode=window.ModeSlider.ModeSlider({label:"省资源力度",level:modeState.level,draftLevel:modeState.draftLevel,onDraftChange:function(level,dirty){modeState.draftLevel=level;modeState.dirty=dirty;renderSettings();syncModeSliderSurface();}});host.replaceChildren(modeSliderNode);}
  function syncModeSliderSurface(){qa("[data-mode-slider-host]").forEach(function(host){host.replaceChildren();});var marklong=!!(model&&model.flavor==="marklong");var host=route==="execution"?(marklong?null:q("[data-cleanup-mode]")):route==="settings"&&!marklong&&settingsUiState.modeExpanded?q("[data-settings-mode-slider]"):null;if(host)mountModeSlider(host);}
  function logResult(value){return /失败/.test(value)?"失败":/待|确认/.test(value)?"待确认":"成功";}
  function logTime(value){var date=new Date(value);return Number.isNaN(date.getTime())?"":date.toLocaleTimeString("zh-CN",{hour:"2-digit",minute:"2-digit",hour12:false});}
  function renderSettings(){
    var list=q("[data-settings-list]");var enabled=model.settings.rules.filter(function(rule){return rule.enabled;}).length;var marklong=!!(model&&model.flavor==="marklong");
    // L1–L5 对盒子链路实证零作用（等级在服务端被写死），交付形态不给用户这个旋钮。
    var rows=[];if(!marklong)rows.push(window.CompactComponents.SettingsRow({icon:"◆",label:"省资源力度",desc:"决定自动清理的积极程度",valueText:"L"+modeState.draftLevel,onClick:function(){settingsUiState.modeExpanded=!settingsUiState.modeExpanded;renderSettings();syncModeSliderSurface();}}));rows.push(window.CompactComponents.SettingsRow({icon:"▤",label:"规则",desc:"选择可识别和处理的冗余类型",valueText:enabled+"/"+model.settings.rules.length,onClick:function(){handleSetting("rules");}}));
    rows.push(window.CompactComponents.LogAccordion({id:"settings-log",icon:"☰",label:"日志",desc:"查看最近的检测与清理记录",countText:model.settings.injection_records.length+"条",expanded:settingsUiState.logsExpanded,onToggle:function(expanded){settingsUiState.logsExpanded=expanded;},entries:model.settings.injection_records.map(function(item){return {time:logTime(item.timestamp),event:item.title,result:logResult(item.result)};})}));var panel=q("[data-settings-mode-panel]");var settingsList=window.CompactComponents.SettingsList(rows);list.replaceChildren(settingsList);settingsList.children[0].after(panel);panel.hidden=marklong||!settingsUiState.modeExpanded;
  }

  // 悬浮球的数据轨内容盒只有 130px，"暂不可用" 三段并排要 174px 会被裁字。面板里空间充足，
// 仍用完整措辞，所以只在球上收成破折号，不动 formatTokens/formatRate 本身。
function orbPlaceholder(value){return value==="暂不可用"?"—":value;}
  function renderOrb(){text("[data-orb-total]",orbPlaceholder(formatTokens(model.orb.total_tokens).replace(" Token","")));text("[data-orb-input-rate]",orbPlaceholder(formatRate(model.orb.input_tokens_per_second)));text("[data-orb-output-rate]",orbPlaceholder(formatRate(model.orb.output_tokens_per_second)));}

  function setOrbCleanupState(state,message){
    var orb=q(".resource-orb");if(!orb)return;
    orb.dataset.cleanupState=state;
    orb.setAttribute("aria-busy",state==="cleaning"?"true":"false");
    text("[data-orb-feedback]",message||"");
  }
  function reducedMotionEnabled(){
    return !!((window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches)||(window.localStorage&&window.localStorage.getItem("reduce-motion")==="true"));
  }
  function easeInOut(value){return value<.5?2*value*value:1-Math.pow(-2*value+2,2)/2;}
  function orbPlaybackRate(elapsed){
    if(elapsed<=360)return 1;
    if(elapsed<=820)return 1+(1.875-1)*easeInOut((elapsed-360)/460);
    if(elapsed<=1200)return 1.875+(3.462-1.875)*easeInOut((elapsed-820)/380);
    return 3.462;
  }
  function stopOrbTrackMotion(){
    if(orbTrackFrame!==null){cancelAnimationFrame(orbTrackFrame);orbTrackFrame=null;}
    if(orbTrackAnimation){orbTrackAnimation.cancel();orbTrackAnimation=null;}
  }
  function createOrbTrackAnimation(){
    var group=q("[data-orb-track-group]");
    if(!group||!group.animate||reducedMotionEnabled())return null;
    return group.animate([{transform:"rotate(0deg)"},{transform:"rotate(360deg)"}],{duration:900,iterations:Infinity,easing:"linear"});
  }
  function startOrbHoverMotion(orb){
    if(!orb)return;
    orb.dataset.trackHover="true";
    if(orbCleanupInFlight||orb.dataset.cleanupState!=="idle")return;
    if(reducedMotionEnabled())return;
    if(!orbTrackAnimation)orbTrackAnimation=createOrbTrackAnimation();
    if(orbTrackAnimation)orbTrackAnimation.playbackRate=1;
  }
  function stopOrbHoverMotion(orb){
    if(orb)orb.dataset.trackHover="false";
    if(orbCleanupInFlight||(orb&&orb.dataset.cleanupState!=="idle"))return;
    stopOrbTrackMotion();
  }
  function startOrbTrackMotion(startedAt){
    if(reducedMotionEnabled())return;
    if(!orbTrackAnimation)orbTrackAnimation=createOrbTrackAnimation();
    if(!orbTrackAnimation)return;
    orbTrackAnimation.playbackRate=1;
    function accelerate(){
      if(!orbTrackAnimation)return;
      var rate=orbPlaybackRate(performance.now()-startedAt);
      orbTrackAnimation.playbackRate=rate;
      orbTrackFrame=requestAnimationFrame(accelerate);
    }
    orbTrackFrame=requestAnimationFrame(accelerate);
  }
  function delay(milliseconds){return new Promise(function(resolve){setTimeout(resolve,milliseconds);});}
  function returnOrbToIdle(){
    clearTimeout(orbFeedbackTimer);
    orbFeedbackTimer=setTimeout(function(){var orb=q(".resource-orb");stopOrbTrackMotion();setOrbCleanupState("idle","");orbCleanupInFlight=false;if(orb&&orb.dataset.trackHover==="true")startOrbHoverMotion(orb);},ORB_RESULT_HOLD_MS);
  }

  async function cleanupFromOrb(){
    if(orbCleanupInFlight)return;
    if(!model||model.source!=="recording_fixture"){
      navigate("live");client.dataset.panelOpen="true";if(api&&api.setExpanded)api.setExpanded(true);
      return;
    }
    var executable=model.live.redundant_actions.filter(function(item){return item.selectable===true;});
    if(!executable.length){
      setOrbCleanupState("idle","");
      navigate("live");client.dataset.panelOpen="true";if(api&&api.setExpanded)api.setExpanded(true);
      showToast("当前没有可清理内容");return;
    }
    var startedAt=performance.now();
    var response=null;
    var failure=null;
    orbCleanupInFlight=true;setOrbCleanupState("cleaning","正在清理");
    startOrbTrackMotion(startedAt);
    try{
      if(!api||!api.performAction)throw new Error("清理服务暂不可用");
      var keys=executable.map(function(item){return item.item_key;});
      var preview=await api.performAction({kind:"preview-current",item_keys:keys,finding_ids:keys});
      if(!preview||preview.ok!==true)throw new Error(preview&&preview.error||"清理预览失败");
      response=await api.performAction({kind:"execute-current",preview_id:preview.preview.preview_id});
      if(!response||response.ok!==true)throw new Error(response&&response.error||"清理失败");
    }catch(error){
      failure=error;
    }
    await delay(Math.max(0,ORB_CLEANUP_MINIMUM_MS-(performance.now()-startedAt)));
    stopOrbTrackMotion();
    if(failure){
      setOrbCleanupState("failed","清理失败");
      returnOrbToIdle();
      if(client.dataset.panelOpen==="true")showToast(failure.message||"处理失败，可稍后重试");
      return;
    }
    var result=response.execution_flow&&response.execution_flow.result;
    var reduced=result&&result.reduced_tokens;
    var items=response.execution_flow&&response.execution_flow.items||[];
    if(!Number.isInteger(reduced)||reduced<0||!items.length||items.some(function(item){return item.status!=="succeeded"||!Number.isInteger(item.reduced_tokens)||item.reduced_tokens<0;})||items.reduce(function(total,item){return total+item.reduced_tokens;},0)!==reduced){
      setOrbCleanupState("failed","清理失败");
      returnOrbToIdle();
      return;
    }
    model=window.RedundancyViewModel.mergeExecution(model,response);
    render(model,true);
    await load(true);
    setOrbCleanupState("success","已减少 "+formatTokens(reduced));
    returnOrbToIdle();
  }

  function render(next,preserveUiState){var currentRoute=route;var availableKeys=new Set(next.live.redundant_actions.map(function(a){return a.item_key;}));model=next;if(!modeStateInitialized){var exact=model.settings.intervention_level;modeState.level=modeState.draftLevel=exact&&/^L[1-5]$/.test(exact)?Number(exact.slice(1)):{温和:2,均衡:3,积极:4}[model.settings.saving_level]||3;modeStateInitialized=true;}selectedKeys=preserveUiState?new Set(Array.from(selectedKeys).filter(function(key){return availableKeys.has(key);})):new Set(model.live.redundant_actions.filter(function(a){return a.selected;}).map(function(a){return a.item_key;}));renderOrb();renderLive();renderDetails();renderExecution();renderSettings();navigate(preserveUiState?currentRoute:(model.navigation.current_route||"live"));hasRendered=true;}

  function navigate(next){if(["live","details","execution","settings"].indexOf(next)<0)return;route=next;client.dataset.currentRoute=route;qa("[data-route-page]").forEach(function(page){var active=page.dataset.routePage===route;page.classList.toggle("is-active",active);page.hidden=!active;});qa(".top-navigation [data-route]").forEach(function(button){button.setAttribute("aria-current",button.dataset.route===route?"page":"false");});syncModeSliderSurface();hideContextMenu();}
  // 按导航层实测尺寸钳制在窗口内。原实现用 innerWidth/innerHeight - 200 这个魔数：200 与
// 实际菜单（190x96）无关，也没有下界，窗口任一边小于 200px 时结果为负——收起态
// 258x108 下菜单被推到 top:-92，只剩底部 4px 可见。
function showContextMenu(event){
    event.preventDefault();
    contextMenu.hidden=false;
    var box=contextMenu.getBoundingClientRect();
    contextMenu.style.left=Math.max(0,Math.min(event.clientX,innerWidth-box.width))+"px";
    contextMenu.style.top=Math.max(0,Math.min(event.clientY,innerHeight-box.height))+"px";
    var first=q("button",contextMenu);if(first)first.focus();
  }
  function hideContextMenu(){contextMenu.hidden=true;}
  function bindOrb(orb){
    orb.dataset.trackHover="false";
    orb.addEventListener("pointerenter",function(){startOrbHoverMotion(orb);});
    orb.addEventListener("pointerleave",function(){stopOrbHoverMotion(orb);});
    orb.addEventListener("pointerdown",function(event){if(event.button!==0)return;dragStart={x:event.screenX,y:event.screenY};dragged=false;orb.setPointerCapture&&orb.setPointerCapture(event.pointerId);});
    orb.addEventListener("pointermove",function(event){if(!dragStart)return;var dx=event.screenX-dragStart.x,dy=event.screenY-dragStart.y;if(Math.hypot(dx,dy)>=DRAG_THRESHOLD)dragged=true;if(dragged&&api&&api.moveBy){api.moveBy(dx,dy);dragStart={x:event.screenX,y:event.screenY};}});
    orb.addEventListener("pointerup",function(){dragStart=null;setTimeout(function(){dragged=false;},0);});
    orb.addEventListener("click",function(event){if(dragged){event.preventDefault();return;}cleanupFromOrb();});
    orb.addEventListener("contextmenu",showContextMenu);
  }
  function showToast(message){var toast=q("[data-toast]");toast.textContent=message;toast.hidden=false;clearTimeout(showToast.timer);showToast.timer=setTimeout(function(){toast.hidden=true;},2200);}

  function renderPreview(items){var list=q("[data-preview-list]");list.replaceChildren(window.CompactComponents.CompactActionList(items.map(function(item){return actionRow(item,false,"preview");})));}
  async function previewSelection(){
    var summary=window.RedundancyViewModel.summarizeSelection(model.live.redundant_actions,Array.from(selectedKeys));
    if(!summary.count){showToast("请先选择可省冗余操作");return;}
    var selectedItems=model.live.redundant_actions.filter(function(action){return selectedKeys.has(action.item_key);});
    var boxItems=selectedItems.filter(function(action){return action.session_source_kind==="hermes_diagnostics";});
    var otherItems=selectedItems.filter(function(action){return action.session_source_kind!=="hermes_diagnostics";});
    if(boxItems.length&&otherItems.length){showToast("请分别处理盒子会话与本机会话的项");return;}
    if(boxItems.length){
      var groups={};
      boxItems.forEach(function(action){(groups[action.session_key]=groups[action.session_key]||[]).push(action.item_key);});
      pendingBlock=groups;pendingPreviewId=null;
      renderPreview(summary.items);q("[data-preview-dialog]").showModal();
      return;
    }
    pendingBlock=null;
    try{
      var response=api&&api.performAction?await api.performAction({kind:"preview-current",item_keys:Array.from(selectedKeys),finding_ids:Array.from(selectedKeys)}):{ok:true,preview:{preview_id:"local-preview",items:summary.items}};
      if(!response||response.ok!==true)throw new Error(response&&response.error||"预览失败");
      pendingPreviewId=response.preview.preview_id;renderPreview(response.preview.items||summary.items);q("[data-preview-dialog]").showModal();
    }catch(error){showToast(error.message||"暂时无法预览");}
  }
  async function executePreview(event){
    event.preventDefault();q("[data-preview-dialog]").close();
    if(pendingBlock){
      var groups=pendingBlock;pendingBlock=null;
      var sessionIds=Object.keys(groups);
      showToast("正在省下所选动作");
      try{
        for(var i=0;i<sessionIds.length;i++){
          var sid=sessionIds[i];
          var blockResponse=api&&api.performAction?await api.performAction({kind:"hook-block-current",session_id:sid,finding_ids:groups[sid]}):null;
          if(!blockResponse||blockResponse.ok!==true)throw new Error(blockResponse&&blockResponse.error||"处理失败");
        }
        selectedKeys.clear();await load(true);showToast("已省下，后续再出现会自动跳过");
      }catch(error){showToast(error.message||"处理失败，可稍后重试");}
      return;
    }
    showToast("已接收，正在处理");navigate("execution");
    model.execution_flow.state="running";model.execution_flow.stage="discovered";model.execution_flow.items=window.RedundancyViewModel.summarizeSelection(model.live.redundant_actions,Array.from(selectedKeys)).items.map(function(item){return {item_key:item.item_key,title:item.title,status:"running",reduced_tokens:null,reduced_cost_cny:null,message:"正在处理"};});model.execution_flow.result={status:"running",success_count:0,failure_count:0,unconfirmed_count:0,reduced_tokens:0,reduced_cost_cny:0};renderExecution();
    try{var response=api&&api.performAction?await api.performAction({kind:"execute-current",preview_id:pendingPreviewId}):null;if(!response)throw new Error("执行结果不可用");model=window.RedundancyViewModel.mergeExecution(model,response);renderExecution();renderSettings();showToast("已完成，实际减少 "+formatTokens(model.execution_flow.result.reduced_tokens));}
    catch(error){model.execution_flow.state="completed";model.execution_flow.result.status="failed";renderExecution();showToast(error.message||"处理失败，可稍后重试");}
    pendingPreviewId=null;
  }
  function exactInterventionLevel(){return "L"+modeState.draftLevel;}
  function commitInterventionLevel(response){
    if(response.future_constraints)model.future_constraints=response.future_constraints;
    if(response.settings)model.settings=response.settings;
    if(modeSliderNode&&modeSliderNode.commit)modeSliderNode.commit();
    modeState.level=modeState.draftLevel;modeState.dirty=false;
    var savedLevel=modeState.level<=2?"温和":modeState.level>=4?"积极":"均衡";
    model.settings.intervention_level=exactInterventionLevel();model.settings.saving_level=savedLevel;
    if(model.future_constraints)model.future_constraints.saving_level=savedLevel;
  }
  async function saveInterventionLevel(){
    try{var response=api&&api.performAction?await api.performAction({kind:"save-intervention-level",intervention_level:"L"+modeState.draftLevel}):null;if(!response||response.ok!==true)throw new Error(response&&response.error||"保存失败");commitInterventionLevel(response);renderExecution();renderSettings();syncModeSliderSurface();showToast("省资源力度已保存");}
    catch(error){showToast("省资源力度保存失败");}
  }
  function handleSetting(kind){
    if(kind==="rules"){var enabled=model.settings.rules.filter(function(rule){return rule.enabled;}).length;var turnOn=enabled!==model.settings.rules.length;model.settings.rules.forEach(function(rule){rule.enabled=turnOn;});showToast(turnOn?"规则已全部开启":"规则已全部关闭");}
    renderSettings();syncModeSliderSurface();
  }

  applyRouteLabels();
  // 收起态下点球固定触发一键清理，右键导航是打开面板的唯一入口。navigate() 只切换页面、
  // 不负责展开，所以这里必须显式展开并通知主进程放大窗口——否则收起态点菜单看起来毫无反应：
  // 页面在背后切了，但 .panel 仍是 display:none，窗口也还是 258x108。
  qa("[data-route]").forEach(function(button){button.addEventListener("click",function(){
    if(client.dataset.panelOpen!=="true"){
      client.dataset.panelOpen="true";
      if(api&&api.setExpanded)api.setExpanded(true);
    }
    navigate(button.dataset.route);
  });});
  qa(".resource-orb").forEach(bindOrb);
  window.addEventListener("beforeunload",stopOrbTrackMotion);
  document.addEventListener("visibilitychange",function(){if(model)renderOrb();});
  document.addEventListener("contextmenu",function(event){if(!event.target.closest(".panel"))showContextMenu(event);});
  document.addEventListener("keydown",function(event){if(event.key==="Escape"){hideContextMenu();var dialog=q("[data-preview-dialog]");if(dialog&&dialog.open)dialog.close();}if(!contextMenu.hidden&&(event.key==="ArrowDown"||event.key==="ArrowUp")){event.preventDefault();var items=qa("button",contextMenu);var index=items.indexOf(document.activeElement);items[(index+(event.key==="ArrowDown"?1:-1)+items.length)%items.length].focus();}});
  q('[data-action="close"]').addEventListener("click",function(){client.dataset.panelOpen="false";if(api&&api.setExpanded)api.setExpanded(false);});
  q('[data-action="refresh"]').addEventListener("click",function(){load(true);});
  q('[data-action="cumulative-detail"]').addEventListener("click",function(){navigate("details");});
  q('[data-action="save-token"]').addEventListener("click",previewSelection);
  q('[data-action="confirm-execution"]').addEventListener("click",executePreview);
  q('[data-action="save-settings-mode"]').addEventListener("click",saveInterventionLevel);

  function unavailableModel(){return {schema_version:2,stateLabel:"暂时无法获取实时数据",orb:{variant:"rate",status:"unavailable",total_tokens:null,input_tokens_per_second:null,output_tokens_per_second:null},navigation:{current_route:route},live:{state:"unavailable",cumulative_cleanup:null,token_usage:null,system_resources:null,redundant_actions:[]},details:{running_sessions:[]},execution_flow:{state:"idle",items:[],result:{success_count:0,failure_count:0,unconfirmed_count:0,reduced_tokens:null,reduced_cost_cny:null}},future_constraints:{current_mode:"自动模式",saving_level:"均衡",save_state:"idle",suggestions:[]},settings:{saving_level:"均衡",rules:[],mode:"自动模式",orb_variant:"rate",injection_records:[]}};}
  async function load(background){var dialog=q("[data-preview-dialog]");if(refreshInFlight||(background&&dialog&&dialog.open))return;var initial=!hasRendered;refreshInFlight=true;try{if(!api||!api.getDetail)throw new Error("实时数据接口不可用");var raw=await api.getDetail();if(!raw||raw.schema_version!==2)throw new Error("实时数据格式不可用");var next=window.LiveConsumptionViewModel.normalizeViewModel(raw);if(next._errors.length)throw new Error(next._errors.join("；"));if(background&&dialog&&dialog.open)return;render(next,!initial);if(initial)showWindow();}catch(error){if(initial){render(unavailableModel());showWindow();}else if(!background)showToast("暂时无法获取实时数据");}finally{refreshInFlight=false;}}
  function showWindow(){if(api&&api.readyToShow)api.readyToShow();if(api&&api.setExpanded)api.setExpanded(true);}
  window.ClientRenderer={render:render,navigate:navigate,load:load,getModel:function(){return model;},showToast:showToast};
  load();
  window.setInterval(function(){load(true);},LIVE_REFRESH_INTERVAL_MS);
})();
