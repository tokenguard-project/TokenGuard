import fs from "node:fs";
import path from "node:path";

type DemoClock = () => Date;
type JsonObject = Record<string, any>;

const SCENARIOS = ["active", "recent", "empty", "unavailable", "unknown-cost", "long-list", "multiple-running", "execution"] as const;

function argumentValue(name: string): string | undefined {
  const prefix = `--${name}=`;
  return process.argv.find((argument) => argument.startsWith(prefix))?.slice(prefix.length);
}

function fixtureDirectory(): string {
  const candidates = [
    path.join(process.cwd(), "src", "float", "demo-data"),
    path.join(process.cwd(), "src", "app", "desktop", "src", "float", "demo-data"),
    path.join(__dirname, "..", "src", "float", "demo-data"),
  ];
  const found = candidates.find((candidate) => fs.existsSync(path.join(candidate, "live-consumption.active.json")));
  if (!found) throw new Error("找不到录制场景 JSON");
  return found;
}

function clone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

function readScenario(name: string): JsonObject {
  if (!SCENARIOS.includes(name as typeof SCENARIOS[number])) throw new Error(`未知录制场景: ${name}`);
  return JSON.parse(fs.readFileSync(path.join(fixtureDirectory(), `live-consumption.${name}.json`), "utf8"));
}

function readTimeline(name: string): JsonObject | null {
  const file = path.join(fixtureDirectory(), `recording-timeline.${name}.json`);
  return fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : null;
}

const TOKEN_COMPONENTS = ["input", "output", "cache_hit_input", "cache_hit_output"] as const;

function refreshTotal(usage: JsonObject): void {
  usage.total = TOKEN_COMPONENTS.reduce((total, key) => ({
    tokens: total.tokens + usage[key].tokens,
    cost_cny: total.cost_cny + usage[key].cost_cny,
  }), { tokens: 0, cost_cny: 0 });
}

function applyTimelineFrame(current: JsonObject, frame: JsonObject, observedAt: string, intervalMs: number): void {
  const sessions = new Map<string, JsonObject>(current.details.running_sessions.map((session: JsonObject) => [session.session_key, session]));
  for (const sample of frame.sessions) {
    const session = sessions.get(sample.session_key);
    if (!session) throw new Error(`录制时间序列引用了未知会话: ${sample.session_key}`);
    for (const key of TOKEN_COMPONENTS) {
      session.token_usage[key].tokens += sample.token_delta[key].tokens;
      session.token_usage[key].cost_cny += sample.token_delta[key].cost_cny;
    }
    refreshTotal(session.token_usage);
    session.system_resources = { ...sample.system_resources, observed_at: observedAt };
    session.observed_at = observedAt;
  }
  for (const key of TOKEN_COMPONENTS) {
    current.live.token_usage[key] = current.details.running_sessions.reduce((total: JsonObject, session: JsonObject) => ({
      tokens: total.tokens + session.token_usage[key].tokens,
      cost_cny: total.cost_cny + session.token_usage[key].cost_cny,
    }), { tokens: 0, cost_cny: 0 });
  }
  refreshTotal(current.live.token_usage);
  current.live.system_resources = { ...frame.system_resources, observed_at: observedAt };
  current.orb.total_tokens = current.live.token_usage.total.tokens;
  const intervalSeconds = intervalMs / 1000;
  const inputDelta = frame.sessions.reduce((total: number, sample: JsonObject) => total + sample.token_delta.input.tokens, 0);
  const outputDelta = frame.sessions.reduce((total: number, sample: JsonObject) => total + sample.token_delta.output.tokens, 0);
  current.orb.input_tokens_per_second = inputDelta / intervalSeconds;
  current.orb.output_tokens_per_second = outputDelta / intervalSeconds;
}

export function createRecordingDemoMode(clock: DemoClock = () => new Date()) {
  const requestedScenario = argumentValue("recording-scenario") || "active";
  let current = readScenario(requestedScenario);
  const timeline = readTimeline(requestedScenario);
  let frameIndex = 0;
  let previewKeys: string[] = [];

  function getDetail(): JsonObject {
    const observedAt = clock().toISOString();
    if (timeline?.frames?.length) {
      applyTimelineFrame(current, timeline.frames[frameIndex], observedAt, timeline.interval_ms);
      frameIndex = (frameIndex + 1) % timeline.frames.length;
    }
    current.observed_at = observedAt;
    return clone(current);
  }

  function getSummary(): JsonObject {
    return {
      mode: current.live.state === "active" ? "running" : current.live.state,
      title: current.details.running_sessions[0]?.display_title || "省资源球",
      finding_count: current.live.redundant_actions.length,
      updated_at: current.observed_at,
    };
  }

  function getPressure(): JsonObject {
    return {
      current_token_state: current.live.state,
      current_total_tokens: current.live.token_usage?.total.tokens ?? null,
      cpu_percent: current.live.system_resources?.cpu_percent ?? null,
      sampled_at: current.observed_at,
    };
  }

  function performAction(action: JsonObject): JsonObject {
    if (action.kind === "preview-current") {
      const requested = action.item_keys || action.finding_ids || [];
      previewKeys = current.live.redundant_actions.filter((item: JsonObject) => requested.includes(item.item_key)).map((item: JsonObject) => item.item_key);
      if (!previewKeys.length) return { ok: false, code: "EMPTY_SELECTION", error: "请选择可省冗余操作" };
      return { ok: true, kind: "preview", preview: { preview_id: `recording-${Date.now()}`, items: current.live.redundant_actions.filter((item: JsonObject) => previewKeys.includes(item.item_key)) } };
    }
    if (action.kind === "execute-current") {
      if (!previewKeys.length) return { ok: false, code: "PREVIEW_REQUIRED", error: "请先确认本次操作" };
      const selected = current.live.redundant_actions.filter((item: JsonObject) => previewKeys.includes(item.item_key));
      current.navigation.current_route = "execution";
      current.execution_flow = {
        state: "completed",
        items: selected.map((item: JsonObject) => ({ item_key: item.item_key, title: item.title, status: "succeeded", reduced_tokens: item.tokens, reduced_cost_cny: item.cost_cny, message: "已完成" })),
        result: {
          status: "success",
          success_count: selected.length,
          failure_count: 0,
          unconfirmed_count: 0,
          reduced_tokens: selected.reduce((total: number, item: JsonObject) => total + item.tokens, 0),
          reduced_cost_cny: selected.every((item: JsonObject) => item.cost_cny !== null) ? selected.reduce((total: number, item: JsonObject) => total + item.cost_cny, 0) : null,
        },
      };
      current.settings.injection_records.unshift({ timestamp: clock().toISOString(), title: "一键省 Token", result: `已完成 ${selected.length} 项` });
      const executionResult = current.execution_flow.result;
      if (current.live.cumulative_cleanup) {
        current.live.cumulative_cleanup.confirmed_reduced_tokens += executionResult.reduced_tokens;
        current.live.cumulative_cleanup.confirmed_cleanup_count += executionResult.success_count;
        if (typeof current.live.cumulative_cleanup.estimated_saved_cny === "number" && executionResult.reduced_cost_cny !== null) {
          current.live.cumulative_cleanup.estimated_saved_cny += executionResult.reduced_cost_cny;
        }
      }
      const succeededKeys = new Set(selected.map((item: JsonObject) => item.item_key));
      current.live.redundant_actions = current.live.redundant_actions.filter((item: JsonObject) => !succeededKeys.has(item.item_key));
      current.details.running_sessions.forEach((session: JsonObject) => {
        session.redundant_actions = session.redundant_actions.filter((item: JsonObject) => !succeededKeys.has(item.item_key));
      });
      const remainingSelected = current.live.redundant_actions.filter((item: JsonObject) => item.selected);
      const selectedCosts = remainingSelected.map((item: JsonObject) => item.cost_cny);
      current.live.selection = {
        selected_count: remainingSelected.length,
        selected_tokens: remainingSelected.reduce((total: number, item: JsonObject) => total + item.tokens, 0),
        selected_cost_cny: selectedCosts.every((cost: number | null) => cost !== null)
          ? selectedCosts.reduce((total: number, cost: number) => total + cost, 0)
          : null,
        cost_complete: selectedCosts.every((cost: number | null) => cost !== null),
      };
      previewKeys = [];
      return { ok: true, kind: "execution", execution_flow: clone(current.execution_flow), settings: clone(current.settings) };
    }
    return { ok: false, code: "UNSUPPORTED_ACTION", error: "展示模式不支持此操作" };
  }

  return { getDetail, getSummary, getPressure, performAction };
}
