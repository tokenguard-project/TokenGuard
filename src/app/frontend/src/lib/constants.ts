export const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000";

export const REFRESH_INTERVAL_MS = 5 * 60 * 1000; // 5 min for historical data
export const CURRENT_SESSION_REFRESH_MS = 15 * 1000; // 15s for current session
