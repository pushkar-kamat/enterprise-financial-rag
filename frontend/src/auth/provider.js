import * as cloud from "./cognito";

export const LOCAL_MODE = import.meta.env.VITE_NORTHSTAR_FULL_LOCAL === "1";
const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const KEY = "northstar_local_session_v1";

function session() {
  try {
    const value = JSON.parse(sessionStorage.getItem(KEY) || "null");
    return value && value.expires > Date.now() ? value : null;
  } catch {
    return null;
  }
}

async function request(path, body) {
  const response = await fetch(`${API_URL}/api/local-auth/${path}`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Authentication failed.");
  return result;
}

export async function signUp(args) {
  return LOCAL_MODE ? request("signup", args) : cloud.signUp(args);
}
export async function confirmSignUp(args) {
  if (LOCAL_MODE) throw new Error("Local accounts do not require email confirmation.");
  return cloud.confirmSignUp(args);
}
export async function signIn(args) {
  if (!LOCAL_MODE) return cloud.signIn(args);
  const result = await request("login", args);
  sessionStorage.setItem(KEY, JSON.stringify({ ...result, expires: Date.now() + 8 * 60 * 60 * 1000 }));
  localStorage.setItem("northstar_user_email", result.email);
  return result;
}
export function getCurrentUser() {
  if (!LOCAL_MODE) return cloud.getCurrentUser();
  const value = session();
  return value ? { email: value.email } : null;
}
export async function getAccessToken() {
  return LOCAL_MODE ? session()?.access_token || null : cloud.getAccessToken();
}
export async function getCurrentUserEmail() {
  return LOCAL_MODE ? session()?.email || null : cloud.getCurrentUserEmail();
}
export function signOut() {
  if (!LOCAL_MODE) return cloud.signOut();
  sessionStorage.removeItem(KEY);
  localStorage.removeItem("northstar_user_email");
  window.location.reload();
}
