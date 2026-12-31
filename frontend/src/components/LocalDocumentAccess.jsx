import { useState } from "react";
import { getAccessToken } from "../auth/provider";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

async function call(path, method = "GET") {
  const token = await getAccessToken();
  if (!token) throw new Error("Sign in again.");
  const response = await fetch(`${API}${path}`, {
    method, headers: { Authorization: `Bearer ${token}` },
  });
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Request failed.");
  return result;
}

export default function LocalDocumentAccess({ documentId }) {
  const [opened, setOpened] = useState(false);
  const [users, setUsers] = useState([]);
  const [grants, setGrants] = useState([]);
  const [selected, setSelected] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const path = `/api/admin/document-access/${documentId}`;
  async function reload() {
    const [u, g] = await Promise.all([call("/api/admin/users"), call(path)]);
    setUsers(u.users);
    setGrants(g.user_ids);
  }
  async function toggle() {
    if (opened) { setOpened(false); return; }
    setOpened(true); setBusy(true); setError("");
    try { await reload(); }
    catch (err) { setError(err.message); }
    finally { setBusy(false); }
  }
  async function change(method) {
    if (!selected || busy) return;
    setBusy(true); setError("");
    try { await call(`${path}/users/${selected}`, method); await reload(); }
    catch (err) { setError(err.message); }
    finally { setBusy(false); }
  }
  return (
    <div style={{ marginTop: 8, maxWidth: "100%" }}>
      <button type="button" className="admin-refresh-button" onClick={toggle} disabled={busy}
        aria-expanded={opened}>{opened ? "Close access" : "Manage access"}</button>
      {opened && <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 6 }}>
        <select aria-label="User access" value={selected} onChange={(e) => setSelected(e.target.value)}
          disabled={busy} style={{ maxWidth: "100%", padding: 6 }}>
          <option value="">Select user</option>
          {users.map((u) => <option key={u.id} value={u.id}>
            {u.email} ({grants.includes(u.id) ? "granted" : "denied"})
          </option>)}
        </select>
        <button className="admin-refresh-button" disabled={busy || !selected}
          onClick={() => change("POST")}>Grant</button>
        <button className="admin-refresh-button" disabled={busy || !selected}
          onClick={() => change("DELETE")}>Revoke</button>
        {error && <span role="alert">{error}</span>}
      </div>}
    </div>
  );
}
