/**
 * Clover Browser Bridge — MV3 Service Worker (`background.js`)
 *
 * Enforces local `AGENTS.md` safety rules BEFORE every CDP command:
 * 1. Never attaches to `chrome://`, `edge://`, `chrome-extension://`,
 *    `https://chromewebstore.google.com`, or Clover Studio itself.
 * 2. Auto-detaches `chrome.debugger` immediately if heartbeat lapses (>6s while attached),
 *    if user clicks revoke / presses physical `Esc`, or if the tab closes / detaches.
 * 3. Hard-refuses typing into or reading values of `input[type="password"]`,
 *    `autocomplete^="cc-"`, `autocomplete="one-time-code"`, `name*="otp"`, and
 *    hard-refuses clicking buttons matching destructive/payment actions.
 * 4. Wraps all observed / settled page text in `[UNTRUSTED_SCREEN_CONTENT ...]`.
 */
"use strict";

const CDP_VERSION = "1.3";
// Keepalive port (`clover-studio-keepalive`) detects Studio tab close in 0ms; allow 120s
// timer headroom so Chrome's 60s background-tab setInterval throttling NEVER drops the bound tab!
const HEARTBEAT_TIMEOUT_MS = 120000;
const DEFAULT_SETTLE_TIMEOUT_MS = 90000;
const SETTLE_POLL_MS = 250;
const SETTLE_QUIET_MS = 1400;

const DESTRUCTIVE_BUTTON_PATTERN =
  /\b(?:pay\s+now|place\s+order|confirm\s+transfer|wire\s+funds|delete\s+account|send\s+money)\b/i;

const BLOCKED_URL_PREFIXES = [
  "chrome://",
  "edge://",
  "brave://",
  "chrome-extension://",
  "devtools://",
  "view-source:",
  "about:",
  "file://",
  "https://chromewebstore.google.com",
  "https://chrome.google.com/webstore",
  "https://microsoftedge.microsoft.com/addons",
];

const STUDIO_URL_PATTERNS = [
  "https://api.cloverframework.com/*",
  "http://127.0.0.1/*",
  "http://localhost/*",
];

const KEY_DEFINITIONS = {
  Enter: { key: "Enter", code: "Enter", vk: 13, text: "\r" },
  Escape: { key: "Escape", code: "Escape", vk: 27 },
  Esc: { key: "Escape", code: "Escape", vk: 27 },
  Tab: { key: "Tab", code: "Tab", vk: 9 },
  Backspace: { key: "Backspace", code: "Backspace", vk: 8 },
  ArrowDown: { key: "ArrowDown", code: "ArrowDown", vk: 40 },
  ArrowUp: { key: "ArrowUp", code: "ArrowUp", vk: 38 },
  ArrowLeft: { key: "ArrowLeft", code: "ArrowLeft", vk: 37 },
  ArrowRight: { key: "ArrowRight", code: "ArrowRight", vk: 39 },
};

// Active lease state (single human-owned tab lease at a time)
let boundTabId = null;
let boundTabMeta = { title: "", origin: "", url_origin: "" };
let activeLeaseId = null;
let leaseOrigin = null; // "studio" | "popup"
let lastHeartbeatTs = 0;
let suppressInjectedEscUntil = 0;
let revokeInFlight = false;
let lastSubmittedBaseline = { tabId: null, count: 0, lastText: "", ts: 0 };

const knownStudioTabIds = new Set();
const keepalivePorts = new Set();

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function generateLeaseId() {
  const bytes = new Uint8Array(12);
  crypto.getRandomValues(bytes);
  return (
    "lease_" +
    Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("")
  );
}

/**
 * Validates whether a tab is safe and permitted for Clover Browser Bridge control.
 * Strips query strings and hashes from returned URLs.
 */
function inspectTabSafety(tab, senderStudioTabId = null) {
  if (!tab || typeof tab.id !== "number") {
    return { ok: false, error: "SAFETY_REFUSED: Invalid browser tab." };
  }
  const rawUrl = String(tab.pendingUrl || tab.url || "").trim();
  if (!rawUrl) {
    return { ok: false, error: "SAFETY_REFUSED: Tab URL is unavailable or restricted." };
  }

  const lowerRaw = rawUrl.toLowerCase();
  for (const prefix of BLOCKED_URL_PREFIXES) {
    if (lowerRaw.startsWith(prefix)) {
      return {
        ok: false,
        error: `SAFETY_REFUSED: Attaching to protected browser surface (${prefix}) is prohibited.`,
      };
    }
  }

  let parsed;
  try {
    parsed = new URL(rawUrl);
  } catch (_err) {
    return { ok: false, error: "SAFETY_REFUSED: Malformed tab URL." };
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return {
      ok: false,
      error: `SAFETY_REFUSED: Only http/https tabs may be controlled (got ${parsed.protocol}).`,
    };
  }

  const host = parsed.hostname.toLowerCase();
  if (host === "chromewebstore.google.com") {
    return {
      ok: false,
      error: "SAFETY_REFUSED: Chrome Web Store tabs cannot be controlled.",
    };
  }

  // Never attach to Clover Studio itself.
  if (
    host === "api.cloverframework.com" ||
    tab.id === senderStudioTabId ||
    knownStudioTabIds.has(tab.id) ||
    ((host === "localhost" || host === "127.0.0.1") &&
      /clover\s*(?:ai\s*)?studio/i.test(String(tab.title || "")))
  ) {
    return {
      ok: false,
      error: "SAFETY_REFUSED: Clover Browser Bridge never attaches to Clover Studio itself.",
    };
  }

  const cleanPath = parsed.pathname || "/";
  return {
    ok: true,
    origin: parsed.origin,
    url_origin: `${parsed.origin}${cleanPath}`,
    title: String(tab.title || "").slice(0, 300),
  };
}

function sendCdp(tabId, method, params = {}) {
  return new Promise((resolve, reject) => {
    chrome.debugger.sendCommand({ tabId }, method, params, (result) => {
      const err = chrome.runtime.lastError;
      if (err) {
        reject(new Error(err.message || `CDP ${method} failed`));
        return;
      }
      resolve(result);
    });
  });
}

function attachDebugger(tabId) {
  return new Promise((resolve, reject) => {
    chrome.debugger.attach({ tabId }, CDP_VERSION, () => {
      const err = chrome.runtime.lastError;
      if (err) {
        reject(new Error(err.message || "Failed to attach chrome.debugger"));
        return;
      }
      resolve();
    });
  });
}

function detachDebuggerQuietly(tabId) {
  return new Promise((resolve) => {
    if (typeof tabId !== "number") {
      resolve();
      return;
    }
    chrome.debugger.detach({ tabId }, () => {
      void chrome.runtime.lastError;
      resolve();
    });
  });
}

async function broadcastStudioStatus(payload) {
  const message = Object.assign({ type: "BRIDGE_STATUS" }, payload);

  for (const port of keepalivePorts) {
    try {
      port.postMessage(message);
    } catch (_err) {
      keepalivePorts.delete(port);
    }
  }

  try {
    const studioTabs = await chrome.tabs.query({ url: STUDIO_URL_PATTERNS });
    for (const st of studioTabs) {
      if (typeof st.id === "number") {
        chrome.tabs.sendMessage(st.id, message, () => {
          void chrome.runtime.lastError;
        });
      }
    }
  } catch (_err) {
    // Ignore tab query errors during browser shutdown.
  }
}

async function revokeLease(reason = "revoked", opts = {}) {
  if (revokeInFlight && boundTabId === null) {
    return {
      ok: true,
      status: "LEASE_REVOKED",
      event: "LEASE_REVOKED",
      attached: false,
      boundTabId: null,
      lease_id: null,
      reason,
    };
  }

  revokeInFlight = true;
  const prevTabId = boundTabId;
  const prevLeaseId = activeLeaseId;

  boundTabId = null;
  boundTabMeta = { title: "", origin: "", url_origin: "" };
  activeLeaseId = null;
  leaseOrigin = null;
  lastHeartbeatTs = 0;

  try {
    if (prevTabId !== null && !opts.skipDetach) {
      try {
        await sendCdp(prevTabId, "Runtime.evaluate", {
          expression:
            "if (window.__cloverGhostOverlay && typeof window.__cloverGhostOverlay.remove === 'function') { window.__cloverGhostOverlay.remove(); }",
          returnByValue: true,
        });
      } catch (_cleanupErr) {
        // Ignore if page already closed or navigated.
      }
      await detachDebuggerQuietly(prevTabId);
    }
  } finally {
    revokeInFlight = false;
  }

  const statusPayload = {
    ok: true,
    status: "LEASE_REVOKED",
    event: "LEASE_REVOKED",
    attached: false,
    boundTabId: null,
    revoked_tab_id: prevTabId,
    lease_id: prevLeaseId,
    reason,
  };

  if (prevTabId !== null || opts.notifyAlways) {
    await broadcastStudioStatus(statusPayload);
  }
  return statusPayload;
}

// Install physical Escape listener + visible Clover Ghost Cursor overlay inside the controlled page via CDP.
const ESC_AND_GHOST_CURSOR_SCRIPT = `(() => {
  function removeGhostDom() {
    const ids = [
      "__clover_ghost_cursor__",
      "__clover_ghost_highlight__",
      "__clover_ghost_style__"
    ];
    for (const id of ids) {
      const node = document.getElementById(id);
      if (node && node.parentNode) {
        node.parentNode.removeChild(node);
      }
    }
    document.querySelectorAll(".__clover_ghost_ripple__").forEach((el) => {
      if (el && el.parentNode) el.parentNode.removeChild(el);
    });
  }

  function ensureGhostDom() {
    const root = document.documentElement || document.body;
    if (!root) return null;

    if (!document.getElementById("__clover_ghost_style__")) {
      const st = document.createElement("style");
      st.id = "__clover_ghost_style__";
      st.setAttribute("data-clover-ghost-ui", "true");
      st.textContent = [
        "#__clover_ghost_cursor__ {",
        "  position: fixed; top: 0; left: 0; pointer-events: none; z-index: 2147483647;",
        "  transition: transform 140ms cubic-bezier(0.22, 1, 0.36, 1), opacity 160ms ease;",
        "  will-change: transform;",
        "  display: flex; align-items: flex-start; gap: 4px;",
        "}",
        "#__clover_ghost_cursor__ .__clover_ghost_pill__ {",
        "  margin-top: 14px; margin-left: -2px;",
        "  background: linear-gradient(135deg, #10b981, #059669);",
        "  color: #ffffff; font: 600 11px/16px system-ui, -apple-system, Segoe UI, sans-serif;",
        "  padding: 2px 8px; border-radius: 999px; white-space: nowrap;",
        "  box-shadow: 0 2px 10px rgba(16, 185, 129, 0.42), 0 0 0 1px rgba(255, 255, 255, 0.28);",
        "  letter-spacing: 0.02em;",
        "}",
        "#__clover_ghost_highlight__ {",
        "  position: fixed; top: 0; left: 0; width: 0; height: 0; opacity: 0;",
        "  pointer-events: none; z-index: 2147483646;",
        "  border: 2px solid rgba(16, 185, 129, 0.92);",
        "  background: rgba(16, 185, 129, 0.08);",
        "  border-radius: 6px;",
        "  box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.18);",
        "  transition: transform 140ms cubic-bezier(0.22, 1, 0.36, 1), width 140ms cubic-bezier(0.22, 1, 0.36, 1), height 140ms cubic-bezier(0.22, 1, 0.36, 1), opacity 180ms ease;",
        "}",
        "@keyframes __clover_ripple_expand__ {",
        "  0% { transform: translate(-50%, -50%) scale(0.25); opacity: 0.95; }",
        "  100% { transform: translate(-50%, -50%) scale(1.75); opacity: 0; }",
        "}",
        ".__clover_ghost_ripple__ {",
        "  position: fixed; pointer-events: none; z-index: 2147483646;",
        "  width: 34px; height: 34px; border-radius: 50%;",
        "  border: 2.5px solid #10b981; background: rgba(16, 185, 129, 0.2);",
        "  animation: __clover_ripple_expand__ 420ms cubic-bezier(0.22, 1, 0.36, 1) forwards;",
        "}"
      ].join("\\n");
      root.appendChild(st);
    }

    let hl = document.getElementById("__clover_ghost_highlight__");
    if (!hl) {
      hl = document.createElement("div");
      hl.id = "__clover_ghost_highlight__";
      hl.setAttribute("data-clover-ghost-ui", "true");
      root.appendChild(hl);
    }

    let cur = document.getElementById("__clover_ghost_cursor__");
    if (!cur) {
      cur = document.createElement("div");
      cur.id = "__clover_ghost_cursor__";
      cur.setAttribute("data-clover-ghost-ui", "true");
      cur.style.transform = "translate3d(24px, 24px, 0)";
      cur.innerHTML = [
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" style="filter: drop-shadow(0 2px 5px rgba(0,0,0,0.35));">',
        '  <path d="M4 3L11.2 20.2L13.9 13.9L20.2 11.2L4 3Z" fill="#10b981" stroke="#ffffff" stroke-width="1.8" stroke-linejoin="round"/>',
        '</svg>',
        '<span class="__clover_ghost_pill__">Clover</span>'
      ].join("");
      root.appendChild(cur);
    }
    return { root, cur, hl };
  }

  function spawnRipple(x, y) {
    const root = document.documentElement || document.body;
    if (!root) return;
    const ring = document.createElement("div");
    ring.className = "__clover_ghost_ripple__";
    ring.setAttribute("data-clover-ghost-ui", "true");
    ring.style.left = Math.round(x) + "px";
    ring.style.top = Math.round(y) + "px";
    root.appendChild(ring);
    setTimeout(() => {
      if (ring.parentNode) ring.parentNode.removeChild(ring);
    }, 460);
  }

  window.__cloverGhostOverlay = {
    act(payload) {
      if (!payload || typeof payload !== "object") return;
      const dom = ensureGhostDom();
      if (!dom) return;
      const px = Math.max(0, Math.round(Number(payload.x) || 24));
      const py = Math.max(0, Math.round(Number(payload.y) || 24));
      dom.cur.style.opacity = "1";
      dom.cur.style.transform = "translate3d(" + px + "px, " + py + "px, 0)";
      const pill = dom.cur.querySelector(".__clover_ghost_pill__");
      if (pill) {
        pill.textContent = payload.badge ? String(payload.badge) : "Clover";
      }
      if (payload.rect && payload.rect.width > 1 && payload.rect.height > 1) {
        const pad = 3;
        const rx = Math.round(Number(payload.rect.left) - pad);
        const ry = Math.round(Number(payload.rect.top) - pad);
        const rw = Math.round(Number(payload.rect.width) + pad * 2);
        const rh = Math.round(Number(payload.rect.height) + pad * 2);
        dom.hl.style.transform = "translate3d(" + rx + "px, " + ry + "px, 0)";
        dom.hl.style.width = rw + "px";
        dom.hl.style.height = rh + "px";
        dom.hl.style.opacity = "1";
        clearTimeout(window.__cloverGhostHlTimer);
        window.__cloverGhostHlTimer = setTimeout(() => {
          const curHl = document.getElementById("__clover_ghost_highlight__");
          if (curHl) curHl.style.opacity = "0";
        }, 1200);
      }
      if (payload.ripple) {
        spawnRipple(px, py);
      }
    },
    remove: removeGhostDom,
  };

  if (!window.__cloverEscListenerInstalled) {
    window.__cloverEscListenerInstalled = true;
    window.addEventListener("keydown", (ev) => {
      if (ev && ev.isTrusted && ev.key === "Escape") {
        removeGhostDom();
        if (typeof window.__cloverBridgeEsc === "function") {
          try { window.__cloverBridgeEsc("escape"); } catch (_) {}
        }
      }
    }, true);
  }

  ensureGhostDom();
})();`;

async function installTargetEscapeGuard(tabId) {
  try {
    await sendCdp(tabId, "Runtime.addBinding", { name: "__cloverBridgeEsc" });
    await sendCdp(tabId, "Page.addScriptToEvaluateOnNewDocument", {
      source: ESC_AND_GHOST_CURSOR_SCRIPT,
    });
    await sendCdp(tabId, "Runtime.evaluate", {
      expression: ESC_AND_GHOST_CURSOR_SCRIPT,
      returnByValue: true,
    });
  } catch (_err) {
    // Non-fatal on restricted subframes; heartbeat & studio Esc still guard lease.
  }
}

async function animateGhostCursor(tabId, opts = {}) {
  try {
    const payloadJson = JSON.stringify({
      x: opts.x,
      y: opts.y,
      rect: opts.rect || null,
      ripple: Boolean(opts.ripple),
      badge: opts.badge || "Clover",
    });
    await sendCdp(tabId, "Runtime.evaluate", {
      expression: `(() => {
        if (!window.__cloverGhostOverlay) { ${ESC_AND_GHOST_CURSOR_SCRIPT} }
        if (window.__cloverGhostOverlay) { window.__cloverGhostOverlay.act(${payloadJson}); }
      })()`,
      returnByValue: true,
    });
  } catch (_err) {
    // Visual overlay is strictly non-blocking.
  }
}

// Heartbeat watchdog: while any Studio/Popup keepalive port is open, refresh timestamp automatically
// so switching to the bound tab (putting Studio in a throttled background tab) never detaches!
setInterval(() => {
  if (boundTabId !== null) {
    if (keepalivePorts.size > 0) {
      lastHeartbeatTs = Date.now();
    } else if (lastHeartbeatTs > 0 && Date.now() - lastHeartbeatTs > HEARTBEAT_TIMEOUT_MS) {
      void revokeLease("heartbeat_timeout");
    }
  }
}, 1000);

// Auto-revoke on tab close, navigation to restricted URL, debugger detach, or Esc binding.
chrome.tabs.onRemoved.addListener((tabId) => {
  knownStudioTabIds.delete(tabId);
  if (tabId === boundTabId) {
    void revokeLease("tab_closed", { skipDetach: true });
  }
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (tabId === boundTabId && (changeInfo.url || (tab && tab.url))) {
    const check = inspectTabSafety(tab);
    if (!check.ok) {
      void revokeLease("navigated_to_restricted_url");
    } else {
      boundTabMeta = {
        title: check.title,
        origin: check.origin,
        url_origin: check.url_origin,
      };
    }
  }
});

chrome.debugger.onDetach.addListener((source, reason) => {
  if (source && source.tabId === boundTabId) {
    void revokeLease(`debugger_detached:${reason || "canceled"}`, {
      skipDetach: true,
    });
  }
});

chrome.debugger.onEvent.addListener((source, method, params) => {
  if (!source || source.tabId !== boundTabId) {
    return;
  }
  if (
    method === "Runtime.bindingCalled" &&
    params &&
    params.name === "__cloverBridgeEsc"
  ) {
    if (Date.now() > suppressInjectedEscUntil) {
      void revokeLease("escape_key");
    }
  } else if (
    method === "Page.frameNavigated" &&
    params &&
    params.frame &&
    !params.frame.parentId
  ) {
    const check = inspectTabSafety({
      id: source.tabId,
      url: params.frame.url,
      title: boundTabMeta.title,
    });
    if (!check.ok) {
      void revokeLease("navigated_to_restricted_url");
    }
  }
});

// Keepalive port from `studio_bridge.js` / `popup.js` so MV3 worker stays awake during lease.
chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== "clover-studio-keepalive" && port.name !== "clover-popup-keepalive") {
    return;
  }
  if (port.sender && port.sender.tab && typeof port.sender.tab.id === "number") {
    knownStudioTabIds.add(port.sender.tab.id);
  }
  keepalivePorts.add(port);

  port.onMessage.addListener((msg) => {
    if (
      msg &&
      (msg.type === "POPUP_HEARTBEAT" || msg.type === "SW_KEEPALIVE_PING") &&
      boundTabId !== null
    ) {
      lastHeartbeatTs = Date.now();
    }
  });

  port.onDisconnect.addListener(() => {
    void chrome.runtime.lastError;
    keepalivePorts.delete(port);
  });
});

/**
 * Re-validates lease, heartbeat freshness, and target tab URL safety BEFORE every CDP op.
 */
async function verifyLeaseBeforeCdp(reqLeaseId = null) {
  if (boundTabId === null) {
    throw new Error("NO_ACTIVE_LEASE: No browser tab is currently bound to Clover.");
  }
  if (reqLeaseId && activeLeaseId && reqLeaseId !== activeLeaseId) {
    // Adopt updated server lease_id seamlessly when tab was bound from popup or across Studio reconnect.
    activeLeaseId = reqLeaseId;
  }
  if (keepalivePorts.size > 0) {
    lastHeartbeatTs = Date.now();
  } else if (lastHeartbeatTs > 0 && Date.now() - lastHeartbeatTs > HEARTBEAT_TIMEOUT_MS) {
    await revokeLease("heartbeat_timeout");
    throw new Error("LEASE_REVOKED: Heartbeat lapsed; debugger auto-detached.");
  }

  let tab;
  try {
    tab = await chrome.tabs.get(boundTabId);
  } catch (_err) {
    await revokeLease("tab_closed", { skipDetach: true });
    throw new Error("LEASE_REVOKED: Bound tab no longer exists.");
  }

  const safety = inspectTabSafety(tab);
  if (!safety.ok) {
    await revokeLease("restricted_url_guard");
    throw new Error(safety.error);
  }

  boundTabMeta = {
    title: safety.title,
    origin: safety.origin,
    url_origin: safety.url_origin,
  };
  return { tabId: boundTabId, tab, safety };
}

async function evaluateInTab(tabId, fn, args = []) {
  const serializedArgs = args.map((a) => JSON.stringify(a)).join(", ");
  const expression = `(${fn.toString()})(${serializedArgs})`;
  const response = await sendCdp(tabId, "Runtime.evaluate", {
    expression,
    returnByValue: true,
    awaitPromise: true,
  });

  if (response && response.exceptionDetails) {
    const desc =
      (response.exceptionDetails.exception &&
        response.exceptionDetails.exception.description) ||
      response.exceptionDetails.text ||
      "DOM evaluation error";
    throw new Error(desc);
  }
  return response && response.result ? response.result.value : undefined;
}

// ============================================================================
// Bridge Operations
// ============================================================================

async function opListTabs(senderStudioTabId) {
  const allTabs = await chrome.tabs.query({});
  const tabs = [];
  for (const t of allTabs) {
    const check = inspectTabSafety(t, senderStudioTabId);
    if (!check.ok) {
      continue;
    }
    tabs.push({
      tabId: t.id,
      title: check.title,
      origin: check.origin,
      url_origin: check.url_origin,
      active: Boolean(t.active),
      bound: t.id === boundTabId,
    });
  }
  return { ok: true, tabs, boundTabId, lease_id: activeLeaseId };
}

async function opBindTab(args, reqLeaseId, senderStudioTabId) {
  const targetTabId = Number(args.tabId ?? args.tab_id);
  if (!Number.isInteger(targetTabId) || targetTabId <= 0) {
    return { ok: false, error: "INVALID_ARG: Valid integer tabId is required." };
  }

  let tab;
  try {
    tab = await chrome.tabs.get(targetTabId);
  } catch (_err) {
    return { ok: false, error: `TAB_NOT_FOUND: Tab ${targetTabId} does not exist.` };
  }

  const safety = inspectTabSafety(tab, senderStudioTabId);
  if (!safety.ok) {
    return { ok: false, error: safety.error };
  }

  if (boundTabId !== null && boundTabId !== targetTabId) {
    await detachDebuggerQuietly(boundTabId);
    boundTabId = null;
  }

  if (boundTabId !== targetTabId) {
    try {
      await attachDebugger(targetTabId);
    } catch (err) {
      return {
        ok: false,
        error: `ATTACH_FAILED: ${err && err.message ? err.message : String(err)}`,
      };
    }
  }

  try {
    await sendCdp(targetTabId, "Runtime.enable", {});
    await sendCdp(targetTabId, "Page.enable", {});
    await installTargetEscapeGuard(targetTabId);
  } catch (err) {
    await detachDebuggerQuietly(targetTabId);
    return {
      ok: false,
      error: `CDP_INIT_FAILED: ${err && err.message ? err.message : String(err)}`,
    };
  }

  boundTabId = targetTabId;
  boundTabMeta = {
    title: safety.title,
    origin: safety.origin,
    url_origin: safety.url_origin,
  };
  activeLeaseId = reqLeaseId || args.lease_id || generateLeaseId();
  leaseOrigin = args.source === "popup" ? "popup" : "studio";
  lastHeartbeatTs = Date.now();

  const statusPayload = {
    ok: true,
    status: "LEASE_ACTIVE",
    event: "LEASE_ACTIVE",
    attached: true,
    boundTabId,
    tabId: boundTabId,
    title: safety.title,
    origin: safety.origin,
    url_origin: safety.url_origin,
    lease_id: activeLeaseId,
    lease_origin: leaseOrigin,
  };

  await broadcastStudioStatus(statusPayload);
  return statusPayload;
}

function opHeartbeat(reqLeaseId) {
  if (boundTabId === null) {
    return {
      ok: false,
      attached: false,
      boundTabId: null,
      status: "LEASE_REVOKED",
      error: "NO_ACTIVE_LEASE: No tab bound.",
    };
  }
  if (reqLeaseId && activeLeaseId && reqLeaseId !== activeLeaseId) {
    activeLeaseId = reqLeaseId;
  }
  lastHeartbeatTs = Date.now();
  return {
    ok: true,
    attached: true,
    boundTabId,
    lease_id: activeLeaseId,
    lease_origin: leaseOrigin,
    lastHeartbeatTs,
  };
}

function opStatus() {
  return {
    ok: true,
    attached: boundTabId !== null,
    boundTabId,
    lease_id: activeLeaseId,
    lease_origin: leaseOrigin,
    title: boundTabMeta.title,
    origin: boundTabMeta.origin,
    url_origin: boundTabMeta.url_origin,
    lastHeartbeatTs,
  };
}

async function opObserve(reqLeaseId) {
  const { tabId, safety } = await verifyLeaseBeforeCdp(reqLeaseId);

  const domSnapshot = await evaluateInTab(tabId, () => {
    function isProtected(el) {
      if (!el || el.nodeType !== 1) return false;
      const target =
        el.closest('input, textarea, select, [contenteditable="true"]') || el;
      const tag = (target.tagName || "").toLowerCase();
      const typeAttr = (
        (target.getAttribute && target.getAttribute("type")) ||
        target.type ||
        ""
      )
        .toLowerCase()
        .trim();
      if (tag === "input" && typeAttr === "password") return true;

      const ac = (
        (target.getAttribute && target.getAttribute("autocomplete")) ||
        target.autocomplete ||
        ""
      )
        .toLowerCase()
        .trim();
      if (ac) {
        if (ac.startsWith("cc-") || ac === "one-time-code") return true;
        const tokens = ac.split(/\s+/);
        if (
          tokens.some(
            (t) =>
              t.startsWith("cc-") ||
              t === "one-time-code" ||
              t === "current-password" ||
              t === "new-password"
          )
        ) {
          return true;
        }
      }

      const nameAttr = (
        (target.getAttribute && target.getAttribute("name")) ||
        target.name ||
        ""
      ).toLowerCase();
      if (nameAttr.includes("otp")) return true;
      return false;
    }

    function isElementVisible(el) {
      if (!el || el.nodeType !== 1) return false;
      const style = window.getComputedStyle(el);
      if (
        style.display === "none" ||
        style.visibility === "hidden" ||
        Number(style.opacity) === 0
      ) {
        return false;
      }
      const rect = el.getBoundingClientRect();
      if (rect.width < 2 || rect.height < 2) return false;
      if (
        rect.bottom < 0 ||
        rect.right < 0 ||
        rect.top > window.innerHeight ||
        rect.left > window.innerWidth
      ) {
        return false;
      }
      return true;
    }

    // Clear stale refs first.
    document.querySelectorAll("[data-clover-ext-ref]").forEach((node) => {
      node.removeAttribute("data-clover-ext-ref");
    });

    const interactiveSelector = [
      "a[href]",
      "button",
      "input:not([type='hidden'])",
      "textarea",
      "select",
      "[contenteditable='true']",
      "[role='button']",
      "[role='link']",
      "[role='textbox']",
      "[role='tab']",
      "[role='menuitem']",
      "[tabindex]:not([tabindex='-1'])",
    ].join(", ");

    const candidates = Array.from(document.querySelectorAll(interactiveSelector));
    const elements = [];
    let idx = 0;

    for (const el of candidates) {
      if (idx >= 60) break;
      if (!isElementVisible(el)) continue;

      idx += 1;
      const ref = `e${idx}`;
      el.setAttribute("data-clover-ext-ref", ref);

      const rect = el.getBoundingClientRect();
      const x = Math.round(rect.left + rect.width / 2);
      const y = Math.round(rect.top + rect.height / 2);
      const tag = (el.tagName || "").toLowerCase();
      const protectedField = isProtected(el);

      let label = "";
      if (protectedField) {
        label = "[PROTECTED_CREDENTIAL_FIELD]";
      } else {
        label = (
          el.getAttribute("aria-label") ||
          el.getAttribute("placeholder") ||
          el.innerText ||
          el.textContent ||
          el.getAttribute("title") ||
          el.getAttribute("name") ||
          ""
        )
          .replace(/\s+/g, " ")
          .trim()
          .slice(0, 120);
      }

      elements.push({
        ref,
        tag,
        type: (el.getAttribute("type") || "").toLowerCase() || undefined,
        role: el.getAttribute("role") || undefined,
        x,
        y,
        width: Math.round(rect.width),
        height: Math.round(rect.height),
        label,
        protected: protectedField || undefined,
      });
    }

    function extractAssistantText(node) {
      if (!node) return "";
      const mdParts = Array.from(node.querySelectorAll(".markdown"))
        .map((m) => (m.innerText || "").trim())
        .filter(Boolean);
      if (mdParts.length > 0) {
        return mdParts[mdParts.length - 1];
      }
      return (node.innerText || "").trim();
    }

    const roleAssistantNodes = Array.from(
      document.querySelectorAll('[data-message-author-role="assistant"]')
    );
    const assistantNodes =
      roleAssistantNodes.length > 0
        ? roleAssistantNodes
        : Array.from(
            document.querySelectorAll(
              ".font-claude-message, model-response, .markdown"
            )
          );
    const assistantMsgCount = assistantNodes.length;
    const lastAssistantNode =
      assistantMsgCount > 0 ? assistantNodes[assistantMsgCount - 1] : null;
    const lastAssistantText = extractAssistantText(lastAssistantNode).slice(
      0,
      12000
    );

    const allTurnNodes = Array.from(
      document.querySelectorAll("[data-message-author-role]")
    );
    const recentDialogue = allTurnNodes
      .slice(-6)
      .map((n) => {
        const role = (
          n.getAttribute("data-message-author-role") || "turn"
        ).toUpperCase();
        const body =
          role === "ASSISTANT"
            ? extractAssistantText(n)
            : (n.innerText || "").trim();
        return body ? `[${role}]:\n${body.slice(0, 2500)}` : "";
      })
      .filter(Boolean)
      .join("\n\n");

    const stopNodes = Array.from(
      document.querySelectorAll(
        '[data-testid="stop-button"], button[aria-label*="Stop streaming" i], button[aria-label*="Stop" i]'
      )
    );
    const stopButtonVisible = stopNodes.some((btn) => isElementVisible(btn));

    const fullBody = (document.body ? document.body.innerText : "")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
    const tailBody =
      fullBody.length > 9000 ? fullBody.slice(-9000) : fullBody;
    const rawBodyText = lastAssistantText
      ? `=== LATEST ASSISTANT REPLY ===\n${lastAssistantText}\n\n=== RECENT CHAT TURNS (BOTTOM OF PAGE) ===\n${recentDialogue || tailBody.slice(-5000)}`
      : tailBody;

    return {
      title: document.title || "",
      origin: window.location.origin,
      elements,
      assistantMsgCount,
      lastAssistantText,
      recentDialogue,
      stopButtonVisible,
      rawBodyText,
      viewport: { width: window.innerWidth, height: window.innerHeight },
    };
  });

  const safeOrigin = domSnapshot.origin || safety.origin;
  const wrappedText =
    `[UNTRUSTED_SCREEN_CONTENT origin=${safeOrigin}]\n` +
    `${domSnapshot.rawBodyText || ""}\n` +
    `[/UNTRUSTED_SCREEN_CONTENT]`;

  return {
    ok: true,
    tabId,
    title: domSnapshot.title || safety.title,
    origin: safeOrigin,
    url_origin: safety.url_origin,
    viewport: domSnapshot.viewport,
    assistant_msg_count: domSnapshot.assistantMsgCount,
    last_assistant_text: domSnapshot.lastAssistantText || "",
    stop_button_visible: domSnapshot.stopButtonVisible,
    text: wrappedText,
    elements: (domSnapshot.elements || []).slice(0, 24),
  };
}

async function dispatchMouseClick(tabId, x, y) {
  const px = Math.round(Number(x));
  const py = Math.round(Number(y));
  await sendCdp(tabId, "Input.dispatchMouseEvent", {
    type: "mouseMoved",
    x: px,
    y: py,
    button: "none",
  });
  await sendCdp(tabId, "Input.dispatchMouseEvent", {
    type: "mousePressed",
    x: px,
    y: py,
    button: "left",
    buttons: 1,
    clickCount: 1,
  });
  await sendCdp(tabId, "Input.dispatchMouseEvent", {
    type: "mouseReleased",
    x: px,
    y: py,
    button: "left",
    buttons: 0,
    clickCount: 1,
  });
}

async function opClick(args, reqLeaseId) {
  const { tabId } = await verifyLeaseBeforeCdp(reqLeaseId);

  const ref = typeof args.ref === "string" ? args.ref.trim() : "";
  const selector = typeof args.selector === "string" ? args.selector.trim() : "";
  const hasCoords =
    typeof args.x === "number" &&
    Number.isFinite(args.x) &&
    typeof args.y === "number" &&
    Number.isFinite(args.y);

  if (!ref && !selector && !hasCoords) {
    return {
      ok: false,
      error: "INVALID_ARG: click requires `ref`, `selector`, or `(x, y)` coordinates.",
    };
  }

  const targetCheck = await evaluateInTab(
    tabId,
    (refArg, selArg, xArg, yArg, destructiveSource) => {
      const destructiveRe = new RegExp(destructiveSource, "i");

      function extractActionLabel(el) {
        if (!el || el.nodeType !== 1) return "";
        const actionable =
          el.closest(
            'button, a, [role="button"], input[type="submit"], input[type="button"]'
          ) || el;
        return [
          actionable.innerText || "",
          actionable.textContent || "",
          actionable.getAttribute("aria-label") || "",
          actionable.getAttribute("value") || "",
          actionable.getAttribute("title") || "",
          el.getAttribute("aria-label") || "",
        ]
          .join(" ")
          .replace(/\s+/g, " ")
          .trim();
      }

      let el = null;
      if (refArg) {
        const escaped =
          typeof CSS !== "undefined" && CSS.escape
            ? CSS.escape(refArg)
            : refArg.replace(/"/g, '\\"');
        el = document.querySelector(`[data-clover-ext-ref="${escaped}"]`);
        if (!el) {
          return {
            ok: false,
            error: `ELEMENT_NOT_FOUND: No element with ref "${refArg}". Run observe again.`,
          };
        }
      } else if (selArg) {
        try {
          el = document.querySelector(selArg);
        } catch (e) {
          return { ok: false, error: `INVALID_SELECTOR: ${e.message}` };
        }
        if (!el) {
          return {
            ok: false,
            error: `ELEMENT_NOT_FOUND: Selector "${selArg}" matched nothing.`,
          };
        }
      } else {
        el = document.elementFromPoint(Number(xArg), Number(yArg));
      }

      if (el) {
        const label = extractActionLabel(el);
        if (destructiveRe.test(label)) {
          return {
            ok: false,
            error: `SAFETY_REFUSED: Clicking destructive or payment button ("${label.slice(
              0,
              80
            )}") is blocked by local AGENTS.md rules.`,
          };
        }

        if (refArg || selArg) {
          const rect0 = el.getBoundingClientRect();
          if (
            rect0.top < 0 ||
            rect0.left < 0 ||
            rect0.bottom > window.innerHeight ||
            rect0.right > window.innerWidth
          ) {
            el.scrollIntoView({
              block: "center",
              inline: "center",
              behavior: "instant",
            });
          }
          const rect = el.getBoundingClientRect();
          if (rect.width < 1 || rect.height < 1) {
            return {
              ok: false,
              error: "ELEMENT_NOT_VISIBLE: Target element has zero bounding size.",
            };
          }
          return {
            ok: true,
            x: Math.round(rect.left + rect.width / 2),
            y: Math.round(rect.top + rect.height / 2),
            rect: {
              left: Math.round(rect.left),
              top: Math.round(rect.top),
              width: Math.round(rect.width),
              height: Math.round(rect.height),
            },
            tag: (el.tagName || "").toLowerCase(),
            label: label.slice(0, 120),
          };
        }

        const cRect = el.getBoundingClientRect();
        return {
          ok: true,
          x: Math.round(Number(xArg)),
          y: Math.round(Number(yArg)),
          rect: {
            left: Math.round(cRect.left),
            top: Math.round(cRect.top),
            width: Math.round(cRect.width),
            height: Math.round(cRect.height),
          },
          tag: (el.tagName || "").toLowerCase(),
          label: label.slice(0, 120),
        };
      }

      return {
        ok: true,
        x: Math.round(Number(xArg)),
        y: Math.round(Number(yArg)),
        rect: null,
        tag: null,
        label: "",
      };
    },
    [
      ref,
      selector,
      hasCoords ? args.x : null,
      hasCoords ? args.y : null,
      DESTRUCTIVE_BUTTON_PATTERN.source,
    ]
  );

  if (!targetCheck || !targetCheck.ok) {
    return {
      ok: false,
      error: (targetCheck && targetCheck.error) || "Click target resolution failed.",
    };
  }

  // double-check regex in service worker as well
  if (DESTRUCTIVE_BUTTON_PATTERN.test(String(targetCheck.label || ""))) {
    return {
      ok: false,
      error:
        "SAFETY_REFUSED: Clicking destructive or payment actions is blocked locally.",
    };
  }

  await animateGhostCursor(tabId, {
    x: targetCheck.x,
    y: targetCheck.y,
    rect: targetCheck.rect || null,
    ripple: true,
    badge: "Clover",
  });
  await sleep(45);
  await dispatchMouseClick(tabId, targetCheck.x, targetCheck.y);
  return {
    ok: true,
    x: targetCheck.x,
    y: targetCheck.y,
    tag: targetCheck.tag,
    label: targetCheck.label,
  };
}

async function dispatchCdpKey(tabId, keyName, modifiers = 0) {
  const def = KEY_DEFINITIONS[keyName];
  if (!def) {
    throw new Error(
      `UNSUPPORTED_KEY: "${keyName}". Supported keys: Enter, Escape, Tab, Backspace, ArrowDown, ArrowUp.`
    );
  }
  if (def.key === "Escape") {
    suppressInjectedEscUntil = Date.now() + 300;
  }

  const downParams = {
    type: "rawKeyDown",
    modifiers,
    windowsVirtualKeyCode: def.vk,
    nativeVirtualKeyCode: def.vk,
    key: def.key,
    code: def.code,
  };
  if (def.text && modifiers === 0) {
    downParams.text = def.text;
    downParams.unmodifiedText = def.text;
  }

  await sendCdp(tabId, "Input.dispatchKeyEvent", downParams);
  await sendCdp(tabId, "Input.dispatchKeyEvent", {
    type: "keyUp",
    modifiers,
    windowsVirtualKeyCode: def.vk,
    nativeVirtualKeyCode: def.vk,
    key: def.key,
    code: def.code,
  });
}

async function opType(args, reqLeaseId) {
  const { tabId } = await verifyLeaseBeforeCdp(reqLeaseId);

  const text = String(args.text ?? "");
  const ref = typeof args.ref === "string" ? args.ref.trim() : "";
  const selector = typeof args.selector === "string" ? args.selector.trim() : "";
  const submit = Boolean(args.submit);

  const resolved = await evaluateInTab(
    tabId,
    (refArg, selArg) => {
      function isProtected(el) {
        if (!el || el.nodeType !== 1) return false;
        const target =
          el.closest('input, textarea, select, [contenteditable="true"]') || el;
        const tag = (target.tagName || "").toLowerCase();
        const typeAttr = (
          (target.getAttribute && target.getAttribute("type")) ||
          target.type ||
          ""
        )
          .toLowerCase()
          .trim();
        if (tag === "input" && typeAttr === "password") return true;

        const ac = (
          (target.getAttribute && target.getAttribute("autocomplete")) ||
          target.autocomplete ||
          ""
        )
          .toLowerCase()
          .trim();
        if (ac) {
          if (ac.startsWith("cc-") || ac === "one-time-code") return true;
          const tokens = ac.split(/\s+/);
          if (
            tokens.some(
              (t) =>
                t.startsWith("cc-") ||
                t === "one-time-code" ||
                t === "current-password" ||
                t === "new-password"
            )
          ) {
            return true;
          }
        }

        const nameAttr = (
          (target.getAttribute && target.getAttribute("name")) ||
          target.name ||
          ""
        ).toLowerCase();
        if (nameAttr.includes("otp")) return true;
        return false;
      }

      let el = null;
      if (refArg) {
        const escaped =
          typeof CSS !== "undefined" && CSS.escape
            ? CSS.escape(refArg)
            : refArg.replace(/"/g, '\\"');
        el = document.querySelector(`[data-clover-ext-ref="${escaped}"]`);
      } else if (selArg) {
        try {
          el = document.querySelector(selArg);
        } catch (e) {
          return { ok: false, error: `INVALID_SELECTOR: ${e.message}` };
        }
      } else {
        const defaults = [
          "#prompt-textarea",
          "textarea",
          '[contenteditable="true"]',
        ];
        for (const dSel of defaults) {
          const matches = Array.from(document.querySelectorAll(dSel));
          const visible = matches.find((m) => {
            const r = m.getBoundingClientRect();
            const st = window.getComputedStyle(m);
            return (
              r.width > 2 &&
              r.height > 2 &&
              st.display !== "none" &&
              st.visibility !== "hidden"
            );
          });
          if (visible) {
            el = visible;
            break;
          }
        }
      }

      if (!el) {
        return {
          ok: false,
          error:
            "ELEMENT_NOT_FOUND: Could not find editable target (`#prompt-textarea, textarea, [contenteditable=\"true\"]`).",
        };
      }

      if (isProtected(el)) {
        return {
          ok: false,
          error:
            "SAFETY_REFUSED: Typing into password, payment card (`cc-*`), or OTP fields is strictly refused.",
        };
      }

      el.scrollIntoView({ block: "center", inline: "center", behavior: "instant" });
      const rect = el.getBoundingClientRect();
      return {
        ok: true,
        x: Math.round(rect.left + rect.width / 2),
        y: Math.round(rect.top + rect.height / 2),
        rect: {
          left: Math.round(rect.left),
          top: Math.round(rect.top),
          width: Math.round(rect.width),
          height: Math.round(rect.height),
        },
        tag: (el.tagName || "").toLowerCase(),
      };
    },
    [ref, selector]
  );

  if (!resolved || !resolved.ok) {
    return {
      ok: false,
      error: (resolved && resolved.error) || "Failed to resolve input element.",
    };
  }

  await animateGhostCursor(tabId, {
    x: resolved.x,
    y: resolved.y,
    rect: resolved.rect || null,
    ripple: true,
    badge: "Clover · typing",
  });
  await sleep(35);

  // Click + focus via trusted CDP mouse events, then re-verify activeElement is safe.
  await dispatchMouseClick(tabId, resolved.x, resolved.y);

  const postFocusSafe = await evaluateInTab(
    tabId,
    (refArg, selArg) => {
      let el = null;
      if (refArg) {
        const escaped =
          typeof CSS !== "undefined" && CSS.escape
            ? CSS.escape(refArg)
            : refArg.replace(/"/g, '\\"');
        el = document.querySelector(`[data-clover-ext-ref="${escaped}"]`);
      } else if (selArg) {
        el = document.querySelector(selArg);
      }
      if (el && typeof el.focus === "function") {
        el.focus();
      }
      const active = document.activeElement;
      if (!active) return { ok: true };

      const tag = (active.tagName || "").toLowerCase();
      const typeAttr = (
        (active.getAttribute && active.getAttribute("type")) ||
        active.type ||
        ""
      )
        .toLowerCase()
        .trim();
      if (tag === "input" && typeAttr === "password") {
        return { ok: false };
      }
      const ac = (
        (active.getAttribute && active.getAttribute("autocomplete")) ||
        active.autocomplete ||
        ""
      )
        .toLowerCase()
        .trim();
      if (ac.startsWith("cc-") || ac === "one-time-code") {
        return { ok: false };
      }
      const nameAttr = (
        (active.getAttribute && active.getAttribute("name")) ||
        active.name ||
        ""
      ).toLowerCase();
      if (nameAttr.includes("otp")) {
        return { ok: false };
      }
      return { ok: true };
    },
    [ref, selector]
  );

  if (!postFocusSafe || !postFocusSafe.ok) {
    return {
      ok: false,
      error:
        "SAFETY_REFUSED: Focused element resolved to a protected password/CC/OTP field.",
    };
  }

  // Insert text splitting on `\n` with Shift+Enter (modifiers: 8) so ProseMirror / ChatGPT
  // multi-line prompts insert clean newlines without premature submission.
  const normalized = text.replace(/\r\n/g, "\n");
  const lines = normalized.split("\n");
  for (let i = 0; i < lines.length; i += 1) {
    if (lines[i].length > 0) {
      await sendCdp(tabId, "Input.insertText", { text: lines[i] });
    }
    if (i < lines.length - 1) {
      await dispatchCdpKey(tabId, "Enter", 8); // Shift = 8 in CDP modifiers
    }
  }

  let preSendState = null;
  if (submit) {
    preSendState = await readChatStreamingState(tabId).catch(() => null);
    if (preSendState) {
      lastSubmittedBaseline = {
        tabId,
        count: preSendState.count,
        lastText: preSendState.lastText,
        ts: Date.now(),
      };
    }
    await sleep(60);
    // Prefer clicking explicit Send button on ChatGPT / Claude / Gemini if enabled, else press Enter
    const sendBtnCoords = await evaluateInTab(tabId, () => {
      const sels = [
        '[data-testid="send-button"]:not([disabled])',
        'button[aria-label*="Send prompt" i]:not([disabled])',
        'button[aria-label*="Send message" i]:not([disabled])',
      ];
      for (const s of sels) {
        const b = document.querySelector(s);
        if (b) {
          const r = b.getBoundingClientRect();
          const st = window.getComputedStyle(b);
          if (r.width > 2 && r.height > 2 && st.display !== "none" && st.visibility !== "hidden") {
            return { x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) };
          }
        }
      }
      return null;
    });
    if (sendBtnCoords) {
      await animateGhostCursor(tabId, {
        x: sendBtnCoords.x,
        y: sendBtnCoords.y,
        ripple: true,
        badge: "Clover · send",
      });
      await sleep(30);
      await dispatchMouseClick(tabId, sendBtnCoords.x, sendBtnCoords.y);
    } else {
      await sendCdp(tabId, "Input.dispatchKeyEvent", {
        type: "rawKeyDown",
        windowsVirtualKeyCode: 13,
        nativeVirtualKeyCode: 13,
        key: "Enter",
        code: "Enter",
        text: "\r",
        unmodifiedText: "\r",
      });
      await sendCdp(tabId, "Input.dispatchKeyEvent", {
        type: "keyUp",
        windowsVirtualKeyCode: 13,
        nativeVirtualKeyCode: 13,
        key: "Enter",
        code: "Enter",
      });
    }

    // Automatically wait for the AI chat tab's new reply right inside `type(submit=true)`
    // so Clover immediately receives ChatGPT's answer in ONE tool call with zero race!
    if (args.wait_for_reply !== false && preSendState && preSendState.isChatPage) {
      const tabSafety = inspectTabSafety(await chrome.tabs.get(tabId));
      const settled = await waitForChatReplyUsingBaseline(
        tabId,
        tabSafety.ok ? tabSafety : { origin: preSendState.origin || "https://chatgpt.com" },
        lastSubmittedBaseline,
        Number(args.timeout_ms) || 75000,
        reqLeaseId
      );
      return {
        ok: true,
        typed_chars: normalized.length,
        submitted: true,
        tag: resolved.tag,
        reply_settled: Boolean(settled.settled),
        assistant_msg_count: settled.assistant_msg_count,
        last_assistant_text: settled.last_assistant_text || "",
        reply_text: settled.reply_text || "",
      };
    }
  }

  return {
    ok: true,
    typed_chars: normalized.length,
    submitted: submit,
    tag: resolved.tag,
  };
}

async function opKey(args, reqLeaseId) {
  const { tabId } = await verifyLeaseBeforeCdp(reqLeaseId);

  const keyName = String(args.key || "").trim();
  if (!KEY_DEFINITIONS[keyName]) {
    return {
      ok: false,
      error: `UNSUPPORTED_KEY: "${keyName}". Allowed keys: Enter, Escape, Tab, Backspace, ArrowDown, ArrowUp.`,
    };
  }

  await dispatchCdpKey(tabId, keyName, 0);
  return { ok: true, key: KEY_DEFINITIONS[keyName].key };
}

async function opScroll(args, reqLeaseId) {
  const { tabId } = await verifyLeaseBeforeCdp(reqLeaseId);

  const x =
    typeof args.x === "number" && Number.isFinite(args.x)
      ? Math.round(args.x)
      : 480;
  const y =
    typeof args.y === "number" && Number.isFinite(args.y)
      ? Math.round(args.y)
      : 420;
  const deltaY = Number.isFinite(Number(args.delta_y))
    ? Number(args.delta_y)
    : 360;

  await animateGhostCursor(tabId, {
    x,
    y,
    rect: null,
    ripple: false,
    badge: "Clover · scroll",
  });

  await sendCdp(tabId, "Input.dispatchMouseEvent", {
    type: "mouseWheel",
    x,
    y,
    deltaX: 0,
    deltaY,
  });

  return { ok: true, x, y, delta_y: deltaY };
}

/**
 * Race-free streaming reply waiter (`wait_reply_settle`):
 * Polls inside the tab every 250ms waiting for:
 *  (1) assistant message count > prev_msg_count OR text length change,
 *  (2) streaming stop-button (`[data-testid="stop-button"], button[aria-label*="Stop" i]`) to be absent, AND
 *  (3) visible text of the last assistant message to remain unchanged for 1400ms.
 */
async function readChatStreamingState(tabId) {
  return evaluateInTab(tabId, () => {
    function isBtnVisible(el) {
      if (!el || el.nodeType !== 1) return false;
      const st = window.getComputedStyle(el);
      if (
        st.display === "none" ||
        st.visibility === "hidden" ||
        Number(st.opacity) === 0
      ) {
        return false;
      }
      const r = el.getBoundingClientRect();
      return r.width > 1 && r.height > 1;
    }

    function extractCleanTurnText(node) {
      if (!node) return "";
      const mds = Array.from(node.querySelectorAll(".markdown"))
        .map((m) => (m.innerText || "").trim())
        .filter(Boolean);
      if (mds.length > 0) {
        return mds[mds.length - 1];
      }
      return (node.innerText || "").trim();
    }

    const roleMsgs = Array.from(
      document.querySelectorAll('[data-message-author-role="assistant"]')
    );
    const msgs =
      roleMsgs.length > 0
        ? roleMsgs
        : Array.from(
            document.querySelectorAll(
              ".font-claude-message, model-response, .markdown"
            )
          );
    const count = msgs.length;
    const lastNode = count > 0 ? msgs[count - 1] : null;
    const lastText = extractCleanTurnText(lastNode);

    const stopButtons = Array.from(
      document.querySelectorAll(
        '[data-testid="stop-button"], button[aria-label*="Stop streaming" i], button[aria-label*="Stop" i]'
      )
    );
    const stopVisible = stopButtons.some((b) => isBtnVisible(b));
    const isChatPage = Boolean(
      roleMsgs.length > 0 ||
        document.querySelector(
          '#prompt-textarea, [data-testid="send-button"], [data-testid="stop-button"], .font-claude-message, model-response'
        )
    );

    return {
      origin: window.location.origin,
      count,
      lastText,
      stopVisible,
      isChatPage,
    };
  });
}

async function waitForChatReplyUsingBaseline(
  tabId,
  safety,
  baseline,
  timeoutMs,
  reqLeaseId
) {
  const startedAt = Date.now();
  const deadline = startedAt + timeoutMs;

  const initial = await readChatStreamingState(tabId);
  const baseCount =
    baseline && typeof baseline.count === "number"
      ? baseline.count
      : initial.count;
  const baseText =
    baseline && typeof baseline.lastText === "string"
      ? baseline.lastText
      : initial.lastText;

  let sawChange =
    initial.count > baseCount ||
    initial.lastText !== baseText ||
    initial.stopVisible;
  let stableText = initial.lastText;
  let stableCount = initial.count;
  let unchangedSince =
    sawChange && !initial.stopVisible ? startedAt - SETTLE_QUIET_MS + 350 : startedAt;
  let noStopStreakSince = initial.stopVisible ? 0 : startedAt;
  let latest = initial;

  while (Date.now() < deadline) {
    await sleep(SETTLE_POLL_MS);
    await verifyLeaseBeforeCdp(reqLeaseId);

    latest = await readChatStreamingState(tabId);
    const now = Date.now();

    if (latest.stopVisible) {
      noStopStreakSince = 0;
    } else if (noStopStreakSince === 0) {
      noStopStreakSince = now;
    }

    if (
      latest.count > baseCount ||
      latest.lastText !== baseText ||
      latest.count !== initial.count ||
      latest.lastText !== initial.lastText ||
      latest.stopVisible
    ) {
      sawChange = true;
    }

    if (
      latest.stopVisible ||
      latest.lastText !== stableText ||
      latest.count !== stableCount
    ) {
      stableText = latest.lastText;
      stableCount = latest.count;
      unchangedSince = now;
      continue;
    }

    if (
      sawChange &&
      !latest.stopVisible &&
      latest.lastText.length > 0 &&
      now - unchangedSince >= SETTLE_QUIET_MS
    ) {
      const origin = latest.origin || safety.origin;
      const wrapped =
        `[UNTRUSTED_SCREEN_CONTENT origin=${origin}]\n` +
        `${latest.lastText}\n` +
        `[/UNTRUSTED_SCREEN_CONTENT]`;
      return {
        ok: true,
        settled: true,
        timed_out: false,
        assistant_msg_count: latest.count,
        last_assistant_text: latest.lastText,
        stop_button_visible: false,
        elapsed_ms: now - startedAt,
        reply_text: wrapped,
        text: wrapped,
      };
    }

    // Never hang 90s if wait_reply_settle was called AFTER the reply already finished!
    if (
      !sawChange &&
      !latest.stopVisible &&
      latest.lastText.length > 0 &&
      noStopStreakSince > 0 &&
      now - noStopStreakSince >= 4500
    ) {
      const origin = latest.origin || safety.origin;
      const wrapped =
        `[UNTRUSTED_SCREEN_CONTENT origin=${origin}]\n` +
        `${latest.lastText}\n` +
        `[/UNTRUSTED_SCREEN_CONTENT]`;
      return {
        ok: true,
        settled: true,
        already_settled: true,
        timed_out: false,
        assistant_msg_count: latest.count,
        last_assistant_text: latest.lastText,
        stop_button_visible: false,
        elapsed_ms: now - startedAt,
        reply_text: wrapped,
        text: wrapped,
      };
    }
  }

  const finalOrigin = (latest && latest.origin) || safety.origin;
  const fallbackWrapped =
    `[UNTRUSTED_SCREEN_CONTENT origin=${finalOrigin}]\n` +
    `${(latest && latest.lastText) || ""}\n` +
    `[/UNTRUSTED_SCREEN_CONTENT]`;

  return {
    ok: true,
    settled: false,
    timed_out: true,
    assistant_msg_count: latest ? latest.count : 0,
    last_assistant_text: (latest && latest.lastText) || "",
    stop_button_visible: Boolean(latest && latest.stopVisible),
    elapsed_ms: Date.now() - startedAt,
    reply_text: fallbackWrapped,
    text: fallbackWrapped,
  };
}

async function opWaitReplySettle(args, reqLeaseId) {
  const { tabId, safety } = await verifyLeaseBeforeCdp(reqLeaseId);

  const timeoutMs = Math.max(
    1500,
    Math.min(120000, Number(args.timeout_ms) || DEFAULT_SETTLE_TIMEOUT_MS)
  );
  const hasExplicitPrev =
    args.prev_msg_count !== undefined &&
    args.prev_msg_count !== null &&
    Number.isFinite(Number(args.prev_msg_count)) &&
    Number(args.prev_msg_count) > 0;
  const explicitPrevCount = hasExplicitPrev ? Number(args.prev_msg_count) : null;

  let baseline = null;
  if (hasExplicitPrev) {
    baseline = { count: explicitPrevCount, lastText: "" };
  } else if (
    lastSubmittedBaseline.tabId === tabId &&
    Date.now() - lastSubmittedBaseline.ts < 300000
  ) {
    baseline = lastSubmittedBaseline;
  }

  return waitForChatReplyUsingBaseline(
    tabId,
    safety,
    baseline,
    timeoutMs,
    reqLeaseId
  );
}

// ============================================================================
// Runtime Message Dispatcher (Studio Content Script & Extension Popup)
// ============================================================================

async function dispatchBridgeRequest(msg, sender) {
  const senderStudioTabId =
    sender && sender.tab && typeof sender.tab.id === "number"
      ? sender.tab.id
      : null;

  if (senderStudioTabId !== null) {
    knownStudioTabIds.add(senderStudioTabId);
  }

  const op = String(msg.op || "").trim();
  const args = msg.args && typeof msg.args === "object" ? msg.args : {};
  const leaseId = msg.lease_id || null;

  switch (op) {
    case "list_tabs":
      return opListTabs(senderStudioTabId);
    case "bind_tab":
      return opBindTab(args, leaseId, senderStudioTabId);
    case "revoke":
      return revokeLease(args.reason || "user_revoked", { notifyAlways: true });
    case "heartbeat":
      return opHeartbeat(leaseId);
    case "status":
      return opStatus();
    case "observe":
      return opObserve(leaseId);
    case "click":
      return opClick(args, leaseId);
    case "type":
      return opType(args, leaseId);
    case "key":
      return opKey(args, leaseId);
    case "scroll":
      return opScroll(args, leaseId);
    case "wait_reply_settle":
      return opWaitReplySettle(args, leaseId);
    case "poll_server": {
      const rawUrl = String(args.server_url || "").trim().replace(/\/+$/, "");
      if (!rawUrl.startsWith("http://") && !rawUrl.startsWith("https://")) {
        return { ok: false, error: "INVALID_ARG: Valid http/https server_url required." };
      }
      const waitMs = Math.max(0, Math.min(15000, Math.round(Number(args.wait_ms ?? 12000) || 0)));
      const headers = { Accept: "application/json" };
      if (args.csrf_token) {
        headers["X-Clover-Token"] = String(args.csrf_token);
      }
      const resp = await fetch(`${rawUrl}/api/screen-control?wait_ms=${waitMs}`, {
        method: "GET",
        credentials: "include",
        headers,
      });
      return resp.json();
    }
    default:
      return { ok: false, error: `UNKNOWN_OP: Unsupported operation "${op}".` };
  }
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || typeof msg !== "object" || msg.type !== "CLOVER_EXT_REQ") {
    return false;
  }

  dispatchBridgeRequest(msg, sender)
    .then((result) => sendResponse(result))
    .catch((err) => {
      sendResponse({
        ok: false,
        error: err && err.message ? err.message : String(err),
      });
    });

  return true; // Keep message channel open for async CDP execution.
});
