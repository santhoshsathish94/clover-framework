/**
 * Clover Browser Bridge — Studio Content Script (`studio_bridge.js`)
 *
 * Injected ONLY on Clover Studio origins (`https://api.cloverframework.com/*`,
 * `http://127.0.0.1/*`, `http://localhost/*`).
 *
 * Responsibilities:
 * 1. Announces extension presence via `BRIDGE_READY` postMessage to `window.location.origin`.
 * 2. Maintains a persistent `chrome.runtime.connect({ name: "clover-studio-keepalive" })`
 *    port while a control lease is active so Chrome's MV3 service worker never sleeps mid-session.
 * 3. Strictly validates `ev.source === window && ev.origin === window.location.origin`
 *    before relaying `CLOVER_BRIDGE_REQ` messages to `background.js` and posting
 *    `CLOVER_BRIDGE_RES` / `BRIDGE_STATUS` back to `window`.
 */
(() => {
  "use strict";

  const BRIDGE_VERSION = "1.0.0";
  const STUDIO_ORIGIN = window.location.origin;

  let keepalivePort = null;
  let keepaliveTimer = null;
  let popupLeaseHeartbeatTimer = null;
  let ghostHighlightTimer = null;
  let leaseActive = false;
  let activeLeaseOrigin = null;
  let activeLeaseId = null;

  function removeGhostCursorOverlay() {
    if (ghostHighlightTimer !== null) {
      clearTimeout(ghostHighlightTimer);
      ghostHighlightTimer = null;
    }
    for (const id of [
      "__clover_ghost_cursor__",
      "__clover_ghost_highlight__",
      "__clover_ghost_style__",
    ]) {
      const node = document.getElementById(id);
      if (node && node.parentNode) {
        node.parentNode.removeChild(node);
      }
    }
    document.querySelectorAll(".__clover_ghost_ripple__").forEach((el) => {
      if (el && el.parentNode) {
        el.parentNode.removeChild(el);
      }
    });
  }

  function renderGhostCursorOverlay(opts) {
    if (!opts || typeof opts !== "object") {
      return;
    }
    const root = document.documentElement || document.body;
    if (!root) {
      return;
    }
    if (!document.getElementById("__clover_ghost_style__")) {
      const st = document.createElement("style");
      st.id = "__clover_ghost_style__";
      st.setAttribute("data-clover-ghost-ui", "true");
      st.textContent = [
        "#__clover_ghost_cursor__ {",
        "  position: fixed; top: 0; left: 0; pointer-events: none; z-index: 2147483647;",
        "  transition: transform 140ms cubic-bezier(0.22, 1, 0.36, 1), opacity 160ms ease;",
        "  will-change: transform; display: flex; align-items: flex-start; gap: 4px;",
        "}",
        "#__clover_ghost_cursor__ .__clover_ghost_pill__ {",
        "  margin-top: 14px; margin-left: -2px;",
        "  background: linear-gradient(135deg, #10b981, #059669);",
        "  color: #ffffff; font: 600 11px/16px system-ui, -apple-system, Segoe UI, sans-serif;",
        "  padding: 2px 8px; border-radius: 999px; white-space: nowrap;",
        "  box-shadow: 0 2px 10px rgba(16, 185, 129, 0.42), 0 0 0 1px rgba(255, 255, 255, 0.28);",
        "}",
        "#__clover_ghost_highlight__ {",
        "  position: fixed; top: 0; left: 0; width: 0; height: 0; opacity: 0;",
        "  pointer-events: none; z-index: 2147483646;",
        "  border: 2px solid rgba(16, 185, 129, 0.92);",
        "  background: rgba(16, 185, 129, 0.08); border-radius: 6px;",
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
        "}",
      ].join("\n");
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
        "</svg>",
        '<span class="__clover_ghost_pill__">Clover</span>',
      ].join("");
      root.appendChild(cur);
    }

    const px = Math.max(0, Math.round(Number(opts.x) || 24));
    const py = Math.max(0, Math.round(Number(opts.y) || 24));
    cur.style.opacity = "1";
    cur.style.transform = `translate3d(${px}px, ${py}px, 0)`;
    const pill = cur.querySelector(".__clover_ghost_pill__");
    if (pill) {
      pill.textContent = opts.badge ? String(opts.badge) : "Clover";
    }

    if (opts.rect && opts.rect.width > 1 && opts.rect.height > 1) {
      const pad = 3;
      const rx = Math.round(Number(opts.rect.left) - pad);
      const ry = Math.round(Number(opts.rect.top) - pad);
      const rw = Math.round(Number(opts.rect.width) + pad * 2);
      const rh = Math.round(Number(opts.rect.height) + pad * 2);
      hl.style.transform = `translate3d(${rx}px, ${ry}px, 0)`;
      hl.style.width = `${rw}px`;
      hl.style.height = `${rh}px`;
      hl.style.opacity = "1";
      if (ghostHighlightTimer !== null) {
        clearTimeout(ghostHighlightTimer);
      }
      ghostHighlightTimer = setTimeout(() => {
        const curHl = document.getElementById("__clover_ghost_highlight__");
        if (curHl) {
          curHl.style.opacity = "0";
        }
      }, 1200);
    }

    if (opts.ripple) {
      const ring = document.createElement("div");
      ring.className = "__clover_ghost_ripple__";
      ring.setAttribute("data-clover-ghost-ui", "true");
      ring.style.left = `${px}px`;
      ring.style.top = `${py}px`;
      root.appendChild(ring);
      setTimeout(() => {
        if (ring.parentNode) {
          ring.parentNode.removeChild(ring);
        }
      }, 460);
    }
  }

  function postToStudio(payload) {
    window.postMessage(
      Object.assign({ source: "clover-browser-bridge" }, payload),
      STUDIO_ORIGIN
    );
  }

  function announceReady() {
    postToStudio({
      type: "BRIDGE_READY",
      version: BRIDGE_VERSION,
    });
  }

  function stopPopupLeaseHeartbeat() {
    if (popupLeaseHeartbeatTimer !== null) {
      clearInterval(popupLeaseHeartbeatTimer);
      popupLeaseHeartbeatTimer = null;
    }
  }

  function startPopupLeaseHeartbeat() {
    stopPopupLeaseHeartbeat();
    popupLeaseHeartbeatTimer = setInterval(() => {
      if (!leaseActive || activeLeaseOrigin !== "popup") {
        stopPopupLeaseHeartbeat();
        return;
      }
      try {
        chrome.runtime.sendMessage(
          {
            type: "CLOVER_EXT_REQ",
            op: "heartbeat",
            args: { source: "popup_keepalive" },
            lease_id: activeLeaseId,
          },
          () => {
            void chrome.runtime.lastError;
          }
        );
      } catch (_err) {
        stopPopupLeaseHeartbeat();
      }
    }, 2000);
  }

  function closeKeepalivePort() {
    stopPopupLeaseHeartbeat();
    if (keepaliveTimer !== null) {
      clearInterval(keepaliveTimer);
      keepaliveTimer = null;
    }
    if (keepalivePort) {
      try {
        keepalivePort.disconnect();
      } catch (_err) {
        // Ignore already-disconnected port errors.
      }
      keepalivePort = null;
    }
  }

  function ensureKeepalivePort() {
    if (keepalivePort) {
      return;
    }
    try {
      const port = chrome.runtime.connect({ name: "clover-studio-keepalive" });
      keepalivePort = port;

      port.onMessage.addListener((msg) => {
        if (!msg || typeof msg !== "object") {
          return;
        }
        if (msg.type === "BRIDGE_STATUS") {
          syncLeaseState(msg);
          postToStudio(msg);
        }
      });

      port.onDisconnect.addListener(() => {
        void chrome.runtime.lastError;
        keepalivePort = null;
        if (keepaliveTimer !== null) {
          clearInterval(keepaliveTimer);
          keepaliveTimer = null;
        }
        if (leaseActive) {
          setTimeout(() => {
            if (leaseActive) {
              ensureKeepalivePort();
            }
          }, 250);
        }
      });

      keepaliveTimer = setInterval(() => {
        if (!keepalivePort) {
          return;
        }
        try {
          keepalivePort.postMessage({
            type: "SW_KEEPALIVE_PING",
            ts: Date.now(),
          });
        } catch (_err) {
          closeKeepalivePort();
        }
      }, 15000);
    } catch (_err) {
      keepalivePort = null;
    }
  }

  function syncLeaseState(statusPayload) {
    if (!statusPayload || typeof statusPayload !== "object") {
      return;
    }
    const isAttached = Boolean(statusPayload.attached && statusPayload.boundTabId);
    leaseActive = isAttached;
    activeLeaseId = isAttached ? statusPayload.lease_id || null : null;
    activeLeaseOrigin = isAttached ? statusPayload.lease_origin || null : null;

    if (isAttached) {
      ensureKeepalivePort();
      if (activeLeaseOrigin === "popup") {
        startPopupLeaseHeartbeat();
      } else {
        stopPopupLeaseHeartbeat();
      }
    } else {
      removeGhostCursorOverlay();
      closeKeepalivePort();
    }
  }

  // Listen for async status broadcasts (e.g. LEASE_REVOKED, popup bind/disconnect).
  chrome.runtime.onMessage.addListener((msg) => {
    if (!msg || typeof msg !== "object") {
      return;
    }
    if (msg.type === "BRIDGE_STATUS") {
      syncLeaseState(msg);
      postToStudio(msg);
    }
  });

  // Physical Escape pressed on Clover Studio tab immediately removes ghost cursor & revokes active lease
  // (unless the user is merely closing an open Studio modal dialog like Control Setup!).
  window.addEventListener(
    "keydown",
    (ev) => {
      if (!ev || !ev.isTrusted || ev.key !== "Escape") {
        return;
      }
      for (const modalId of ["screen-ctrl-modal", "peers-modal", "memory-modal", "host-modal", "slash-menu"]) {
        const m = document.getElementById(modalId);
        if (m && !m.classList.contains("hidden")) {
          return;
        }
      }
      const hadGhostDom = Boolean(document.getElementById("__clover_ghost_cursor__"));
      removeGhostCursorOverlay();
      if (leaseActive || hadGhostDom) {
        chrome.runtime.sendMessage(
          {
            type: "CLOVER_EXT_REQ",
            op: "revoke",
            args: { reason: "studio_escape_key" },
            lease_id: activeLeaseId,
          },
          (result) => {
            void chrome.runtime.lastError;
            leaseActive = false;
            closeKeepalivePort();
            postToStudio({
              type: "BRIDGE_STATUS",
              status: "LEASE_REVOKED",
              event: "LEASE_REVOKED",
              attached: false,
              boundTabId: null,
              lease_id: null,
              reason: "studio_escape_key",
              result: result || { ok: true },
            });
          }
        );
      }
    },
    true
  );

  // Relay requests strictly from same-window Clover Studio origin.
  window.addEventListener("message", (ev) => {
    if (ev.source !== window || ev.origin !== window.location.origin) {
      return;
    }
    const data = ev.data;
    if (!data || typeof data !== "object" || data.source !== "clover-studio-page") {
      return;
    }

    if (data.type === "BRIDGE_PING" || data.type === "CLOVER_BRIDGE_PING") {
      announceReady();
      chrome.runtime.sendMessage(
        { type: "CLOVER_EXT_REQ", op: "status", args: {} },
        (statusRes) => {
          if (chrome.runtime.lastError || !statusRes) {
            return;
          }
          syncLeaseState(statusRes);
          postToStudio(Object.assign({ type: "BRIDGE_STATUS" }, statusRes));
        }
      );
      return;
    }

    if (data.type === "CLOVER_GHOST_CURSOR") {
      if (data.action === "remove") {
        removeGhostCursorOverlay();
      } else {
        renderGhostCursorOverlay({
          x: data.x,
          y: data.y,
          rect: data.rect || null,
          ripple: Boolean(data.ripple || data.action === "click" || data.action === "type"),
          badge: data.badge || (data.action === "type" ? "Clover · typing" : "Clover"),
        });
      }
      return;
    }

    if (data.type !== "CLOVER_BRIDGE_REQ") {
      return;
    }

    const reqId = data.req_id ?? null;
    const op = typeof data.op === "string" ? data.op : "";
    const args = data.args && typeof data.args === "object" ? data.args : {};
    const leaseId = data.lease_id ?? null;

    if (op === "bind_tab") {
      ensureKeepalivePort();
    }

    try {
      chrome.runtime.sendMessage(
        {
          type: "CLOVER_EXT_REQ",
          req_id: reqId,
          op,
          args,
          lease_id: leaseId,
          studio_origin: STUDIO_ORIGIN,
        },
        (response) => {
          const runtimeErr = chrome.runtime.lastError;
          const result = runtimeErr
            ? { ok: false, error: runtimeErr.message || "Extension runtime unavailable" }
            : response || { ok: false, error: "Empty response from Clover Browser Bridge" };

          if (op === "bind_tab" && result.ok) {
            syncLeaseState({
              attached: true,
              boundTabId: result.boundTabId || result.tabId,
              lease_id: result.lease_id || leaseId,
              lease_origin: "studio",
            });
            postToStudio({
              type: "BRIDGE_STATUS",
              status: "LEASE_ACTIVE",
              event: "LEASE_ACTIVE",
              attached: true,
              boundTabId: result.boundTabId || result.tabId,
              lease_id: result.lease_id || leaseId,
              origin: result.origin || null,
              title: result.title || "",
            });
          } else if (op === "revoke" || result.status === "LEASE_REVOKED") {
            syncLeaseState({ attached: false, boundTabId: null });
            postToStudio({
              type: "BRIDGE_STATUS",
              status: "LEASE_REVOKED",
              event: "LEASE_REVOKED",
              attached: false,
              boundTabId: null,
              lease_id: null,
              reason: (args && args.reason) || "user_revoked",
            });
          } else if (op === "status" && result.ok) {
            syncLeaseState(result);
          }

          postToStudio({
            type: "CLOVER_BRIDGE_RES",
            req_id: reqId,
            ok: Boolean(result.ok),
            result,
            error: result.ok ? undefined : result.error,
          });
        }
      );
    } catch (err) {
      const message = err && err.message ? err.message : String(err);
      postToStudio({
        type: "CLOVER_BRIDGE_RES",
        req_id: reqId,
        ok: false,
        result: { ok: false, error: message },
        error: message,
      });
    }
  });

  // Initial announcement + status sync on load.
  announceReady();
  try {
    chrome.runtime.sendMessage(
      { type: "CLOVER_EXT_REQ", op: "status", args: {} },
      (statusRes) => {
        if (chrome.runtime.lastError || !statusRes) {
          return;
        }
        syncLeaseState(statusRes);
        postToStudio(Object.assign({ type: "BRIDGE_STATUS" }, statusRes));
      }
    );
  } catch (_err) {
    // Ignore when extension context reloads.
  }
})();
