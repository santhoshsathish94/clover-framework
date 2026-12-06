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
  let leaseActive = false;
  let activeLeaseOrigin = null;
  let activeLeaseId = null;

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

  // Physical Escape pressed on Clover Studio tab immediately revokes active lease.
  window.addEventListener(
    "keydown",
    (ev) => {
      if (leaseActive && ev.isTrusted && ev.key === "Escape") {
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
