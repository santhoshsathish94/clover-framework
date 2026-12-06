/**
 * Clover Browser Bridge — Popup UI Controller (`popup.js`)
 *
 * Displays active bound tab lease status and provides 1-click
 * "Bind Current Tab" / "Disconnect" controls.
 */
(() => {
  "use strict";

  const statusPill = document.getElementById("status-pill");
  const boundTitle = document.getElementById("bound-title");
  const boundOrigin = document.getElementById("bound-origin");
  const errorBox = document.getElementById("error-box");
  const bindBtn = document.getElementById("bind-btn");
  const disconnectBtn = document.getElementById("disconnect-btn");

  let activeWindowTab = null;
  let popupPort = null;
  let heartbeatInterval = null;

  function showError(msg) {
    if (!msg) {
      errorBox.style.display = "none";
      errorBox.textContent = "";
      return;
    }
    errorBox.textContent = msg;
    errorBox.style.display = "block";
  }

  function sendBridgeOp(op, args = {}) {
    return new Promise((resolve) => {
      chrome.runtime.sendMessage(
        { type: "CLOVER_EXT_REQ", op, args },
        (res) => {
          const err = chrome.runtime.lastError;
          if (err) {
            resolve({ ok: false, error: err.message });
            return;
          }
          resolve(res || { ok: false, error: "No response from service worker" });
        }
      );
    });
  }

  function startPopupKeepalive() {
    if (!popupPort) {
      try {
        popupPort = chrome.runtime.connect({ name: "clover-popup-keepalive" });
      } catch (_err) {
        popupPort = null;
      }
    }
    if (heartbeatInterval === null) {
      heartbeatInterval = setInterval(() => {
        if (popupPort) {
          try {
            popupPort.postMessage({ type: "POPUP_HEARTBEAT" });
          } catch (_err) {
            // Ignore closed port.
          }
        }
      }, 2000);
    }
  }

  async function refreshUi() {
    const [tabs, status] = await Promise.all([
      chrome.tabs.query({ active: true, currentWindow: true }),
      sendBridgeOp("status"),
    ]);

    activeWindowTab = tabs && tabs.length > 0 ? tabs[0] : null;
    const isBound = Boolean(status && status.ok && status.attached && status.boundTabId);

    if (isBound) {
      startPopupKeepalive();
      statusPill.textContent = "Controlling";
      statusPill.classList.add("active");
      boundTitle.textContent = status.title || `Tab #${status.boundTabId}`;
      boundOrigin.textContent = status.url_origin || status.origin || "";
      disconnectBtn.style.display = "block";

      if (activeWindowTab && activeWindowTab.id === status.boundTabId) {
        bindBtn.style.display = "none";
      } else {
        bindBtn.style.display = "block";
        bindBtn.textContent = "Bind Current Tab Instead";
      }
    } else {
      statusPill.textContent = "Idle";
      statusPill.classList.remove("active");
      boundTitle.textContent = "No tab bound";
      boundOrigin.textContent = activeWindowTab
        ? `Current tab: ${(activeWindowTab.title || "Untitled").slice(0, 60)}`
        : "Open an HTTP/HTTPS tab to bind";
      bindBtn.style.display = "block";
      bindBtn.textContent = "Bind Current Tab";
      disconnectBtn.style.display = "none";
    }
  }

  bindBtn.addEventListener("click", async () => {
    showError("");
    if (!activeWindowTab || typeof activeWindowTab.id !== "number") {
      showError("No active browser tab found.");
      return;
    }
    bindBtn.disabled = true;
    const res = await sendBridgeOp("bind_tab", {
      tabId: activeWindowTab.id,
      source: "popup",
    });
    bindBtn.disabled = false;

    if (!res.ok) {
      showError(res.error || "Could not bind this tab.");
    }
    await refreshUi();
  });

  disconnectBtn.addEventListener("click", async () => {
    showError("");
    disconnectBtn.disabled = true;
    await sendBridgeOp("revoke", { reason: "popup_disconnect" });
    disconnectBtn.disabled = false;
    await refreshUi();
  });

  void refreshUi();
})();
