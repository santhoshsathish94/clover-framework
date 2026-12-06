"""Unified Group Server Rooms & Capability Invite Links (`group_rooms.py`).

Replaces the global admin-password vs second-class-guest split with isolated
Group Server Rooms (`grp_<12hex>`):
  - Every dedicated GPU server = 1 isolated Group Room with its own SSH host +
    shareable Capability Invite Link (`/g/<group_id>#<cap_secret>`) & 8-char Join Code.
  - Primary configured server (`CLOVER_AUTO_CONNECT_SSH`) is auto-seeded as Group #1
    (`is_auto_seeded=True`) using the exact same capability link & signed cookie mechanism.
  - Persistent `0600` JSON store (`state_root / "group_rooms.json"`) protected by
    `threading.RLock` + atomic temp-file & `os.replace` writes.
  - Signed `HttpOnly` cookie (`clover_group_session`) verified on every request against
    HMAC-SHA256 signature, expiration, AND live active (`not revoked`) membership.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import http.cookies
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

GROUP_COOKIE_NAME = "clover_group_session"
VISITOR_COOKIE_NAME = "clover_visitor_session"
GROUP_ID_RE = re.compile(r"^grp_[0-9a-f]{12}$")
MEMBER_ID_RE = re.compile(r"^mem_[0-9a-f]{12}$")
CAP_SECRET_RE = re.compile(r"^cap_[0-9a-f]{32,64}$")
VISITOR_ID_RE = re.compile(r"^g_[0-9a-f]{16}$")

# Unambiguous uppercase alphanumeric alphabet for human-friendly 8-char join codes
_JOIN_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _chmod_0600_safe(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _atomic_write_text_0600(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{secrets.token_hex(6)}.tmp"
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        _chmod_0600_safe(tmp_path)
        os.replace(str(tmp_path), str(target))
        _chmod_0600_safe(target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _clean_display_name(raw: str, fallback: str, max_len: int = 48) -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", str(raw or "")).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)[:max_len].strip()
    return cleaned or fallback


def _normalize_join_code(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", str(raw or "")).upper()


def parse_group_invite_input(raw_input: str) -> tuple[str, str, str]:
    """Parse an invite URL/path (`/g/<group_id>#<cap_secret>`) or short join code.

    Returns `(group_id, cap_secret, join_code)`.
    """
    txt = str(raw_input or "").strip()
    if not txt:
        return "", "", ""
    if "/g/" in txt or txt.startswith("grp_") or "#" in txt:
        if "#" in txt:
            left, frag = txt.split("#", 1)
        else:
            left, frag = txt, ""
        parsed_path = urlparse(left).path if "://" in left else left
        m_grp = re.search(r"(grp_[0-9a-f]{12})", parsed_path.lower())
        gid = m_grp.group(1) if m_grp else ""
        cap = frag.strip()
        if cap and CAP_SECRET_RE.fullmatch(cap.lower()):
            return gid, cap.lower(), ""
        if CAP_SECRET_RE.fullmatch(txt.lower()):
            return gid, txt.lower(), ""
    code = _normalize_join_code(txt)
    return "", "", code


class GroupRoomRegistry:
    """Thread-safe persistent registry for Unified Group Server Rooms."""

    COOKIE_NAME = GROUP_COOKIE_NAME
    SESSION_TTL_SECONDS = 30 * 86400
    MAX_JOIN_CODE_TRIES = 5
    JOIN_CODE_WINDOW_SECONDS = 600.0

    def __init__(self, state_root: Path) -> None:
        self.state_root = Path(state_root).resolve()
        self.state_root.mkdir(parents=True, exist_ok=True)
        self.store_path = self.state_root / "group_rooms.json"
        self.cookie_secret_path = self.state_root / ".group_cookie_secret"
        self.primary_invite_path = self.state_root / "primary_group_invite.txt"
        self._lock = threading.RLock()
        self._failed_code_by_ip: dict[str, list[float]] = {}
        self._cookie_secret = self._load_or_create_cookie_secret()
        self._groups: dict[str, dict[str, Any]] = {}
        self._primary_base_url: str = "https://api.cloverframework.com"
        self._load_store_locked()

    def _load_or_create_cookie_secret(self) -> bytes:
        if self.cookie_secret_path.is_file():
            try:
                raw_hex = self.cookie_secret_path.read_text(encoding="utf-8").strip()
                if len(raw_hex) >= 64:
                    _chmod_0600_safe(self.cookie_secret_path)
                    return bytes.fromhex(raw_hex[:64])
            except (OSError, ValueError):
                pass
        secret_bytes = secrets.token_bytes(32)
        try:
            _atomic_write_text_0600(self.cookie_secret_path, secret_bytes.hex())
        except OSError:
            pass
        return secret_bytes

    @staticmethod
    def _hash_capability(cap_secret: str) -> str:
        return hashlib.sha256(cap_secret.encode("utf-8")).hexdigest()

    def _mint_capability_and_code_locked(self) -> tuple[str, str, str]:
        cap_secret = f"cap_{secrets.token_hex(16)}"
        cap_hash = self._hash_capability(cap_secret)
        existing_codes = {str(g.get("join_code") or "") for g in self._groups.values()}
        join_code = ""
        for _ in range(32):
            cand = "".join(secrets.choice(_JOIN_CODE_ALPHABET) for _ in range(8))
            if cand not in existing_codes:
                join_code = cand
                break
        if not join_code:
            join_code = "".join(secrets.choice(_JOIN_CODE_ALPHABET) for _ in range(8))
        return cap_secret, cap_hash, join_code

    def _load_store_locked(self) -> None:
        with self._lock:
            if not self.store_path.is_file():
                self._groups = {}
                return
            try:
                raw = json.loads(self.store_path.read_text(encoding="utf-8"))
                groups_in = raw.get("groups") if isinstance(raw, dict) else None
                if isinstance(groups_in, dict):
                    cleaned: dict[str, dict[str, Any]] = {}
                    for gid, gobj in groups_in.items():
                        if isinstance(gobj, dict) and GROUP_ID_RE.fullmatch(str(gid)):
                            cleaned[str(gid)] = gobj
                    self._groups = cleaned
                    _chmod_0600_safe(self.store_path)
            except (OSError, ValueError, json.JSONDecodeError):
                self._groups = {}

    def _save_store_locked(self) -> None:
        with self._lock:
            payload = {
                "version": 1,
                "updated_at": round(time.time(), 3),
                "groups": self._groups,
            }
            _atomic_write_text_0600(
                self.store_path,
                json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            )

    def _write_primary_invite_file_locked(self, group: dict[str, Any], base_url: str = "") -> str:
        eff_base = (base_url or self._primary_base_url or "https://api.cloverframework.com").strip().rstrip("/")
        if base_url:
            self._primary_base_url = eff_base
        invite_url = f"{eff_base}/g/{group['group_id']}#{group['invite_secret']}"
        try:
            _atomic_write_text_0600(self.primary_invite_path, invite_url + "\n")
        except OSError:
            pass
        return invite_url

    def mint_member_cookie(
        self,
        group_id: str,
        member_id: str,
        *,
        now_unix: int | None = None,
        ttl_seconds: int | None = None,
    ) -> str:
        ttl = self.SESSION_TTL_SECONDS if ttl_seconds is None else int(ttl_seconds)
        exp = int(time.time() if now_unix is None else now_unix) + ttl
        msg = f"clover_group_v1:{group_id}:{member_id}:{exp}".encode("ascii")
        sig = hmac.new(self._cookie_secret, msg, hashlib.sha256).hexdigest()
        return f"{group_id}.{member_id}.{exp}.{sig}"

    @staticmethod
    def _extract_raw_cookie_token(cookie_or_header: str, cookie_name: str) -> str:
        if not cookie_or_header:
            return ""
        raw_str = cookie_or_header.strip()
        if "=" not in raw_str and ";" not in raw_str:
            return raw_str
        jar = http.cookies.SimpleCookie()
        try:
            jar.load(raw_str)
            morsel = jar.get(cookie_name)
            if morsel is not None:
                return morsel.value.strip()
        except Exception:
            pass
        for part in raw_str.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                if k.strip() == cookie_name:
                    return v.strip().strip('"')
        return ""

    def verify_cookie(
        self,
        cookie_or_header: str,
        *,
        now_unix: int | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
        """Verify `clover_group_session` signature, expiration, AND active (`not revoked`) membership.

        Returns `(group_dict_or_none, member_dict_or_none, status_code)` where `status_code` is one of:
        `"ok"`, `"no_cookie"`, `"invalid_cookie"`, `"expired_cookie"`, `"group_not_found"`,
        `"member_not_found"`, `"member_revoked"`.
        """
        tok = self._extract_raw_cookie_token(cookie_or_header, self.COOKIE_NAME)
        if not tok:
            return None, None, "no_cookie"
        parts = tok.split(".")
        if len(parts) != 4:
            return None, None, "invalid_cookie"
        gid, mid, exp_s, sig_s = parts
        if (
            not GROUP_ID_RE.fullmatch(gid)
            or not MEMBER_ID_RE.fullmatch(mid)
            or not exp_s.isdigit()
            or not re.fullmatch(r"[0-9a-f]{64}", sig_s)
        ):
            return None, None, "invalid_cookie"
        exp_i = int(exp_s)
        now_i = int(time.time() if now_unix is None else now_unix)
        expected_sig = hmac.new(
            self._cookie_secret,
            f"clover_group_v1:{gid}:{mid}:{exp_i}".encode("ascii"),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(sig_s, expected_sig):
            return None, None, "invalid_cookie"
        if exp_i < now_i:
            return None, None, "expired_cookie"

        with self._lock:
            grp = self._groups.get(gid)
            if grp is None:
                return None, None, "group_not_found"
            members = grp.get("members") or {}
            mem = members.get(mid)
            if not isinstance(mem, dict):
                return None, None, "member_not_found"
            if bool(mem.get("revoked", False)):
                return None, None, "member_revoked"
            return copy.deepcopy(grp), copy.deepcopy(mem), "ok"

    def is_member_active(self, group_id: str, member_id: str) -> bool:
        with self._lock:
            grp = self._groups.get(group_id)
            if grp is None:
                return False
            mem = (grp.get("members") or {}).get(member_id)
            return bool(isinstance(mem, dict) and not mem.get("revoked", False))

    def is_auto_seeded_group(self, group_id: str) -> bool:
        if not group_id:
            return False
        with self._lock:
            grp = self._groups.get(group_id)
            return bool(grp is not None and grp.get("is_auto_seeded", False))

    def get_group(self, group_id: str) -> dict[str, Any] | None:
        with self._lock:
            grp = self._groups.get(group_id)
            return copy.deepcopy(grp) if grp is not None else None

    def get_primary_auto_seeded_group(self) -> dict[str, Any] | None:
        with self._lock:
            for grp in self._groups.values():
                if grp.get("is_auto_seeded", False):
                    return copy.deepcopy(grp)
            return None

    def mint_visitor_token(self, *, now_unix: int | None = None, visitor_id: str = "") -> str:
        vid = visitor_id if VISITOR_ID_RE.fullmatch(visitor_id) else f"g_{secrets.token_hex(8)}"
        exp = int(time.time() if now_unix is None else now_unix) + 86400
        sig = hmac.new(
            self._cookie_secret,
            f"clover_visitor_v1:{vid}:{exp}".encode("ascii"),
            hashlib.sha256,
        ).hexdigest()
        return f"{vid}.{exp}.{sig}"

    def extract_or_mint_visitor_id(self, cookie_header: str) -> tuple[str, str]:
        """Return `(visitor_id, new_cookie_token_if_minted)` for ungrouped public visitors."""
        tok = self._extract_raw_cookie_token(cookie_header, VISITOR_COOKIE_NAME)
        if tok:
            parts = tok.split(".")
            now_i = int(time.time())
            if len(parts) == 3:
                vid, exp_s, sig_s = parts
                if VISITOR_ID_RE.fullmatch(vid) and exp_s.isdigit() and int(exp_s) >= now_i:
                    exp_sig = hmac.new(
                        self._cookie_secret,
                        f"clover_visitor_v1:{vid}:{int(exp_s)}".encode("ascii"),
                        hashlib.sha256,
                    ).hexdigest()
                    if hmac.compare_digest(sig_s, exp_sig):
                        return vid, ""
        fresh = self.mint_visitor_token()
        return fresh.split(".", 1)[0], fresh

    def create_group(
        self,
        name: str,
        owner_name: str,
        *,
        ssh_target: str = "",
        is_auto_seeded: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any], str]:
        clean_group_name = _clean_display_name(name, "Primary GPU Group" if is_auto_seeded else "GPU Group", max_len=64)
        clean_owner_name = _clean_display_name(owner_name, "Owner", max_len=48)
        now_f = round(time.time(), 3)

        with self._lock:
            group_id = ""
            for _ in range(32):
                cand_gid = f"grp_{secrets.token_hex(6)}"
                if cand_gid not in self._groups:
                    group_id = cand_gid
                    break
            if not group_id:
                group_id = f"grp_{secrets.token_hex(6)}"

            member_id = f"mem_{secrets.token_hex(6)}"
            cap_secret, cap_hash, join_code = self._mint_capability_and_code_locked()
            owner_member: dict[str, Any] = {
                "member_id": member_id,
                "name": clean_owner_name,
                "role": "owner",
                "created_at": now_f,
                "revoked": False,
            }
            group_obj: dict[str, Any] = {
                "group_id": group_id,
                "name": clean_group_name,
                "ssh_target": str(ssh_target or "").strip()[:160],
                "is_auto_seeded": bool(is_auto_seeded),
                "invite_secret": cap_secret,
                "invite_secret_hash": cap_hash,
                "join_code": join_code,
                "created_at": now_f,
                "updated_at": now_f,
                "members": {member_id: owner_member},
            }
            self._groups[group_id] = group_obj
            self._save_store_locked()
            if is_auto_seeded:
                self._write_primary_invite_file_locked(group_obj)
            cookie_tok = self.mint_member_cookie(group_id, member_id)
            return copy.deepcopy(group_obj), copy.deepcopy(owner_member), cookie_tok

    def ensure_auto_seeded_primary_group(
        self,
        ssh_target: str = "",
        *,
        base_url: str = "https://api.cloverframework.com",
        group_name: str = "Primary GPU Group",
        owner_name: str = "Owner",
    ) -> tuple[dict[str, Any], dict[str, Any], str, str]:
        """Idempotently ensure Group #1 (`is_auto_seeded=True`) exists and write `primary_group_invite.txt` (`0600`).

        Returns `(group_dict, owner_member_dict, owner_cookie_token, invite_url)`.
        """
        clean_ssh = str(ssh_target or "").strip()[:160]
        with self._lock:
            if base_url:
                self._primary_base_url = base_url.strip().rstrip("/")
            existing: dict[str, Any] | None = None
            for grp in self._groups.values():
                if grp.get("is_auto_seeded", False):
                    existing = grp
                    break
            if existing is None:
                grp_new, owner_mem, cookie_tok = self.create_group(
                    group_name,
                    owner_name,
                    ssh_target=clean_ssh,
                    is_auto_seeded=True,
                )
                invite_url = self._write_primary_invite_file_locked(grp_new, base_url=base_url)
                return grp_new, owner_mem, cookie_tok, invite_url

            changed = False
            if clean_ssh and existing.get("ssh_target") != clean_ssh:
                existing["ssh_target"] = clean_ssh
                existing["updated_at"] = round(time.time(), 3)
                changed = True

            members = existing.setdefault("members", {})
            owner_mem_found: dict[str, Any] | None = None
            for m in members.values():
                if isinstance(m, dict) and m.get("role") == "owner" and not m.get("revoked", False):
                    owner_mem_found = m
                    break
            if owner_mem_found is None:
                mid = f"mem_{secrets.token_hex(6)}"
                owner_mem_found = {
                    "member_id": mid,
                    "name": _clean_display_name(owner_name, "Owner", max_len=48),
                    "role": "owner",
                    "created_at": round(time.time(), 3),
                    "revoked": False,
                }
                members[mid] = owner_mem_found
                changed = True

            if changed:
                self._save_store_locked()
            invite_url = self._write_primary_invite_file_locked(existing, base_url=base_url)
            cookie_tok = self.mint_member_cookie(existing["group_id"], owner_mem_found["member_id"])
            return copy.deepcopy(existing), copy.deepcopy(owner_mem_found), cookie_tok, invite_url

    def join_group_by_capability(
        self,
        group_id: str,
        cap_secret: str,
        member_name: str,
        *,
        existing_member_id: str = "",
    ) -> tuple[dict[str, Any], dict[str, Any], str]:
        clean_gid = str(group_id or "").strip().lower()
        clean_cap = str(cap_secret or "").strip().lstrip("#").strip().lower()
        if not GROUP_ID_RE.fullmatch(clean_gid) or not CAP_SECRET_RE.fullmatch(clean_cap):
            raise PermissionError("Invalid group invite link.")
        clean_name = _clean_display_name(member_name, "Member", max_len=48)
        cand_hash = self._hash_capability(clean_cap)

        with self._lock:
            grp = self._groups.get(clean_gid)
            if grp is None:
                raise PermissionError("Group room not found or invite link expired.")
            stored_hash = str(grp.get("invite_secret_hash") or "")
            stored_cap = str(grp.get("invite_secret") or "")
            valid_cap = (
                hmac.compare_digest(cand_hash, stored_hash)
                if stored_hash
                else hmac.compare_digest(clean_cap, stored_cap)
            )
            if not valid_cap:
                raise PermissionError("Invite link is invalid or has been rotated by the group owner.")

            members = grp.setdefault("members", {})
            if existing_member_id and MEMBER_ID_RE.fullmatch(existing_member_id):
                ex_mem = members.get(existing_member_id)
                if isinstance(ex_mem, dict) and not ex_mem.get("revoked", False):
                    if member_name and str(member_name).strip():
                        ex_mem["name"] = clean_name
                        grp["updated_at"] = round(time.time(), 3)
                        self._save_store_locked()
                    tok = self.mint_member_cookie(clean_gid, existing_member_id)
                    return copy.deepcopy(grp), copy.deepcopy(ex_mem), tok

            new_mid = ""
            for _ in range(32):
                cand_mid = f"mem_{secrets.token_hex(6)}"
                if cand_mid not in members:
                    new_mid = cand_mid
                    break
            if not new_mid:
                new_mid = f"mem_{secrets.token_hex(6)}"
            now_f = round(time.time(), 3)
            member_obj: dict[str, Any] = {
                "member_id": new_mid,
                "name": clean_name,
                "role": "member",
                "created_at": now_f,
                "revoked": False,
            }
            members[new_mid] = member_obj
            grp["updated_at"] = now_f
            self._save_store_locked()
            cookie_tok = self.mint_member_cookie(clean_gid, new_mid)
            return copy.deepcopy(grp), copy.deepcopy(member_obj), cookie_tok

    def join_group_by_code(
        self,
        join_code: str,
        member_name: str,
        *,
        client_ip: str = "unknown",
        group_id: str = "",
        existing_member_id: str = "",
    ) -> tuple[dict[str, Any], dict[str, Any], str]:
        ip_key = (client_ip or "unknown").strip()[:64] or "unknown"
        now_m = time.monotonic()
        with self._lock:
            recent = [t for t in self._failed_code_by_ip.get(ip_key, []) if (now_m - t) < self.JOIN_CODE_WINDOW_SECONDS]
            if len(recent) >= self.MAX_JOIN_CODE_TRIES:
                self._failed_code_by_ip[ip_key] = recent
                raise RuntimeError("Too many failed join code attempts. Please wait 10 minutes or use the full invite link.")

            norm_code = _normalize_join_code(join_code)
            matched_grp: dict[str, Any] | None = None
            if len(norm_code) == 8:
                for gid_k, g_cand in self._groups.items():
                    if group_id and gid_k != group_id:
                        continue
                    g_code = _normalize_join_code(str(g_cand.get("join_code") or ""))
                    if g_code and hmac.compare_digest(norm_code, g_code):
                        matched_grp = g_cand
                        break

            if matched_grp is None:
                recent.append(now_m)
                self._failed_code_by_ip[ip_key] = recent
                raise PermissionError("Invalid group join code.")

            self._failed_code_by_ip.pop(ip_key, None)
            return self.join_group_by_capability(
                matched_grp["group_id"],
                matched_grp["invite_secret"],
                member_name,
                existing_member_id=existing_member_id,
            )

    def rotate_invite(self, group_id: str, requester_member_id: str) -> dict[str, Any]:
        with self._lock:
            grp = self._groups.get(group_id)
            if grp is None:
                raise KeyError("Group room not found.")
            members = grp.get("members") or {}
            req_mem = members.get(requester_member_id)
            if not isinstance(req_mem, dict) or req_mem.get("revoked", False) or req_mem.get("role") != "owner":
                raise PermissionError("Only an active group owner can rotate the invite link.")
            new_cap, new_hash, new_code = self._mint_capability_and_code_locked()
            grp["invite_secret"] = new_cap
            grp["invite_secret_hash"] = new_hash
            grp["join_code"] = new_code
            grp["updated_at"] = round(time.time(), 3)
            self._save_store_locked()
            if grp.get("is_auto_seeded", False):
                self._write_primary_invite_file_locked(grp)
            return {
                "group_id": group_id,
                "invite_secret": new_cap,
                "join_code": new_code,
                "invite_path": f"/g/{group_id}#{new_cap}",
            }

    def revoke_member(self, group_id: str, requester_member_id: str, target_member_id: str) -> bool:
        clean_target = str(target_member_id or "").strip()
        if not clean_target:
            raise ValueError("member_id is required.")
        with self._lock:
            grp = self._groups.get(group_id)
            if grp is None:
                raise KeyError("Group room not found.")
            members = grp.get("members") or {}
            req_mem = members.get(requester_member_id)
            if not isinstance(req_mem, dict) or req_mem.get("revoked", False) or req_mem.get("role") != "owner":
                raise PermissionError("Only an active group owner can revoke members.")
            if clean_target == requester_member_id:
                raise ValueError("Group owner cannot revoke their own membership.")
            target_mem = members.get(clean_target)
            if not isinstance(target_mem, dict):
                return False
            if target_mem.get("role") == "owner":
                raise PermissionError("Cannot revoke another group owner.")
            target_mem["revoked"] = True
            target_mem["revoked_at"] = round(time.time(), 3)
            # Rotate invite_secret + join_code atomically so the revoked member cannot rejoin with their old saved link/code!
            new_cap, new_hash, new_code = self._mint_capability_and_code_locked()
            grp["invite_secret"] = new_cap
            grp["invite_secret_hash"] = new_hash
            grp["join_code"] = new_code
            grp["updated_at"] = round(time.time(), 3)
            self._save_store_locked()
            if grp.get("is_auto_seeded", False):
                self._write_primary_invite_file_locked(grp)
            return True

    def update_group_ssh_target(self, group_id: str, ssh_target: str) -> None:
        clean_ssh = str(ssh_target or "").strip()[:160]
        if not clean_ssh or not GROUP_ID_RE.fullmatch(str(group_id or "")):
            return
        with self._lock:
            grp = self._groups.get(group_id)
            if grp is not None and grp.get("ssh_target") != clean_ssh:
                grp["ssh_target"] = clean_ssh
                grp["updated_at"] = round(time.time(), 3)
                self._save_store_locked()

    @staticmethod
    def format_group_info(group: dict[str, Any], viewer_member: dict[str, Any]) -> dict[str, Any]:
        gid = str(group.get("group_id") or "")
        cap = str(group.get("invite_secret") or "")
        members_dict = group.get("members") or {}
        active_members = sorted(
            [
                {
                    "member_id": str(m.get("member_id") or ""),
                    "name": str(m.get("name") or "Member"),
                    "role": str(m.get("role") or "member"),
                    "created_at": float(m.get("created_at") or 0.0),
                }
                for m in members_dict.values()
                if isinstance(m, dict) and not m.get("revoked", False)
            ],
            key=lambda item: (0 if item["role"] == "owner" else 1, item["created_at"]),
        )
        return {
            "group_id": gid,
            "name": str(group.get("name") or "GPU Group"),
            "ssh_target": str(group.get("ssh_target") or ""),
            "is_auto_seeded": bool(group.get("is_auto_seeded", False)),
            "role": str(viewer_member.get("role") or "member"),
            "member_id": str(viewer_member.get("member_id") or ""),
            "member_name": str(viewer_member.get("name") or "Member"),
            "join_code": str(group.get("join_code") or ""),
            "invite_secret": cap,
            "invite_path": f"/g/{gid}#{cap}" if (gid and cap) else "",
            "members": active_members,
        }
