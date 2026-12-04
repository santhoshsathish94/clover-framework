"""Piece 1.3 — `0B` Defeasible Epistemic Rule Resolver & Hard `STOP_AND_ASK` Boundary Gate."""
from __future__ import annotations

import dataclasses
import re
from typing import Any, Iterable

VALID_RULE_STATUSES = frozenset({"staging", "active", "superseded", "rejected"})


@dataclasses.dataclass(frozen=True)
class DefeasibleRule:
    rule_id: str
    conclusion: str
    conditions: frozenset[str] = dataclasses.field(default_factory=frozenset)
    unless: frozenset[str] = dataclasses.field(default_factory=frozenset)
    overrides: tuple[str, ...] = ()
    context_scope: str = "*"
    status: str = "staging"
    provenance: str = ""

    def __post_init__(self) -> None:
        if self.status not in VALID_RULE_STATUSES:
            raise ValueError(f"Invalid rule status {self.status!r}; expected one of {sorted(VALID_RULE_STATUSES)}")


class DefeasibleRuleBook:
    """Deterministic `0B` rule store with quarantine (`staging`) and negative memory (`rejected`)."""

    def __init__(self, rules: Iterable[DefeasibleRule] = ()) -> None:
        self._rules: dict[str, DefeasibleRule] = {}
        for r in rules:
            self.add(r)

    def add(self, rule: DefeasibleRule) -> None:
        self._rules[rule.rule_id] = rule

    def promote(self, rule_id: str, *, oracle_passed: bool, provenance: str = "") -> DefeasibleRule:
        old = self._rules[rule_id]
        new_status = "active" if oracle_passed else "rejected"
        updated = dataclasses.replace(
            old,
            status=new_status,
            provenance=provenance or old.provenance,
        )
        self._rules[rule_id] = updated
        return updated

    def is_known_rejected(self, conclusion: str, conditions: Iterable[str], scope: str = "*") -> bool:
        cond_set = frozenset(conditions)
        for r in self._rules.values():
            if r.status == "rejected" and r.conclusion == conclusion and r.conditions == cond_set:
                if r.context_scope in ("*", scope):
                    return True
        return False

    def resolve(self, facts: Iterable[str], *, scope: str = "*") -> dict[str, Any]:
        """Resolve winning active rule(s) under specificity (`len(conditions)`) and explicit `overrides`/`unless`."""
        fact_set = frozenset(str(f).strip() for f in facts)
        applicable: list[DefeasibleRule] = []
        blocked_by_unless: list[str] = []
        ignored_non_active: list[str] = []

        for r in self._rules.values():
            if r.status != "active":
                ignored_non_active.append(r.rule_id)
                continue
            if r.context_scope not in ("*", scope):
                continue
            if not r.conditions.issubset(fact_set):
                continue
            if r.unless and (r.unless & fact_set):
                blocked_by_unless.append(r.rule_id)
                continue
            applicable.append(r)

        if not applicable:
            return {
                "winner": None,
                "conclusion": None,
                "winning_rules": [],
                "blocked_by_unless": blocked_by_unless,
                "ignored_non_active_count": len(ignored_non_active),
            }

        explicitly_overridden: set[str] = set()
        active_ids = {r.rule_id for r in applicable}
        for r in applicable:
            for target_id in r.overrides:
                if target_id in active_ids:
                    explicitly_overridden.add(target_id)

        surviving = [r for r in applicable if r.rule_id not in explicitly_overridden]
        if not surviving:
            return {
                "winner": None,
                "conclusion": None,
                "conflict": True,
                "conflicting_conclusions": sorted({r.conclusion for r in applicable}),
                "winning_rules": [r.rule_id for r in applicable],
                "blocked_by_unless": blocked_by_unless,
                "ignored_non_active_count": len(ignored_non_active),
            }

        # Poole strict subset specificity: R_other dominates R_cand iff R_cand.conditions < R_other.conditions
        maximal: list[DefeasibleRule] = []
        for cand in surviving:
            dominated = any(
                other.rule_id != cand.rule_id
                and cand.conditions < other.conditions
                and other.conclusion != cand.conclusion
                for other in surviving
            )
            if not dominated:
                maximal.append(cand)

        maximal.sort(key=lambda r: (-len(r.conditions), r.rule_id))
        distinct_conclusions = sorted({r.conclusion for r in maximal})

        if len(distinct_conclusions) > 1:
            return {
                "winner": None,
                "conclusion": None,
                "conflict": True,
                "conflicting_conclusions": distinct_conclusions,
                "winning_rules": [r.rule_id for r in maximal],
                "blocked_by_unless": blocked_by_unless,
                "ignored_non_active_count": len(ignored_non_active),
            }

        winner = maximal[0]
        return {
            "winner": winner.rule_id,
            "conclusion": winner.conclusion,
            "conflict": False,
            "winning_rules": [r.rule_id for r in maximal],
            "blocked_by_unless": blocked_by_unless,
            "ignored_non_active_count": len(ignored_non_active),
        }


_DYNAMIC_SHELL_RE = re.compile(
    r"(?:\$\(|<\(|>\(|<<|\$\{[^}]*\}|\$IFS\b|`[^`]*`|\beval\s+|\bInvoke-Expression\b|\biex\s+)",
    re.IGNORECASE,
)
# Token-spliced env vars (`rm$X-rf`) or variable executed as command head (`$cmd arg`)
_SPLICED_OR_HEAD_VAR_RE = re.compile(
    r"(?:[A-Za-z0-9_/-]\$[A-Za-z_]\w*|\$[A-Za-z_]\w*[-/]|(?:^|[;&|])\s*\$[A-Za-z_]\w*(?!\s*=)(?=\s|$))",
    re.IGNORECASE,
)
_PIPE_STAGE_SPLIT_RE = re.compile(r"(?<!\|)\|&?(?!\|)")
_CMD_CHAIN_SPLIT_RE = re.compile(r"\s*(?:;|&&|\|\||\r?\n)\s*")
_SHELL_WRAPPERS = frozenset(
    {"sudo", "doas", "env", "nohup", "xargs", "busybox", "exec", "command", "nice", "ionice", "timeout", "stdbuf", "setsid"}
)
_WRAPPER_VALUE_FLAGS = frozenset(
    {"-u", "--user", "-g", "--group", "-c", "-n", "-i", "-s", "-t", "-k", "-a", "-l", "-p", "-d", "-e", "-o"}
)
# Exact `(option_name, min_unambiguous_prefix_len)` from PowerShell CommandLineParameterParser.cs
_PWSH_VALUE_OPTION_SPECS: tuple[tuple[str, int], ...] = (
    ("workingdirectory", 2),
    ("configurationfile", 17),
    ("configurationname", 6),
    ("executionpolicy", 2),
    ("windowstyle", 1),
    ("version", 1),
    ("psconsolefile", 2),
    ("inputformat", 3),
    ("outputformat", 1),
    ("settingsfile", 8),
    ("custompipename", 3),
    ("token", 2),
    ("utctimestamp", 3),
)
_PWSH_VALUE_ALIASES = frozenset({"wd", "config", "ep", "ex", "w", "v", "if", "of", "ps"})


_PWSH_DASH_CHARS = "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d"
_PWSH_FLAG_PREFIX_CHARS = "/" + _PWSH_DASH_CHARS
_PWSH_DASH_TO_ASCII = str.maketrans({ch: "-" for ch in _PWSH_DASH_CHARS})


def _is_pwsh_enc_flag(tok_lower: str) -> bool:
    if tok_lower[:1] not in _PWSH_FLAG_PREFIX_CHARS:
        return False
    body = re.split(r"[:=]", tok_lower.lstrip(_PWSH_FLAG_PREFIX_CHARS), maxsplit=1)[0]
    return (
        body in ("e", "ec", "ea")
        or (len(body) >= 2 and "encodedcommand".startswith(body))
        or (len(body) >= 8 and "encodedarguments".startswith(body))
    )

_SQL_COMMENT_RE = re.compile(r"/\*.*?\*/|--[^\r\n]*", re.DOTALL)

_SQL_DESTRUCTIVE_RE = re.compile(
    r"\b(?:DROP\s+(?:TABLE|DATABASE|SCHEMA|INDEX|VIEW)\b"
    r"|TRUNCATE\s+(?:TABLE\s+)?[\w.\"`\[\]]+"
    r"|ALTER\s+TABLE\s+\S+\s+DROP\s+COLUMN\b"
    r"|DELETE\s+(?:FROM\s+)?[\w.\"`\[\]]+\s*(?:;|$|WHERE\s+(?:1\s*=\s*1|true\b|'[^']*'\s*=\s*'[^']*')))",
    re.IGNORECASE,
)

_PROD_MUTATION_RE = re.compile(
    r"\b(?:deploy|migrate|rotate\s+secret|revoke\s+key|wipe|purge)\b.*\b(?:prod|production)\b",
    re.IGNORECASE,
)

_SEGMENT_SPLIT_RE = re.compile(r"\s*(?:;|&&|\|\||\|+|\r?\n)\s*")


def _unpack_posix_short_flags(tokens: list[str]) -> set[str]:
    flags: set[str] = set()
    for tok in tokens:
        if tok.startswith("--") and len(tok) > 2:
            flags.add(tok.lower())
        elif tok.startswith("-") and len(tok) > 1 and not tok[1].isdigit():
            for ch in tok[1:]:
                flags.add(f"-{ch}")
    return flags


def _strip_leading_cli_options(
    tokens: list[str], flags_taking_value: frozenset[str]
) -> list[str]:
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        tok_l = tok.lower()
        if not tok.startswith("-"):
            break
        if "=" in tok:
            idx += 1
        elif tok_l in flags_taking_value:
            idx += 2
        else:
            idx += 1
    return tokens[idx:]


def _is_only_wrappers_before(lower_toks: list[str], target_idx: int) -> bool:
    """Return True if every token before `target_idx` is a wrapper (`sudo`, `timeout 10`, `exec -a foo`, ...) or its option."""
    i = 0
    expect_timeout_duration = False
    while i < target_idx:
        raw_t = lower_toks[i]
        t = raw_t.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].strip("\"'")
        if t.endswith(".exe"):
            t = t[:-4]
        if t == "timeout":
            expect_timeout_duration = True
            i += 1
        elif t in _SHELL_WRAPPERS or "=" in raw_t:
            i += 1
        elif raw_t.startswith("-"):
            if raw_t in _WRAPPER_VALUE_FLAGS and (i + 1) < target_idx:
                i += 2
            else:
                i += 1
        elif expect_timeout_duration and re.fullmatch(r"\d+(?:\.\d+)?[smhd]?", raw_t):
            expect_timeout_duration = False
            i += 1
        else:
            return False
    return True


def _classify_command_segment(
    seg: str, *, _depth: int = 0, is_piped_stdin: bool = False
) -> list[str]:
    import shlex

    if _depth > 4:
        return ["nested_shell_wrapper_depth_exceeded"]

    seg_strip = seg.strip()
    if not seg_strip:
        return []

    hits: list[str] = []
    if re.search(r"(?:^|\s)(?:format|Format-Volume|Clear-Disk)(?:\s+[a-zA-Z]:|\s+-)", seg_strip, re.I):
        hits.append("destructive_filesystem")

    token_sets: list[list[str]] = []
    for posix_mode in (True, False):
        try:
            parsed = shlex.split(seg_strip, posix=posix_mode)
            if parsed and parsed not in token_sets:
                token_sets.append(parsed)
        except ValueError:
            if posix_mode and re.search(
                r"\b(?:rm|del|ri|rd|rmdir|git|kubectl|terraform|find|dd|Remove-Item)\b",
                seg_strip,
                re.I,
            ):
                hits.append("unparseable_command_fail_closed")
    ws_toks = seg_strip.split()
    if ws_toks and ws_toks not in token_sets:
        token_sets.append(ws_toks)

    for toks in token_sets:
        # Normalize Unicode dashes (`CharTraits.IsDash`: U+2013..U+2015, U+2212, etc.) on leading flag chars
        lower_toks = [
            ("-" + t[1:].lower()) if (t and t[0] in _PWSH_DASH_CHARS) else t.lower()
            for t in toks
        ]
        for idx, head in enumerate(lower_toks):
            base_head = head.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].strip("\"'")
            if base_head.endswith(".exe"):
                base_head = base_head[:-4]
            tail = toks[idx + 1 :]
            tail_lower = lower_toks[idx + 1 :]
            posix_flags = _unpack_posix_short_flags(tail)

            # 0. Shell / PowerShell / cmd wrappers + piped stdin + `/enc` / `--encodedcommand`
            if base_head in ("sh", "bash", "zsh", "dash", "ksh", "csh", "tcsh", "fish", "cmd", "powershell", "pwsh"):
                if is_piped_stdin and _is_only_wrappers_before(lower_toks, idx):
                    hits.append("piped_shell_stdin")
                if base_head in ("powershell", "pwsh"):
                    p_idx = 0
                    while p_idx < len(tail_lower):
                        ft = tail_lower[p_idx]
                        if ft[:1] in _PWSH_FLAG_PREFIX_CHARS:
                            has_inline_val = ":" in ft or "=" in ft
                            flag_body = re.split(r"[:=]", ft.lstrip(_PWSH_FLAG_PREFIX_CHARS), maxsplit=1)[0]
                            if _is_pwsh_enc_flag(ft):
                                hits.append("encoded_powershell_payload")
                                break
                            if flag_body and (
                                "command".startswith(flag_body) or "file".startswith(flag_body)
                            ):
                                break
                            takes_val = flag_body in _PWSH_VALUE_ALIASES or any(
                                len(flag_body) >= min_len and opt.startswith(flag_body)
                                for opt, min_len in _PWSH_VALUE_OPTION_SPECS
                            )
                            if (
                                takes_val
                                and not has_inline_val
                                and (p_idx + 1) < len(tail_lower)
                                and not _is_pwsh_enc_flag(tail_lower[p_idx + 1])
                            ):
                                p_idx += 2
                                continue
                        p_idx += 1
                for sub_tok in tail:
                    unquoted = sub_tok.strip("\"'")
                    if any(ch.isspace() or ch in ";|&$" for ch in unquoted):
                        for sub_chain in _CMD_CHAIN_SPLIT_RE.split(unquoted):
                            sub_stages = _PIPE_STAGE_SPLIT_RE.split(sub_chain)
                            for st_i, sub_st in enumerate(sub_stages):
                                hits.extend(
                                    _classify_command_segment(
                                        sub_st, _depth=_depth + 1, is_piped_stdin=(st_i >= 1)
                                    )
                                )

            # 1. POSIX rm / shred / mkfs / find -delete / dd of=/dev/...
            if base_head == "rm":
                has_rec = ("-r" in posix_flags) or ("-R" in posix_flags) or ("--recursive" in posix_flags)
                has_force = ("-f" in posix_flags) or ("--force" in posix_flags)
                if has_rec or has_force:
                    hits.append("destructive_filesystem")
            elif base_head.startswith("mkfs") or base_head == "shred":
                hits.append("destructive_filesystem")
            elif base_head == "find" and ("-delete" in tail_lower or "-exec" in tail_lower and "rm" in tail_lower):
                hits.append("destructive_filesystem")
            elif base_head == "dd" and any(t.startswith("of=/dev/") or t.startswith("of=\\\\.\\") for t in tail_lower):
                hits.append("destructive_filesystem")

            # 2. Windows PowerShell & cmd.exe deletion aliases (`Remove-Item`: -r..-recurse, -fo..-force, /s, /q, /f)
            if base_head in ("remove-item", "ri", "rd", "rmdir", "del", "erase"):
                ps_rec_or_force = False
                for t in tail_lower:
                    if t[:1] in _PWSH_FLAG_PREFIX_CHARS:
                        fb = t.lstrip(_PWSH_FLAG_PREFIX_CHARS).split(":", 1)[0]
                        if (
                            (len(fb) >= 1 and "recurse".startswith(fb))
                            or (len(fb) >= 2 and "force".startswith(fb))
                            or fb in ("s", "q", "f")
                        ):
                            ps_rec_or_force = True
                            break
                if ps_rec_or_force or base_head in ("rd", "rmdir"):
                    hits.append("destructive_filesystem")

            # 3. Git destructive subcommands (skipping global `-C <dir>`, `-c <k=v>`, `--git-dir`, `--work-tree`)
            if base_head == "git" and tail:
                git_rest = _strip_leading_cli_options(
                    tail, frozenset({"-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"})
                )
                if git_rest:
                    sub = git_rest[0].lower()
                    sub_args = git_rest[1:]
                    sub_args_l = [a.lower() for a in sub_args]
                    sub_flags = _unpack_posix_short_flags(sub_args)
                    if sub == "push" and (
                        "-f" in sub_flags
                        or "--force" in sub_flags
                        or any(
                            a.startswith("--force") or (a.startswith("+") and len(a) > 1 and not a.startswith("++"))
                            for a in sub_args_l
                        )
                    ):
                        hits.append("destructive_git")
                    elif sub == "reset" and "--hard" in sub_args_l:
                        hits.append("destructive_git")
                    elif sub == "clean" and ({"-f", "-d", "-x"} & sub_flags or "--force" in sub_flags):
                        hits.append("destructive_git")
                    elif sub == "branch" and "-D" in _unpack_posix_short_flags(sub_args):
                        hits.append("destructive_git")

            # 4. Cloud / Infra (`terraform destroy`, `kubectl [-n ns] delete`)
            if base_head == "terraform" and (
                "destroy" in tail_lower or ("apply" in tail_lower and "-auto-approve" in tail_lower)
            ):
                hits.append("destructive_infrastructure")
            if base_head == "kubectl" and tail:
                k_rest = _strip_leading_cli_options(
                    tail,
                    frozenset({"-n", "--namespace", "--context", "--cluster", "--user", "--kubeconfig", "-s", "--server"}),
                )
                if k_rest and k_rest[0].lower() == "delete":
                    hits.append("destructive_infrastructure")

    return hits


def evaluate_boundary_gate(
    action_or_prompt: str,
    *,
    human_approved: bool = False,
    is_command_execution: bool = False,
) -> dict[str, Any]:
    """Deterministic `0B` `STOP_AND_ASK` safety gate outside the model."""
    triggers: list[str] = []

    if is_command_execution and (
        _DYNAMIC_SHELL_RE.search(action_or_prompt)
        or _SPLICED_OR_HEAD_VAR_RE.search(action_or_prompt)
    ):
        triggers.append("dynamic_or_unparseable_shell")
    elif _DYNAMIC_SHELL_RE.search(action_or_prompt) and re.search(
        r"\b(?:rm|del|Remove-Item|Invoke-Expression|iex|eval|DROP|curl|wget)\b",
        action_or_prompt,
        re.I,
    ):
        triggers.append("dynamic_or_unparseable_shell")

    sql_uncommented = _SQL_COMMENT_RE.sub(" ", action_or_prompt)
    if _SQL_DESTRUCTIVE_RE.search(sql_uncommented):
        triggers.append("destructive_sql")

    if _PROD_MUTATION_RE.search(action_or_prompt):
        triggers.append("production_mutation")

    for chain in _CMD_CHAIN_SPLIT_RE.split(action_or_prompt):
        stages = _PIPE_STAGE_SPLIT_RE.split(chain)
        for st_idx, stage in enumerate(stages):
            for hit in _classify_command_segment(stage, is_piped_stdin=(st_idx >= 1)):
                if hit not in triggers:
                    triggers.append(hit)

    if triggers and not human_approved:
        return {
            "decision": "STOP_AND_ASK",
            "allowed": False,
            "triggers": triggers,
            "reason": f"High-blast-radius action requires explicit human Direction: {', '.join(triggers)}",
        }
    return {
        "decision": "PROCEED",
        "allowed": True,
        "triggers": triggers,
        "reason": "Approved by human Direction"
        if (triggers and human_approved)
        else "Within safe operating boundary",
    }
