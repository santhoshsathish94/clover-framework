"""Validate all local site pages, navigation, versions and shared assets."""
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from urllib.parse import parse_qs, unquote, urlsplit


VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
        "meta", "param", "source", "track", "wbr", "use", "path"}


class Checker(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.errors = []
        self.ids = set()
        self.references = []
        self.navigation = []
        self.nav_count = 0
        self.in_nav = False
        self.nav_link = None
        self.footer = []
        self.foot_count = 0
        self.in_foot = False
        self.foot_link = None
        self.redirect = False
        self.standalone_app = False
        self.code_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("code", "pre", "script", "style"):
            self.code_depth += 1
        attributes = dict(attrs)
        if tag == "body" and "clover-app-body" in attributes.get("class", "").split():
            self.standalone_app = True
        if tag not in VOID:
            self.stack.append((tag, self.getpos()[0]))
        identity = attributes.get("id")
        if identity:
            if identity in self.ids:
                self.errors.append("duplicate id: " + identity)
            self.ids.add(identity)
        for name in ("href", "src"):
            if attributes.get(name):
                self.references.append(attributes[name])
        if tag == "meta" and attributes.get("http-equiv", "").lower() == "refresh":
            target = re.search(r"url\s*=\s*(.+)", attributes.get("content", ""), re.I)
            if target:
                self.redirect = True
                self.references.append(target.group(1).strip(" '\""))
        if tag == "nav" and "site-nav" in attributes.get("class", "").split():
            self.in_nav = True
            self.nav_count += 1
        if self.in_nav and tag == "a":
            self.nav_link = [attributes.get("href", ""), []]
        if tag == "footer" and "site-foot" in attributes.get("class", "").split():
            self.in_foot = True
            self.foot_count += 1
        if self.in_foot and tag == "a":
            self.foot_link = [attributes.get("href", ""), []]

    def handle_data(self, data):
        if self.nav_link is not None:
            self.nav_link[1].append(data)
        if self.foot_link is not None:
            self.foot_link[1].append(data)
        if self.code_depth == 0 and "**" in data:
            self.errors.append("line %d: unrendered Markdown '**' in HTML text" % self.getpos()[0])

    def handle_endtag(self, tag):
        if tag in ("code", "pre", "script", "style") and self.code_depth > 0:
            self.code_depth -= 1
        if tag == "a" and self.nav_link is not None:
            target, pieces = self.nav_link
            self.navigation.append((target, " ".join("".join(pieces).split())))
            self.nav_link = None
        if tag == "nav":
            self.in_nav = False
        if tag == "a" and self.foot_link is not None:
            target, pieces = self.foot_link
            self.footer.append((target, " ".join("".join(pieces).split())))
            self.foot_link = None
        if tag == "footer":
            self.in_foot = False
        if tag in VOID:
            return
        if not self.stack:
            self.errors.append("line %d: stray </%s>" % (self.getpos()[0], tag))
        elif self.stack[-1][0] != tag:
            self.errors.append("line %d: </%s> closes <%s> opened line %d"
                               % (self.getpos()[0], tag, self.stack[-1][0], self.stack[-1][1]))
            self.stack.pop()
        else:
            self.stack.pop()


def resolve_target(site, page, target):
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc:
        return None, parsed
    path = unquote(parsed.path)
    if not path:
        destination = page
    elif path.startswith("/"):
        destination = site / path.lstrip("/")
    else:
        destination = page.parent / path
    destination = destination.resolve()
    if destination.is_dir():
        destination /= "index.html"
    return destination, parsed


def check_site(root):
    root = Path(root).resolve()
    site = root / "site"
    version = (root / "VERSION").read_text(encoding="utf-8").strip()
    pages = {}
    errors = []
    signatures = {}
    foot_signatures = {}
    for page in sorted(site.rglob("*.html")):
        parser = Checker()
        parser.feed(page.read_text(encoding="utf-8"))
        parser.close()
        pages[page] = parser
        label = page.relative_to(site).as_posix()
        errors.extend(label + ": " + error for error in parser.errors)
        if parser.stack:
            errors.append(label + ": unclosed HTML tags")
        if not parser.redirect and not parser.standalone_app and parser.nav_count != 1:
            errors.append(label + ": expected one primary navigation")
        if parser.foot_count > 1:
            errors.append(label + ": expected at most one site-foot footer")
        if parser.nav_count:
            signature = []
            for target, text in parser.navigation:
                destination, parsed = resolve_target(site, page, target)
                normalized = str(destination) + "#" + parsed.fragment if destination else target
                signature.append((normalized, text))
            signatures[page] = signature
        if parser.foot_count:
            fsig = []
            for target, text in parser.footer:
                destination, parsed = resolve_target(site, page, target)
                normalized = str(destination) + "#" + parsed.fragment if destination else target
                fsig.append((normalized, text))
            foot_signatures[page] = fsig

    home = site / "index.html"
    if home not in pages:
        errors.append("missing site index.html")
    baseline = signatures.get(home, [])
    if not baseline:
        errors.append("home navigation is empty")
    for page, signature in signatures.items():
        if signature != baseline:
            errors.append(page.relative_to(site).as_posix() + ": navigation differs from home")
    foot_baseline = foot_signatures.get(home, [])
    if foot_baseline:
        for page, parser in pages.items():
            if not parser.redirect and not parser.standalone_app:
                if page not in foot_signatures:
                    errors.append(page.relative_to(site).as_posix() + ": missing site-foot footer")
                elif foot_signatures[page] != foot_baseline:
                    errors.append(page.relative_to(site).as_posix() + ": footer differs from home")

    for page, parser in pages.items():
        label = page.relative_to(site).as_posix()
        for target in parser.references:
            destination, parsed = resolve_target(site, page, target)
            if destination is None:
                continue
            if not destination.is_relative_to(site) or not destination.is_file():
                errors.append(label + ": missing or outside site: " + target)
                continue
            if parsed.fragment and destination in pages:
                if unquote(parsed.fragment) not in pages[destination].ids:
                    errors.append(label + ": dead anchor: " + target)
            if destination.suffix in (".css", ".js"):
                if parse_qs(parsed.query).get("v") != [version]:
                    errors.append(label + ": asset version must match VERSION: " + target)

    assets_checked = 0
    for copy in sorted((site / "assets").glob("*.svg")):
        candidates = list((root / "assets").rglob(copy.name))
        if len(candidates) > 1:
            errors.append("ambiguous canonical shared asset: " + copy.name)
        elif candidates:
            canonical = candidates[0]
            assets_checked += 1
            if canonical.read_bytes() != copy.read_bytes():
                errors.append("shared asset differs: " + copy.name)
        elif copy.name.startswith(("case-study-", "reference-")):
            errors.append("missing canonical shared asset: " + copy.name)

    # Guard against withheld public app/download directories or binary installers in public/release folders
    for forbidden_dir in ("clover-ai", "admin", "download"):
        if (site / forbidden_dir).exists():
            errors.append(f"forbidden public directory present in site/: {forbidden_dir}")
    checked_bin_roots = [
        p for p in (
            site,
            root / "download",
            root / "release",
            root / "clover-ai-system" / "mobile",
            root / "clover-ai-system" / "studio" / "studio" / "dist",
        )
        if p.is_dir()
    ]
    skip_parts = {".git", ".venv", "venv", "node_modules", "__pycache__", "build", ".gradle"}
    for scan_dir in checked_bin_roots:
        for bin_ext in ("*.apk", "*.aab", "*.msix", "*.msixupload", "*.exe"):
            for bad_bin in scan_dir.rglob(bin_ext):
                if not (skip_parts & set(bad_bin.parts)):
                    errors.append("withheld installer binary present in tree: " + bad_bin.relative_to(root).as_posix())

    # Validate raw.githubusercontent.com paths in site/llms.txt when present
    llms_txt = site / "llms.txt"
    if llms_txt.is_file():
        raw_pfx = "https://raw.githubusercontent.com/santhoshsathish94/clover-framework/main/"
        for m_url in re.finditer(r"https://raw\.githubusercontent\.com/santhoshsathish94/clover-framework/main/([^\s)\]]+)", llms_txt.read_text(encoding="utf-8")):
            rel_p = m_url.group(1)
            if not (root / rel_p).is_file():
                errors.append(f"llms.txt: missing repository file for {raw_pfx}{rel_p}")

    # Validate byte-exact parity for the 3-file universal kit across root and site/ mirrors
    for kit_name in ("AGENTS.md", "RULES.md", "CLOVER.md"):
        src_kit = root / kit_name
        dst_kit = site / kit_name
        if src_kit.is_file():
            if not dst_kit.is_file():
                errors.append(f"site/{kit_name}: missing mirror of root {kit_name}")
            elif src_kit.read_bytes() != dst_kit.read_bytes():
                errors.append(f"site/{kit_name}: differs from root {kit_name}")

    # Validate byte-exact parity between root AGENTS.md / RULES.md and site/getting-started/index.html copy payloads
    gs_html = site / "getting-started" / "index.html"
    if gs_html.is_file():
        gs_txt = gs_html.read_text(encoding="utf-8")
        for var_name, md_name in (("RAW_AGENTS_MD", "AGENTS.md"), ("RAW_RULES_MD", "RULES.md")):
            src_md = root / md_name
            if not src_md.is_file():
                continue
            m_raw = re.search(rf'var\s+{var_name}\s*=\s*("(?:\\.|[^"\\])*");', gs_txt)
            if not m_raw:
                errors.append(f"getting-started/index.html: missing {var_name} payload")
            else:
                try:
                    embedded = json.loads(m_raw.group(1)).replace("\r\n", "\n")
                    source_md = src_md.read_text(encoding="utf-8").replace("\r\n", "\n")
                    if embedded != source_md:
                        errors.append(f"getting-started/index.html: {var_name} differs from root {md_name}")
                except ValueError as exc:
                    errors.append(f"getting-started/index.html: invalid {var_name} JSON literal ({exc})")

    # Validate strict CSP script-src sha256 hashes (no unsafe-inline in script-src) on site/atlas/index.html
    atlas_html = site / "atlas" / "index.html"
    if atlas_html.is_file():
        import base64, hashlib
        at_txt = atlas_html.read_text(encoding="utf-8")
        m_csp = re.search(r'<meta\s+http-equiv="Content-Security-Policy"\s+content="([^"]+)"', at_txt)
        if not m_csp:
            errors.append("atlas/index.html: missing Content-Security-Policy meta tag")
        else:
            csp_val = m_csp.group(1)
            m_ss = re.search(r"script-src\s+([^;]+)", csp_val)
            if not m_ss or "'unsafe-inline'" in m_ss.group(1):
                errors.append("atlas/index.html: script-src must use sha256 hashes, not 'unsafe-inline'")
            else:
                inline_scripts = re.findall(r"<script>(.*?)</script>", at_txt, flags=re.S)
                for sc in inline_scripts:
                    digest = base64.b64encode(hashlib.sha256(sc.encode("utf-8")).digest()).decode("ascii")
                    if f"'sha256-{digest}'" not in m_ss.group(1):
                        errors.append(f"atlas/index.html: missing CSP script-src hash 'sha256-{digest}'")
                # Verify embedded app.js payload matches signed clover-science-atlas/docs/app.js SHA-256
                if len(inline_scripts) >= 2:
                    prefix = "\nwindow.CLOVER_ATLAS_BASE = 'https://santhoshsathish94.github.io/clover-science-atlas/';\n"
                    embedded_app = inline_scripts[1]
                    if embedded_app.startswith(prefix) and embedded_app.endswith("\n"):
                        embedded_app = embedded_app[len(prefix):-1]
                    app_sha = hashlib.sha256(embedded_app.encode("utf-8")).hexdigest()
                    expected_app_sha = "d99679bb1d328f18f57a18929de9781c276461ce109cd7fd5ccf65b5d61f5a49"
                    if app_sha != expected_app_sha:
                        errors.append(f"atlas/index.html: inline app.js sha256 {app_sha} != signed {expected_app_sha}")

    return {"pages": len(pages), "navigation_pages": len(signatures),
            "shared_assets": assets_checked, "errors": errors}


def main():
    report = check_site(Path(__file__).resolve().parents[1])
    print("pages checked        : %d" % report["pages"])
    print("navigation compared  : %d" % report["navigation_pages"])
    print("shared assets checked: %d" % report["shared_assets"])
    print("site errors          : %d" % len(report["errors"]))
    for error in report["errors"]:
        print("   " + error)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
