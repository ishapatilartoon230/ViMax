"""Collect a product's real brand assets from its official pages.

Given the product's website, Google Play listing or App Store listing, this
downloads what an ad needs to show the real product instead of an invented
one: the logo / app icon, store screenshots, the product's name, tagline and
brand colours. Files land in the ad's ``assets`` folder under names the
ad2video pipeline already understands (``logo.png``), store screenshots in a
``brand/`` subfolder, and ``brand.json`` describing where each came from.

Store screenshots are usually marketing banners (slogans, device frames,
landscape collages), so they are never dropped into the ad as they are. They
show what the real product looks like and can guide generated screens.

Only public pages are read, with plain HTTP requests (no login, no browser).
A website that links to its store listing is followed one hop, because the
store usually has the cleanest icon and screenshots.
"""

from __future__ import annotations

import io
import json
import logging
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, urljoin, urlparse

from PIL import Image

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
MAX_BYTES = 20 * 1024 * 1024
TIMEOUT = 25
BRAND_FILE = "brand.json"
SCREENS_DIR = "brand"  # store screenshots live here: reference material, not scene media

Fetch = Callable[[str], bytes]


def _http_get(url: str) -> bytes:
    import requests

    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"Only http(s) addresses can be read: {url}")
    with requests.get(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.8"}, timeout=TIMEOUT, stream=True) as response:
        response.raise_for_status()
        chunks, size = [], 0
        for chunk in response.iter_content(65536):
            size += len(chunk)
            if size > MAX_BYTES:
                raise ValueError(f"File is larger than {MAX_BYTES // (1024 * 1024)} MB: {url}")
            chunks.append(chunk)
    return b"".join(chunks)


class _PageParser(HTMLParser):
    """Pulls the brand-relevant tags out of a page without a DOM library."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: Dict[str, str] = {}
        self.links: List[Dict[str, str]] = []
        self.images: List[Dict[str, str]] = []
        self.anchors: List[str] = []
        self.json_ld: List[str] = []
        self.title = ""
        self._in_title = False
        self._in_json_ld = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        a = {key.lower(): (value or "") for key, value in attrs}
        if tag == "meta":
            key = (a.get("property") or a.get("name") or a.get("itemprop") or "").lower()
            if key and a.get("content") and key not in self.meta:
                self.meta[key] = a["content"].strip()
        elif tag == "link" and a.get("href"):
            self.links.append({"rel": a.get("rel", "").lower(), "href": a["href"], "sizes": a.get("sizes", "")})
        elif tag == "img":
            src = a.get("src") or a.get("data-src") or ""
            if not src and a.get("srcset"):
                src = a["srcset"].split(",")[0].strip().split(" ")[0]
            if src:
                self.images.append({"src": src, "hint": " ".join((a.get("alt", ""), a.get("class", ""), a.get("id", ""), src)).lower(), "alt": a.get("alt", "").lower()})
        elif tag == "a" and a.get("href"):
            self.anchors.append(a["href"])
        elif tag == "title":
            self._in_title = True
        elif tag == "script" and "ld+json" in a.get("type", "").lower():
            self._in_json_ld = True
            self.json_ld.append("")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag == "script":
            self._in_json_ld = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._in_json_ld and self.json_ld:
            self.json_ld[-1] += data


def _parse(html: bytes) -> _PageParser:
    parser = _PageParser()
    try:
        parser.feed(html.decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001 - a broken page still yields what was parsed so far
        logging.debug("page parse stopped early", exc_info=True)
    return parser


def _json_ld_values(blocks: List[str], key: str) -> List[str]:
    found: List[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            value = node.get(key)
            if isinstance(value, str):
                found.append(value)
            elif isinstance(value, dict) and isinstance(value.get("url"), str):
                found.append(value["url"])
            elif isinstance(value, list):
                found.extend(item for item in value if isinstance(item, str))
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    for block in blocks:
        try:
            walk(json.loads(block))
        except ValueError:
            continue
    return found


def _icon_size(sizes: str) -> int:
    match = re.search(r"(\d+)\s*x\s*(\d+)", sizes or "")
    return int(match.group(1)) if match else 0


def _play_resize(url: str, suffix: str) -> str:
    """Google Play image URLs carry their size after '='; ask for a large one."""
    return url.split("=")[0] + suffix


def _is_play(url: str) -> bool:
    return "play.google.com" in urlparse(url).netloc and "details" in url


def _is_app_store(url: str) -> bool:
    return "apps.apple.com" in urlparse(url).netloc or "itunes.apple.com" in urlparse(url).netloc


def _from_google_play(url: str, fetch: Fetch) -> Dict[str, Any]:
    page = _parse(fetch(url))
    icon, shots = "", []
    for image in page.images:
        if "googleusercontent.com" not in image["src"]:
            continue
        if "screenshot" in image["alt"]:
            shots.append(_play_resize(image["src"], "=w1080"))
        elif "icon" in image["alt"] and not icon:
            icon = _play_resize(image["src"], "=s512")
    if not icon and page.meta.get("og:image"):
        icon = _play_resize(page.meta["og:image"], "=s512")
    name = re.sub(r"\s*[-–]\s*Apps on Google Play\s*$", "", page.meta.get("og:title") or page.title).strip()
    return {
        "name": name,
        "tagline": (page.meta.get("og:description") or page.meta.get("description") or "").strip(),
        "logo_candidates": [icon] if icon else [],
        "screenshots": list(dict.fromkeys(shots)),
        "colors": [],
        "store_url": url,
    }


def _from_app_store(url: str, fetch: Fetch) -> Dict[str, Any]:
    match = re.search(r"id(\d{5,})", url) or re.search(r"[?&]id=(\d{5,})", url)
    if not match:
        return {}
    country = (re.search(r"apple\.com/([a-z]{2})/", url) or [None, "us"])[1]
    data = json.loads(fetch(f"https://itunes.apple.com/lookup?id={match.group(1)}&country={country}").decode("utf-8", "replace"))
    results = data.get("results") or []
    if not results:
        return {}
    app = results[0]
    def large(link: str, size: str) -> str:
        # App Store image URLs end in '<w>x<h>bb.<ext>'; the same file is served at any size.
        return re.sub(r"/\d+x\d+bb\.\w+$", f"/{size}bb.png", link)

    icon = large(app.get("artworkUrl512") or app.get("artworkUrl100") or "", "1024x1024")
    description = str(app.get("description") or "").strip().split("\n")[0]
    return {
        "name": str(app.get("trackName") or "").strip(),
        "tagline": description[:240],
        "logo_candidates": [icon] if icon else [],
        "screenshots": [large(link, "1242x2688") for link in (app.get("screenshotUrls") or app.get("ipadScreenshotUrls") or [])],
        "colors": [],
        "store_url": url,
    }


def _from_website(url: str, fetch: Fetch) -> Dict[str, Any]:
    page = _parse(fetch(url))
    candidates: List[str] = []
    candidates += _json_ld_values(page.json_ld, "logo")
    candidates += [image["src"] for image in page.images if "logo" in image["hint"]]
    icons = sorted((link for link in page.links if "apple-touch-icon" in link["rel"] or "icon" in link["rel"].split()), key=lambda link: ("apple-touch-icon" in link["rel"], _icon_size(link["sizes"])), reverse=True)
    candidates += [link["href"] for link in icons]
    if page.meta.get("og:image"):
        candidates.append(page.meta["og:image"])
    candidates.append("/favicon.ico")
    colors = [value for value in (page.meta.get("theme-color"), page.meta.get("msapplication-tilecolor")) if value and re.fullmatch(r"#[0-9a-fA-F]{3,8}", value.strip())]
    stores = [urljoin(url, href) for href in page.anchors if _is_play(urljoin(url, href)) or _is_app_store(urljoin(url, href))]
    return {
        "name": (page.meta.get("og:site_name") or page.meta.get("application-name") or page.meta.get("og:title") or page.title).strip(),
        "tagline": (page.meta.get("og:description") or page.meta.get("description") or "").strip(),
        "logo_candidates": [urljoin(url, item) for item in dict.fromkeys(candidates) if item and not item.startswith("data:")],
        "screenshots": [],
        "banner": urljoin(url, page.meta["og:image"]) if page.meta.get("og:image") else "",
        "colors": colors,
        "store_links": list(dict.fromkeys(stores)),
    }


def _open_image(data: bytes) -> Optional[Image.Image]:
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
        return image.convert("RGBA")
    except Exception:  # noqa: BLE001 - SVG and broken files are simply not usable here
        return None


def dominant_colors(image: Image.Image, count: int = 3) -> List[str]:
    """The most common saturated colours of an image as hex (ignores transparent and near-grey pixels)."""
    small = image.convert("RGBA").resize((64, 64))
    pixels = [(r, g, b) for r, g, b, a in small.getdata() if a > 128 and max(r, g, b) - min(r, g, b) > 40]
    if not pixels:
        return []
    buckets: Dict[tuple, List[tuple]] = {}
    for pixel in pixels:
        buckets.setdefault(tuple(channel // 40 for channel in pixel), []).append(pixel)
    top = sorted(buckets.values(), key=len, reverse=True)[:count]
    return ["#%02X%02X%02X" % tuple(sum(p[i] for p in group) // len(group) for i in range(3)) for group in top]


def collect_brand_assets(url: str, out_dir: str | Path, *, max_screenshots: int = 6, fetch: Optional[Fetch] = None) -> Dict[str, Any]:
    """Download logo, screenshots and brand facts for the product at ``url``.

    Returns the brand record that is also written to ``<out_dir>/brand.json``.
    Raises only when the first page itself cannot be read; individual files
    that fail are skipped and listed under ``skipped``.
    """
    fetch = fetch or _http_get
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    url = url.strip()
    if not re.match(r"^https?://", url):
        url = "https://" + url

    if _is_play(url):
        info = _from_google_play(url, fetch)
    elif _is_app_store(url):
        info = _from_app_store(url, fetch)
    else:
        info = _from_website(url, fetch)
        for store in info.get("store_links", [])[:2]:
            try:
                extra = _from_google_play(store, fetch) if _is_play(store) else _from_app_store(store, fetch)
            except Exception as exc:  # noqa: BLE001 - the store page is a bonus
                logging.info("store page %s not readable: %s", store, exc)
                continue
            info["screenshots"] = info.get("screenshots", []) + extra.get("screenshots", [])
            info["store_icon"] = info.get("store_icon") or (extra.get("logo_candidates") or [""])[0]
            info["name"] = info.get("name") or extra.get("name", "")
            info["tagline"] = info.get("tagline") or extra.get("tagline", "")

    record: Dict[str, Any] = {"source_url": url, "name": info.get("name", ""), "tagline": info.get("tagline", ""), "colors": list(info.get("colors", [])), "files": {}, "skipped": []}

    def save(source: str, name: str, min_side: int) -> Optional[Image.Image]:
        try:
            image = _open_image(fetch(source))
        except Exception as exc:  # noqa: BLE001
            record["skipped"].append(f"{source} ({exc})")
            return None
        if image is None or min(image.size) < min_side:
            record["skipped"].append(f"{source} (not a usable image{'' if image is None else f', only {image.width}x{image.height}'})")
            return None
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        image.save(out / name)
        record["files"][name] = source
        return image

    logo = None
    for candidate in info.get("logo_candidates", []):
        logo = save(candidate, "logo.png", 96)
        if logo is not None:
            break
    if info.get("store_icon"):
        icon = save(info["store_icon"], "logo.png" if logo is None else "app_icon.png", 96)
        logo = logo or icon
    if info.get("banner") and info["banner"] not in record["files"].values():
        save(info["banner"], "brand_banner.png", 300)
    for index, shot in enumerate(list(dict.fromkeys(info.get("screenshots", [])))[:max_screenshots], start=1):
        save(shot, f"{SCREENS_DIR}/screenshot_{index}.png", 300)
    if logo is not None:
        record["colors"] = list(dict.fromkeys(record["colors"] + dominant_colors(logo)))
    (out / BRAND_FILE).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def brand_context(assets_dir: str | Path) -> str:
    """Planner-facing summary of ``brand.json`` ('' when no brand kit was collected)."""
    try:
        record = json.loads((Path(assets_dir) / BRAND_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    lines = [f"Official brand kit collected from {record.get('source_url', 'the product page')}:"]
    if record.get("name"):
        lines.append(f"- Product name as published: {record['name']}")
    if record.get("tagline"):
        lines.append(f"- Published description: {record['tagline'][:240]}")
    if record.get("colors"):
        lines.append(f"- Brand colours: {', '.join(record['colors'][:4])}")
    files = sorted(record.get("files", {}))
    if "logo.png" in files:
        lines.append("- logo.png is the real logo. It is placed on the end card automatically; never use it as a scene's media and never describe it in a prompt.")
    shots = sum(1 for name in files if name.startswith(SCREENS_DIR + "/"))
    if shots:
        lines.append(f"- {shots} store screenshot(s) were collected as look references only. They are marketing images, not usable footage: plan app / game / product screens exactly as you would without them (generated, following the script). Do not write that real screens are used.")
    return "\n".join(lines)


def brand_screens(assets_dir: str | Path, limit: int = 2) -> List[str]:
    """Paths of the collected store screenshots (portrait ones first), for use as look references."""
    folder = Path(assets_dir) / SCREENS_DIR
    if not folder.is_dir():
        return []
    shots = []
    for path in sorted(folder.glob("screenshot_*.png")):
        try:
            with Image.open(path) as image:
                shots.append((image.width > image.height, path.name, str(path)))
        except OSError:
            continue
    return [path for _, _, path in sorted(shots)[:limit]]
