#!/usr/bin/env python3
"""One-command Publisher for Public Clover HG Engine Templates on RunPod & Vast.ai.

Run locally with your own RunPod / Vast API keys when publishing or updating public marketplace templates
(keys are read ONLY from your local environment and NEVER stored in the repository or container!):

  # Publish public RunPod Pod Template -> prints shareable `https://console.runpod.io/deploy?template=...` URL:
  RUNPOD_API_KEY=... python3 cloud/register_cloud_templates.py --target runpod

  # Publish public Vast.ai Template -> prints shareable `https://cloud.vast.ai/?template_id=...` URL:
  VAST_API_KEY=... python3 cloud/register_cloud_templates.py --target vastai
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def publish_runpod(image: str) -> None:
    api_key = (os.environ.get("RUNPOD_API_KEY") or "").strip()
    if not api_key:
        raise SystemExit("Set RUNPOD_API_KEY in your environment to register the public RunPod template.")
    spec = json.loads((HERE / "runpod" / "pod-template.json").read_text(encoding="utf-8"))
    payload = {
        "name": spec["name"],
        "imageName": image,
        "category": "NVIDIA",
        "containerDiskInGb": spec["containerDiskInGb"],
        "volumeInGb": spec["volumeInGb"],
        "volumeMountPath": spec["volumeMountPath"],
        "ports": ["8000/http", "10200/tcp", "22/tcp"],
        "env": {item["key"]: item["value"] for item in spec["env"]},
        "isPublic": True,
        "isServerless": False,
        "readme": spec["readme"],
    }
    req = urllib.request.Request(
        "https://rest.runpod.io/v1/templates",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "User-Agent": "clover-hg-template"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        out = json.loads(r.read().decode("utf-8"))
    tid = out.get("id") or out.get("templateId")
    print(f"Published Public RunPod Template: id={tid}")
    print(f"1-Click Deploy URL: https://console.runpod.io/deploy?template={tid}")


def publish_vastai(image: str) -> None:
    spec = json.loads((HERE / "vastai" / "template.json").read_text(encoding="utf-8"))
    img_repo, _, img_tag = image.partition(":")
    img_tag = img_tag or "latest"
    cmd = [
        "vastai", "create", "template",
        "--name", spec["name"],
        "--image", img_repo,
        "--image_tag", img_tag,
        "--env", spec["env"],
        "--onstart-cmd", spec["onstart_cmd"],
        "--search_params", spec["recommended_search_params"],
        "--disk_space", str(spec["disk_space"]),
        "--desc", spec["desc"],
        "--ssh", "--direct", "--public",
    ]
    api_key = (os.environ.get("VAST_API_KEY") or "").strip()
    if api_key:
        cmd.extend(["--api-key", api_key])
    out = subprocess.check_output(cmd, text=True)
    print(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=("runpod", "vastai", "both"), required=True)
    ap.add_argument("--image", default="ghcr.io/santhoshsathish94/clover-hg-engine:latest")
    args = ap.parse_args()
    if args.target in ("runpod", "both"):
        publish_runpod(args.image)
    if args.target in ("vastai", "both"):
        publish_vastai(args.image)


if __name__ == "__main__":
    main()
