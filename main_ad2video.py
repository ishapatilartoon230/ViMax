"""CLI for the ad2video workflow: an ad / montage script -> a finished, edited video.

    python main_ad2video.py --script my_ad.txt --out .working_dir/my_ad
    python main_ad2video.py --script my_ad.txt --out .working_dir/my_ad --assets D:/brand/bidwhist
    python main_ad2video.py --script my_ad.txt --out .working_dir/my_ad --brand-url https://play.google.com/store/apps/details?id=...
    python main_ad2video.py --script my_ad.txt --out .working_dir/my_ad --video-url https://www.youtube.com/watch?v=...
    python main_ad2video.py --out .working_dir/my_ad --render-only     # re-render an existing plan

``--assets`` is a folder with anything you already have: logo, button art,
gameplay recording, app screenshots, photos, music, voice. Those files are
used where they fit; everything else is AI-generated. Models and keys come
from configs/agent.local.yaml (the same settings the agent chat uses).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate an ad / montage video from a script.")
    parser.add_argument("--script", default="", help="Path to the ad script text file.")
    parser.add_argument("--out", required=True, help="Working folder for this ad (plan, media, final_video.mp4).")
    parser.add_argument("--assets", default="", help="Folder with your own logo / footage / screenshots / music / voice.")
    parser.add_argument("--brand-url", default="", help="Official website, Google Play or App Store link of the product: its real logo, icon and screenshots are downloaded into the assets.")
    parser.add_argument("--video-url", default="", help="YouTube link (or a video file) of the real product / gameplay: the whole video is watched and its best moments are played on the phone screen of the scenes that show the product. A YouTube link written in --requirement is picked up too.")
    parser.add_argument("--requirement", default="", help="Extra instructions (e.g. effects to add, 'add captions').")
    parser.add_argument("--audience", default="", help="Who the ad is for, e.g. 'Black American women 55+, lifelong Bid Whist players'. Inferred from the script when omitted.")
    parser.add_argument("--plan-only", action="store_true", help="Write ad_plan.json and stop (no generation).")
    parser.add_argument("--render-only", action="store_true", help="Render the existing ad_plan.json.")
    args = parser.parse_args()

    from agent_runtime.vimax_adapters import _build_chat_model, _build_image_generator, _build_tts, _build_video_generator
    from pipelines.ad2video_pipeline import Ad2VideoPipeline, load_ad_config, load_ad_skills
    from utils.render_geometry import resolve_render_geometry
    from utils.source_video import find_video_link

    root = Path(__file__).resolve().parent
    pipeline = Ad2VideoPipeline(
        chat_model=_build_chat_model(),
        image_generator=_build_image_generator(),
        video_generator=_build_video_generator(),
        working_dir=args.out,
        render_geometry=resolve_render_geometry(root),
        ad_config=load_ad_config(root),
        planner_skills=load_ad_skills(root),
        tts=_build_tts(root),
    )

    def progress(stage: str, message: str, metadata: dict | None = None) -> None:
        print(f"[{stage}] {message}", flush=True)

    async def run() -> int:
        if args.assets:
            print("Imported assets:", pipeline.import_assets(args.assets))
        if args.brand_url and not args.render_only:
            record = await pipeline.collect_brand(args.brand_url, progress)
            for skipped in record.get("skipped", []):
                print("  not usable:", skipped)
        video_link = args.video_url or find_video_link(args.requirement)
        if video_link and not args.render_only:
            try:
                source = await pipeline.collect_source_video(video_link, progress)
            except Exception as exc:  # noqa: BLE001 - the ad can still be made with generated screens
                print(f"  product video not usable ({exc}); screens will be AI-generated.")
            else:
                print(f"Product video: \"{source.get('title')}\" {source['seconds']:.0f}s, {source.get('orientation')}")
                for item in source.get("segments", []):
                    print(f"  {item['start']:g}-{item['end']:g}s [{item['kind']}{', clean' if item.get('clean') else ''}, energy {item.get('energy')}] {item.get('shows', '')}")
        if not args.render_only:
            if not args.script:
                print("--script is required unless --render-only is given.", file=sys.stderr)
                return 2
            plan = await pipeline.plan(Path(args.script).read_text(encoding="utf-8"), args.requirement, progress=progress, target_audience=args.audience)
            print(f"Target audience: {plan.target_audience}")
            for item in plan.audience_direction:
                print("  -", item)
            for scene in plan.scenes:
                print(f"  {scene.id}. {scene.start:g}-{scene.end:g}s [{scene.kind}] {scene.summary} ({scene.media.source})")
            print("Will generate:", json.dumps(pipeline.estimate(plan)))
            for note in plan.notes:
                print("  note:", note)
        if args.plan_only:
            return 0
        final = await pipeline.render(progress=progress)
        for warning in pipeline.warnings:
            print("  warning:", warning)
        print("Quality check:", json.dumps(pipeline.qa.get("measurements", {})))
        print("Final video:", final)
        return 0

    return asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(main())
