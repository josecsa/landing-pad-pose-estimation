"""Run the pad detector over a video: landing-pad-pose --video flight.avi [--out out.mp4]."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from landing_pad_pose.pipeline import draw, process_frame
from landing_pad_pose.pose import Camera


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="landing-pad-pose", description=__doc__)
    p.add_argument("--video", required=True, help="input video file")
    p.add_argument("--calib", default="configs/camera.yaml", help="camera intrinsics (YAML)")
    p.add_argument("--skip", type=int, default=0, help="frames to skip at the start")
    p.add_argument("--out", default=None, help="annotated output video (.mp4)")
    p.add_argument("--csv", default=None, help="per-frame poses (.csv)")
    p.add_argument("--show", action="store_true", help="display frames while processing")
    args = p.parse_args(argv)

    camera = Camera.from_yaml(Path(args.calib))
    video = cv2.VideoCapture(args.video)
    if not video.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = video.get(cv2.CAP_PROP_FPS) or 15
    size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = (
        cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, size) if args.out else None
    )
    rows = []

    frame_no = 0
    with_pose = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        frame_no += 1
        if frame_no <= args.skip:
            continue
        result = process_frame(frame, camera)
        row = {"frame": frame_no, "markers": len(result.markers), "pose": result.pose is not None}
        if result.pose is not None:
            with_pose += 1
            x, y, z = result.pose.camera_position
            row.update(cam_x=x, cam_y=y, cam_z=z, distance=result.pose.distance,
                       reprojection_px=result.reprojection_px)  # fmt: skip
        rows.append(row)
        if writer or args.show:
            annotated = draw(frame, result, camera)
            if writer:
                writer.write(annotated)
            if args.show:
                cv2.imshow("landing pad pose", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    video.release()
    if writer:
        writer.release()
    if args.csv:
        fields = [
            "frame",
            "markers",
            "pose",
            "cam_x",
            "cam_y",
            "cam_z",
            "distance",
            "reprojection_px",
        ]
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    print(f"{with_pose}/{len(rows)} frames with a pose")


if __name__ == "__main__":
    main()
