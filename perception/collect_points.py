"""Collect measured cube-top correspondences on the Jetson desktop."""
import csv
import math

import cv2
from week07_vision_control.vision_common import load_config, open_source, sample_frame
from .calibration import IMAGE_SIZE, ROOT, fit_points

FIELDS = "point_id,u_px,v_px,x_base_m,y_base_m,split".split(",")
POINTS = ROOT / "records/calibration_points.csv"


def save_point(path, pixel, xy):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("CSV 열 이름을 확인하세요.")
        rows = list(reader)
    u, v = pixel
    x, y = xy
    if not (0 <= u < 640 and 0 <= v < 480 and math.isfinite(x) and math.isfinite(y)):
        raise ValueError("좌표 범위를 확인하세요.")
    for row in rows:
        if (tuple(float(row[k]) for k in FIELDS[1:3]) == pixel or
                tuple(float(row[k]) for k in FIELDS[3:5]) == xy):
            raise ValueError("이미 기록한 위치입니다.")
    split = "fit" if sum(r["split"] == "fit" for r in rows) < 4 else "validation"
    n = len(rows) + 1
    while any(r["point_id"] == f"P{n}" for r in rows):
        n += 1
    row = dict(zip(FIELDS, (f"P{n}", u, v, x, y, split)))
    if split == "validation":
        fit_points(rows + [row])
    with path.open("a", encoding="utf-8", newline="") as stream:
        if not path.read_bytes().endswith(b"\n"):
            stream.write("\n")
        csv.DictWriter(stream, fieldnames=FIELDS).writerow(row)
    return split


def main():
    config = load_config(ROOT / "vision/week07_vision_control/config/vision.yaml")
    if config.size != IMAGE_SIZE:
        raise SystemExit("640x480 설정을 확인하세요.")
    window = "Cube top - click center / Q to quit"
    clicks = []
    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, click)
    print("큐브 윗면 중심 클릭 → 터미널에 base_link X Y 입력(m). 처음 4점은 fit, 이후는 validation.")
    camera = open_source(config)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("카메라 프레임 수신 실패. J4와 카메라 사용 프로그램을 확인하세요.")
            cv2.imshow(window, sample_frame(frame, config))
            if cv2.waitKey(20) & 255 in (27, ord("q")):
                break
            if not clicks:
                continue
            pixel = clicks[0]
            clicks.clear()
            answer = input(f"{pixel} 실측 X Y (m, 공백 구분, Enter 취소): ").strip()
            if not answer:
                continue
            try:
                x, y = map(float, answer.split())
                split = save_point(POINTS, pixel, (x, y))
            except ValueError as exc:
                print("저장 실패:", exc)
                continue
            print(split, "저장 완료")
            if split == "validation":
                print("이제 3절 보정 명령을 실행하세요.")
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
