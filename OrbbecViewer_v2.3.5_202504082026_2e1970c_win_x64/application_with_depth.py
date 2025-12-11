# -*- coding: utf-8 -*-
import sys
import os

# 将当前目录添加到 Python 搜索路径（用于导入 pyorbbecsdk）
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import cv2, math, json, time, serial, numpy as np
from ultralytics import YOLO

# ===================== 可配置区域 =====================
MODE = 4  # 1=摄像头  2=图片  3=视频  4=Orbbec深度相机
IMAGE_PATH = r"E:\10.19训练文件\test.jpg"
VIDEO_PATH = r"E:\数据集-视频\10.mp4"

POSE_MODEL_PATH = "pose.pt"   # 关键点模型
BODY_MODEL_PATH = "body.pt"   # 上半身框模型

COM_PORT  = "COM5"     # 串口端口
BAUDRATE  = 115200     # 串口波特率

# Orbbec 深度相机配置
ENABLE_DEPTH_METRICS = True  # 是否启用深度测量（真实距离）
# ======================================================

IDX = {
    "head": 0,
    "l_shoulder": 1, "r_shoulder": 2,
    "l_chest": 3,    "r_chest": 4,
    "l_hip": 5,      "r_hip": 6,
    "belt": 7, "wheel": 8,
}

def midpoint(p1, p2):
    if not p1 or not p2: return None
    return ((p1[0]+p2[0]) / 2.0, (p1[1]+p2[1]) / 2.0)

def safe_pt(kps, i):
    if kps is None or i is None: return None
    if i < 0 or i >= len(kps): return None
    p = kps[i]
    if p is None: return None
    x, y = float(p[0]), float(p[1])
    if np.isnan(x) or np.isnan(y): return None
    return (x, y)

def get_depth_at_point(depth_data, point, radius=5):
    """获取指定点周围的平均深度值（毫米）"""
    if depth_data is None or point is None:
        return None
    x, y = int(point[0]), int(point[1])
    h, w = depth_data.shape
    if x < 0 or x >= w or y < 0 or y >= h:
        return None

    # 在点周围取平均值，避免噪声
    x1, x2 = max(0, x-radius), min(w, x+radius)
    y1, y2 = max(0, y-radius), min(h, y+radius)
    region = depth_data[y1:y2, x1:x2]
    valid_depths = region[region > 0]  # 过滤无效深度

    if len(valid_depths) == 0:
        return None
    return float(np.median(valid_depths))

def compute_real_distance_3d(p1, p2, depth_data, fx=None, fy=None, cx=None, cy=None):
    """
    计算两个关键点之间的真实3D距离（米）
    需要相机内参，如果没有则返回None
    """
    if depth_data is None or p1 is None or p2 is None:
        return None
    if fx is None or fy is None or cx is None or cy is None:
        return None

    d1 = get_depth_at_point(depth_data, p1)
    d2 = get_depth_at_point(depth_data, p2)

    if d1 is None or d2 is None:
        return None

    # 像素坐标转3D坐标（毫米）
    x1_3d = (p1[0] - cx) * d1 / fx
    y1_3d = (p1[1] - cy) * d1 / fy
    z1_3d = d1

    x2_3d = (p2[0] - cx) * d2 / fx
    y2_3d = (p2[1] - cy) * d2 / fy
    z2_3d = d2

    # 计算欧氏距离（毫米转米）
    dist_mm = math.sqrt((x2_3d - x1_3d)**2 + (y2_3d - y1_3d)**2 + (z2_3d - z1_3d)**2)
    return dist_mm / 1000.0  # 转换为米

def draw_points_and_lines(frame, kps, neck, mid_chest, mid_hip, depth_data=None):
    if kps:
        for i, p in enumerate(kps):
            if p:
                cv2.circle(frame, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
                # 显示深度信息
                if depth_data is not None and ENABLE_DEPTH_METRICS:
                    depth_mm = get_depth_at_point(depth_data, p)
                    if depth_mm:
                        depth_m = depth_mm / 1000.0
                        cv2.putText(frame, f"{depth_m:.2f}m",
                                  (int(p[0])+8, int(p[1])),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    for name, p in [("neck", neck), ("mid-chest", mid_chest), ("mid-hip", mid_hip)]:
        if p:
            cv2.circle(frame, (int(p[0]), int(p[1])), 5, (0, 215, 255), -1)
            cv2.putText(frame, name, (int(p[0])+5, int(p[1])-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 215, 255), 1)

    left_chain  = [IDX["head"], IDX["l_shoulder"], IDX["l_chest"], IDX["l_hip"]]
    right_chain = [IDX["head"], IDX["r_shoulder"], IDX["r_chest"], IDX["r_hip"]]

    def draw_chain(chain, color=(255, 0, 0)):
        for a, b in zip(chain[:-1], chain[1:]):
            pa, pb = safe_pt(kps, a), safe_pt(kps, b)
            if pa and pb:
                cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), color, 2)

    draw_chain(left_chain)
    draw_chain(right_chain)

    if mid_chest:
        for j in (IDX["l_chest"], IDX["r_chest"]):
            pj = safe_pt(kps, j)
            if pj:
                cv2.line(frame, (int(mid_chest[0]), int(mid_chest[1])), (int(pj[0]), int(pj[1])), (180,105,255), 1)
    if neck:
        for j in (IDX["l_shoulder"], IDX["r_shoulder"]):
            pj = safe_pt(kps, j)
            if pj:
                cv2.line(frame, (int(neck[0]), int(neck[1])), (int(pj[0]), int(pj[1])), (180,105,255), 1)

def compute_metrics(kps, neck, mid_chest, mid_hip, body_box, depth_data=None, camera_params=None):
    """
    计算姿态指标
    camera_params: 相机内参字典 {'fx', 'fy', 'cx', 'cy'}
    """
    trunk_tilt_deg = None
    if mid_chest and mid_hip:
        dx = mid_hip[0] - mid_chest[0]
        dy = mid_hip[1] - mid_chest[1]
        trunk_tilt_deg = math.degrees(math.atan2(abs(dx), abs(dy)))

    min_shoulder_belt_vdist = None
    min_shoulder_belt_hdist = None
    belt = safe_pt(kps, IDX["belt"])
    lsh, rsh = safe_pt(kps, IDX["l_shoulder"]), safe_pt(kps, IDX["r_shoulder"])
    cands = [p for p in (lsh, rsh) if p]
    if belt and cands:
        min_shoulder_belt_vdist = min(abs(belt[1]-p[1]) for p in cands)
        min_shoulder_belt_hdist = min(abs(belt[0]-p[0]) for p in cands)

    pelvis_ante_dx = None
    if mid_hip and body_box:
        x1, y1, x2, y2 = body_box
        pelvis_ante_dx = abs(mid_hip[0] - x1)

    head_to_wheel_dx = None
    head, wheel = safe_pt(kps, IDX["head"]), safe_pt(kps, IDX["wheel"])
    if head and wheel:
        head_to_wheel_dx = abs(head[0] - wheel[0])

    # 新增：深度测量（真实距离）
    shoulder_width_m = None
    head_depth_m = None
    shoulder_depth_m = None
    head_to_wheel_dist_3d_m = None

    if depth_data is not None and ENABLE_DEPTH_METRICS:
        # 肩宽真实距离
        if lsh and rsh and camera_params:
            shoulder_width_m = compute_real_distance_3d(
                lsh, rsh, depth_data,
                camera_params['fx'], camera_params['fy'],
                camera_params['cx'], camera_params['cy']
            )

        # 头部深度
        if head:
            head_depth_mm = get_depth_at_point(depth_data, head)
            if head_depth_mm:
                head_depth_m = head_depth_mm / 1000.0

        # 肩膀平均深度
        if lsh and rsh:
            lsh_depth = get_depth_at_point(depth_data, lsh)
            rsh_depth = get_depth_at_point(depth_data, rsh)
            if lsh_depth and rsh_depth:
                shoulder_depth_m = (lsh_depth + rsh_depth) / 2000.0

        # 头到方向盘的3D距离
        if head and wheel and camera_params:
            head_to_wheel_dist_3d_m = compute_real_distance_3d(
                head, wheel, depth_data,
                camera_params['fx'], camera_params['fy'],
                camera_params['cx'], camera_params['cy']
            )

    return {
        "trunk_tilt_deg": trunk_tilt_deg,
        "shoulder_belt_min_vdist_px": min_shoulder_belt_vdist,
        "shoulder_belt_min_hdist_px": min_shoulder_belt_hdist,
        "pelvis_left_margin_dx_px": pelvis_ante_dx,
        "head_to_wheel_dx_px": head_to_wheel_dx,
        # 新增深度指标
        "shoulder_width_m": shoulder_width_m,
        "head_depth_m": head_depth_m,
        "shoulder_depth_m": shoulder_depth_m,
        "head_to_wheel_dist_3d_m": head_to_wheel_dist_3d_m,
    }

def to_serial_payload(metrics):
    return (json.dumps(metrics, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")

def process_frame(frame, pose_model, body_model, ser=None, depth_data=None, camera_params=None):
    pose_res = pose_model(frame, verbose=False)
    kps = None
    if pose_res and len(pose_res) and pose_res[0].keypoints is not None:
        arr = pose_res[0].keypoints.xy
        if arr is not None and len(arr) > 0:
            pts = arr[0].cpu().numpy()
            kps = [None]*9
            n = min(pts.shape[0], 9)
            for i in range(n):
                x, y = float(pts[i,0]), float(pts[i,1])
                if x>0 and y>0 and not (np.isnan(x) or np.isnan(y)):
                    kps[i] = (x,y)

    body_box = None
    det_res = body_model(frame, verbose=False)
    if det_res and len(det_res) and det_res[0].boxes is not None and len(det_res[0].boxes) > 0:
        boxes = det_res[0].boxes.xyxy.cpu().numpy()
        confs = det_res[0].boxes.conf.cpu().numpy()
        best = int(np.argmax(confs))
        x1,y1,x2,y2 = boxes[best].tolist()
        body_box = (int(x1),int(y1),int(x2),int(y2))
        cv2.rectangle(frame,(body_box[0],body_box[1]),(body_box[2],body_box[3]),(0,255,255),2)

    neck = mid_chest = mid_hip = None
    if kps:
        neck      = midpoint(safe_pt(kps, IDX["l_shoulder"]), safe_pt(kps, IDX["r_shoulder"]))
        mid_chest = midpoint(safe_pt(kps, IDX["l_chest"]),    safe_pt(kps, IDX["r_chest"]))
        mid_hip   = midpoint(safe_pt(kps, IDX["l_hip"]),      safe_pt(kps, IDX["r_hip"]))
        draw_points_and_lines(frame, kps, neck, mid_chest, mid_hip, depth_data)
        metrics = compute_metrics(kps, neck, mid_chest, mid_hip, body_box, depth_data, camera_params)

        # 显示指标
        y_offset = 30
        disp_lines = [
            f'Tilt: {metrics["trunk_tilt_deg"] and round(metrics["trunk_tilt_deg"],1)}deg',
            f'Vdist: {metrics["shoulder_belt_min_vdist_px"] and int(metrics["shoulder_belt_min_vdist_px"])}px',
            f'Hdist: {metrics["shoulder_belt_min_hdist_px"] and int(metrics["shoulder_belt_min_hdist_px"])}px',
        ]

        # 添加深度指标显示
        if ENABLE_DEPTH_METRICS and depth_data is not None:
            if metrics["shoulder_width_m"]:
                disp_lines.append(f'Shoulder Width: {metrics["shoulder_width_m"]:.3f}m')
            if metrics["head_depth_m"]:
                disp_lines.append(f'Head Depth: {metrics["head_depth_m"]:.3f}m')
            if metrics["head_to_wheel_dist_3d_m"]:
                disp_lines.append(f'Head-Wheel 3D: {metrics["head_to_wheel_dist_3d_m"]:.3f}m')

        for i, line in enumerate(disp_lines):
            cv2.putText(frame, line, (10, y_offset + i*25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50,255,50), 2)

        if ser:
            try: ser.write(to_serial_payload(metrics))
            except: pass

    return frame

def main():
    pose_model = YOLO(POSE_MODEL_PATH)
    body_model = YOLO(BODY_MODEL_PATH)

    try:
        ser = serial.Serial(COM_PORT, BAUDRATE, timeout=0.2)
        time.sleep(1.5)
        print(f"[OK] 串口 {COM_PORT} @ {BAUDRATE}")
    except Exception as e:
        ser = None
        print(f"[WARN] 串口未开启：{e}")

    # 模式分支
    if MODE == 1:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened(): print("摄像头打开失败"); return
        print("摄像头模式启动，按 q 退出")
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = process_frame(frame, pose_model, body_model, ser)
            cv2.imshow("Driver Pose + UpperBody", frame)
            if cv2.waitKey(1)&0xFF==ord('q'): break
        cap.release()

    elif MODE == 2:
        if not os.path.exists(IMAGE_PATH): print("图片路径错误"); return
        frame = cv2.imread(IMAGE_PATH)
        frame = process_frame(frame, pose_model, body_model, ser)
        cv2.imshow("Image Pose", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    elif MODE == 3:
        if not os.path.exists(VIDEO_PATH): print("视频路径错误"); return
        cap = cv2.VideoCapture(VIDEO_PATH)
        print("视频模式启动，按 q 退出")
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = process_frame(frame, pose_model, body_model, ser)
            cv2.imshow("Video Pose", frame)
            if cv2.waitKey(1)&0xFF==ord('q'): break
        cap.release()

    elif MODE == 4:
        # ========== Orbbec 深度相机模式 ==========
        try:
            import pyorbbecsdk as ob
        except ImportError:
            print("[ERROR] 无法导入 pyorbbecsdk，请确保：")
            print("  1. pyorbbecsdk.cp38-win_amd64.pyd 在当前目录")
            print("  2. OrbbecSDK.dll 及相关文件在当前目录或系统路径")
            return

        try:
            pipeline = ob.Pipeline()
            config = ob.Config()

            # 启用彩色流
            try:
                color_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
                if color_profiles is not None:
                    color_profile = color_profiles.get_default_video_stream_profile()
                    config.enable_stream(color_profile)
                    print(f"[OK] 彩色流: {color_profile.get_width()}x{color_profile.get_height()}")
            except Exception as e:
                print(f"[WARN] 彩色流启用失败: {e}")

            # 启用深度流
            try:
                depth_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
                if depth_profiles is not None:
                    depth_profile = depth_profiles.get_default_video_stream_profile()
                    config.enable_stream(depth_profile)
                    print(f"[OK] 深度流: {depth_profile.get_width()}x{depth_profile.get_height()}")
            except Exception as e:
                print(f"[WARN] 深度流启用失败: {e}")

            # 启动 pipeline
            pipeline.start(config)
            print("[OK] Orbbec 深度相机启动成功，按 q 退出")

            # 获取相机内参（用于3D计算）
            camera_params = None
            try:
                camera_param = pipeline.get_camera_param()
                if camera_param:
                    # 使用彩色相机内参
                    camera_params = {
                        'fx': camera_param.rgb_intrinsic.fx,
                        'fy': camera_param.rgb_intrinsic.fy,
                        'cx': camera_param.rgb_intrinsic.cx,
                        'cy': camera_param.rgb_intrinsic.cy,
                    }
                    print(f"[OK] 相机内参: fx={camera_params['fx']:.1f}, fy={camera_params['fy']:.1f}")
            except Exception as e:
                print(f"[WARN] 无法获取相机内参: {e}")

            while True:
                try:
                    frames = pipeline.wait_for_frames(100)
                    if frames is None:
                        continue

                    # 获取彩色图像
                    color_frame = frames.get_color_frame()
                    if color_frame is None:
                        continue

                    width = color_frame.get_width()
                    height = color_frame.get_height()
                    color_data = np.frombuffer(color_frame.get_data(), dtype=np.uint8)
                    color_data = color_data.reshape((height, width, 3))
                    frame = cv2.cvtColor(color_data, cv2.COLOR_RGB2BGR)

                    # 获取深度图像
                    depth_data = None
                    depth_frame = frames.get_depth_frame()
                    if depth_frame:
                        depth_width = depth_frame.get_width()
                        depth_height = depth_frame.get_height()
                        depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
                        depth_data = depth_data.reshape((depth_height, depth_width))

                        # 如果深度图和彩色图尺寸不同，需要对齐
                        if depth_width != width or depth_height != height:
                            depth_data = cv2.resize(depth_data, (width, height), interpolation=cv2.INTER_NEAREST)

                    # 处理帧
                    frame = process_frame(frame, pose_model, body_model, ser, depth_data, camera_params)

                    cv2.imshow("Orbbec Depth Camera - Driver Pose", frame)

                    # 可选：显示深度图
                    if depth_data is not None:
                        depth_colormap = cv2.applyColorMap(
                            cv2.convertScaleAbs(depth_data, alpha=0.03),
                            cv2.COLORMAP_JET
                        )
                        cv2.imshow("Depth View", depth_colormap)

                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                except KeyboardInterrupt:
                    break
                except Exception as e:
                    print(f"[ERROR] 帧处理错误: {e}")
                    continue

            pipeline.stop()
            print("[OK] 深度相机已停止")

        except Exception as e:
            print(f"[ERROR] 深度相机初始化失败: {e}")
            import traceback
            traceback.print_exc()

    else:
        print("MODE 配置错误，只能是 1/2/3/4")

    if ser: ser.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
