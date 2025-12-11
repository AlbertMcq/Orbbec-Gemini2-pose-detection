# -*- coding: utf-8 -*-
"""
驾驶员姿态监测系统 - 3D版本 (Orbbec Gemini 2)
使用深度对齐技术进行精确的3D空间测量
距离单位：米(m)，角度单位：度(deg)
"""
# pip install opencv-python numpy pyserial Pillow
#安装必要的依赖包

import sys
import os

# 添加相对路径（支持跨平台移植）
script_dir = os.path.dirname(os.path.abspath(__file__))
build_dir = os.path.join(script_dir, "build")
sys.path.insert(0, build_dir)

import cv2, math, json, time, serial, numpy as np
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

# ==================== 配置 ====================
POSE_MODEL_PATH = "pose.pt"
BODY_MODEL_PATH = "body.pt"
COM_PORT, BAUDRATE = "COM5", 115200
SHOW_DEPTH_VIEW, SHOW_3D_METRICS, SHOW_KEYPOINT_DEPTH = True, True, True
MIN_DEPTH, MAX_DEPTH = 20, 10000  # 有效深度范围（毫米）
# ===============================================

IDX = {"head": 0, "l_shoulder": 1, "r_shoulder": 2, "l_chest": 3,
       "r_chest": 4, "l_hip": 5, "r_hip": 6, "belt": 7, "wheel": 8}

def get_chinese_font(size=16):
    """获取中文字体"""
    try:
        for path in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc"]:
            if os.path.exists(path):
                return ImageFont.truetype(path, size)
        return ImageFont.load_default()
    except:
        return ImageFont.load_default()

def cv2_put_text_chinese(img, text, position, font_size=20, color=(255, 255, 255)):
    """在OpenCV图像上显示中文"""
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    draw.text(position, text, font=get_chinese_font(font_size), fill=(color[2], color[1], color[0]))
    img[:] = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def midpoint(p1, p2):
    return ((p1[0]+p2[0])/2, (p1[1]+p2[1])/2) if p1 and p2 else None

def safe_pt(kps, i):
    if not kps or i is None or i < 0 or i >= len(kps) or not kps[i]:
        return None
    x, y = float(kps[i][0]), float(kps[i][1])
    return (x, y) if not (np.isnan(x) or np.isnan(y)) else None

def get_depth_at_point(depth_data, point, radius=5):
    """获取指定像素点的深度值（中值滤波）"""
    if depth_data is None or point is None:
        return None
    x, y, h, w = int(point[0]), int(point[1]), *depth_data.shape
    if x < 0 or x >= w or y < 0 or y >= h:
        return None
    region = depth_data[max(0, y-radius):min(h, y+radius), max(0, x-radius):min(w, x+radius)]
    valid = region[region > 0]
    return float(np.median(valid)) if len(valid) > 0 else None

def pixel_to_3d_point(pixel_point, depth_mm, fx, fy, cx, cy):
    """像素坐标+深度 -> 3D坐标（毫米）"""
    if not pixel_point or not depth_mm:
        return None
    x, y = pixel_point
    return ((x - cx) * depth_mm / fx, (y - cy) * depth_mm / fy, depth_mm)

def compute_3d_distance(p1_2d, p2_2d, depth_data, fx, fy, cx, cy):
    """计算两个2D关键点的3D距离（米）"""
    if not p1_2d or not p2_2d or depth_data is None:
        return None
    d1, d2 = get_depth_at_point(depth_data, p1_2d), get_depth_at_point(depth_data, p2_2d)
    if not d1 or not d2:
        return None
    pt1, pt2 = pixel_to_3d_point(p1_2d, d1, fx, fy, cx, cy), pixel_to_3d_point(p2_2d, d2, fx, fy, cx, cy)
    if not pt1 or not pt2:
        return None
    return math.sqrt(sum((pt2[i] - pt1[i])**2 for i in range(3))) / 1000

def compute_3d_angle(p1_2d, p2_2d, p3_2d, depth_data, fx, fy, cx, cy):
    """计算三个点的3D夹角（p2为顶点）"""
    if not p1_2d or not p2_2d or not p3_2d or depth_data is None:
        return None
    d1, d2, d3 = get_depth_at_point(depth_data, p1_2d), get_depth_at_point(depth_data, p2_2d), get_depth_at_point(depth_data, p3_2d)
    if not d1 or not d2 or not d3:
        return None
    pt1, pt2, pt3 = pixel_to_3d_point(p1_2d, d1, fx, fy, cx, cy), pixel_to_3d_point(p2_2d, d2, fx, fy, cx, cy), pixel_to_3d_point(p3_2d, d3, fx, fy, cx, cy)
    if not pt1 or not pt2 or not pt3:
        return None
    vec1, vec2 = np.array([pt1[i] - pt2[i] for i in range(3)]), np.array([pt3[i] - pt2[i] for i in range(3)])
    norm1, norm2 = np.linalg.norm(vec1), np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return None
    return math.degrees(np.arccos(np.clip(np.dot(vec1, vec2) / (norm1 * norm2), -1, 1)))

def compute_trunk_tilt_3d(mid_chest_2d, mid_hip_2d, depth_data, fx, fy, cx, cy):
    """计算躯干的前倾角度（度）"""
    if not mid_chest_2d or not mid_hip_2d or depth_data is None:
        return None
    d_chest, d_hip = get_depth_at_point(depth_data, mid_chest_2d), get_depth_at_point(depth_data, mid_hip_2d)
    if not d_chest or not d_hip:
        return None
    pt_chest, pt_hip = pixel_to_3d_point(mid_chest_2d, d_chest, fx, fy, cx, cy), pixel_to_3d_point(mid_hip_2d, d_hip, fx, fy, cx, cy)
    if not pt_chest or not pt_hip:
        return None
    trunk_vec = np.array([pt_chest[i] - pt_hip[i] for i in range(3)])
    norm_trunk = np.linalg.norm(trunk_vec)
    if norm_trunk == 0:
        return None
    return math.degrees(np.arccos(np.clip(np.dot(trunk_vec, [0, -1, 0]) / norm_trunk, -1, 1)))

def draw_keypoints_and_skeleton(frame, kps, neck, mid_chest, mid_hip, depth_data=None):
    """绘制关键点和骨架"""
    # 绘制关键点
    if kps:
        for p in kps:
            if p:
                cv2.circle(frame, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
                if depth_data is not None and SHOW_KEYPOINT_DEPTH and (d := get_depth_at_point(depth_data, p)):
                    cv2.putText(frame, f"{d/1000:.2f}m", (int(p[0])+8, int(p[1])-8),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

    # 绘制中点
    for name, p in [("neck", neck), ("chest", mid_chest), ("hip", mid_hip)]:
        if p:
            cv2.circle(frame, (int(p[0]), int(p[1])), 5, (0, 215, 255), -1)
            cv2.putText(frame, name, (int(p[0])+5, int(p[1])-5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 215, 255), 1)

    # 绘制骨架链
    for chain, color in [([0, 1, 3, 5], (255, 100, 100)), ([0, 2, 4, 6], (100, 100, 255))]:
        for a, b in zip(chain[:-1], chain[1:]):
            if (pa := safe_pt(kps, a)) and (pb := safe_pt(kps, b)):
                cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), color, 2)

    # 绘制连线
    for center, indices in [(neck, [1, 2]), (mid_chest, [3, 4])]:
        if center:
            for idx in indices:
                if pj := safe_pt(kps, idx):
                    cv2.line(frame, (int(center[0]), int(center[1])), (int(pj[0]), int(pj[1])), (180,105,255), 2)

def compute_3d_metrics(kps, neck, mid_chest, mid_hip, depth_data, camera_params):
    """计算所有3D姿态指标（米、度）"""
    metrics = {}
    if not camera_params or depth_data is None:
        return metrics

    fx, fy, cx, cy = camera_params['fx'], camera_params['fy'], camera_params['cx'], camera_params['cy']
    head, belt, wheel = safe_pt(kps, 0), safe_pt(kps, 7), safe_pt(kps, 8)
    l_shoulder, r_shoulder = safe_pt(kps, 1), safe_pt(kps, 2)
    l_chest, r_chest = safe_pt(kps, 3), safe_pt(kps, 4)
    l_hip, r_hip = safe_pt(kps, 5), safe_pt(kps, 6)

    # 距离测量
    if l_shoulder and r_shoulder:
        metrics['shoulder_width_m'] = compute_3d_distance(l_shoulder, r_shoulder, depth_data, fx, fy, cx, cy)
    if l_hip and r_hip:
        metrics['hip_width_m'] = compute_3d_distance(l_hip, r_hip, depth_data, fx, fy, cx, cy)
    if mid_chest and mid_hip:
        metrics['trunk_length_m'] = compute_3d_distance(mid_chest, mid_hip, depth_data, fx, fy, cx, cy)
    if head and neck:
        metrics['neck_length_m'] = compute_3d_distance(head, neck, depth_data, fx, fy, cx, cy)
    if head and wheel:
        metrics['head_to_wheel_dist_m'] = compute_3d_distance(head, wheel, depth_data, fx, fy, cx, cy)
    if belt and (dists := [d for s in [l_shoulder, r_shoulder] if s and (d := compute_3d_distance(s, belt, depth_data, fx, fy, cx, cy))]):
        metrics['shoulder_to_belt_dist_m'] = min(dists)

    # 深度测量
    if head and (d := get_depth_at_point(depth_data, head)):
        metrics['head_depth_m'] = d / 1000
    if l_shoulder and r_shoulder and (d_ls := get_depth_at_point(depth_data, l_shoulder)) and (d_rs := get_depth_at_point(depth_data, r_shoulder)):
        metrics['shoulder_avg_depth_m'] = (d_ls + d_rs) / 2000
    if l_hip and r_hip and (d_lh := get_depth_at_point(depth_data, l_hip)) and (d_rh := get_depth_at_point(depth_data, r_hip)):
        metrics['hip_avg_depth_m'] = (d_lh + d_rh) / 2000

    # 角度测量
    if mid_chest and mid_hip:
        metrics['trunk_tilt_3d_deg'] = compute_trunk_tilt_3d(mid_chest, mid_hip, depth_data, fx, fy, cx, cy)
    if head and neck and mid_chest:
        metrics['neck_angle_deg'] = compute_3d_angle(head, neck, mid_chest, depth_data, fx, fy, cx, cy)
    if neck and l_shoulder and l_chest:
        metrics['left_shoulder_angle_deg'] = compute_3d_angle(neck, l_shoulder, l_chest, depth_data, fx, fy, cx, cy)
    if neck and r_shoulder and r_chest:
        metrics['right_shoulder_angle_deg'] = compute_3d_angle(neck, r_shoulder, r_chest, depth_data, fx, fy, cx, cy)
    if neck and mid_chest and mid_hip:
        metrics['trunk_bend_angle_deg'] = compute_3d_angle(neck, mid_chest, mid_hip, depth_data, fx, fy, cx, cy)

    return metrics

def display_metrics_on_frame(frame, metrics):
    """在画面上显示测量指标"""
    if not SHOW_3D_METRICS:
        return

    y, line_h = 30, 22
    groups = [
        ("=== 距离测量 (m) ===", [('shoulder_width_m', '肩宽'), ('hip_width_m', '臀宽'),
            ('trunk_length_m', '躯干长'), ('neck_length_m', '颈长'),
            ('head_to_wheel_dist_m', '头-盘距'), ('shoulder_to_belt_dist_m', '肩-带距')]),
        ("=== 深度测量 (m) ===", [('head_depth_m', '头深度'), ('shoulder_avg_depth_m', '肩深度'), ('hip_avg_depth_m', '臀深度')]),
        ("=== 角度测量 (deg) ===", [('trunk_tilt_3d_deg', '躯干倾斜'), ('neck_angle_deg', '颈部角度'),
            ('trunk_bend_angle_deg', '躯干弯曲'), ('left_shoulder_angle_deg', '左肩角度'), ('right_shoulder_angle_deg', '右肩角度')]),
    ]

    for title, items in groups:
        cv2_put_text_chinese(frame, title, (10, y), font_size=14, color=(255, 255, 0))
        y += line_h
        for key, label in items:
            if key in metrics and metrics[key] is not None:
                text = f"{label}: {metrics[key]:.1f}deg" if 'deg' in key or 'angle' in key else f"{label}: {metrics[key]:.3f}m"
                cv2_put_text_chinese(frame, text, (20, y), font_size=14, color=(0, 255, 0))
                y += line_h
        y += 5

def to_serial_payload(metrics):
    """转换为串口发送格式"""
    return (json.dumps(metrics, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")

def show_depth_colormap(depth_data):
    """显示深度图彩色映射"""
    if not SHOW_DEPTH_VIEW or depth_data is None:
        return
    depth_display = depth_data.astype(np.float32).copy()
    depth_display = np.where((depth_display > MIN_DEPTH) & (depth_display < MAX_DEPTH), depth_display, 0)
    depth_normalized = cv2.normalize(depth_display.astype(np.uint16), None, 0, 255, cv2.NORM_MINMAX)
    depth_colormap = cv2.applyColorMap(depth_normalized.astype(np.uint8), cv2.COLORMAP_JET)
    cv2.imshow("Depth View", depth_colormap)

def process_frame(frame, pose_model, body_model, depth_data, camera_params, ser=None):
    """处理单帧图像"""
    # 姿态检测
    kps = None
    if (pose_res := pose_model(frame, verbose=False)) and len(pose_res) and pose_res[0].keypoints is not None:
        if (arr := pose_res[0].keypoints.xy) is not None and len(arr) > 0:
            pts = arr[0].cpu().numpy()
            kps = [None] * 9
            for i in range(min(pts.shape[0], 9)):
                x, y = float(pts[i,0]), float(pts[i,1])
                if x > 0 and y > 0 and not (np.isnan(x) or np.isnan(y)):
                    kps[i] = (x, y)

    # 显示检测状态
    status_text, status_color = ("检测到驾驶员 ✓", (0, 255, 0)) if kps and any(kps) else ("未检测到人 - 请确保在摄像头前", (0, 0, 255))
    cv2_put_text_chinese(frame, status_text, (10, frame.shape[0] - 20), font_size=20, color=status_color)

    # 上半身检测
    if (det_res := body_model(frame, verbose=False)) and len(det_res) and det_res[0].boxes is not None and len(det_res[0].boxes) > 0:
        boxes, confs = det_res[0].boxes.xyxy.cpu().numpy(), det_res[0].boxes.conf.cpu().numpy()
        x1, y1, x2, y2 = boxes[int(np.argmax(confs))].tolist()
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)

    # 计算3D指标
    metrics = {}
    if kps:
        neck = midpoint(safe_pt(kps, 1), safe_pt(kps, 2))
        mid_chest = midpoint(safe_pt(kps, 3), safe_pt(kps, 4))
        mid_hip = midpoint(safe_pt(kps, 5), safe_pt(kps, 6))
        draw_keypoints_and_skeleton(frame, kps, neck, mid_chest, mid_hip, depth_data)
        metrics = compute_3d_metrics(kps, neck, mid_chest, mid_hip, depth_data, camera_params)
        display_metrics_on_frame(frame, metrics)
        if ser and metrics:
            try:
                ser.write(to_serial_payload(metrics))
            except:
                pass

    return frame, metrics

def main():
    """主函数"""

    print("="*70)
    print("    驾驶员姿态监测系统 - 3D版本 (Orbbec Gemini 2)")
    print("="*70)

    # 加载YOLO模型
    print("\n加载模型...")
    pose_model = YOLO(POSE_MODEL_PATH)
    body_model = YOLO(BODY_MODEL_PATH)
    print("✓ 模型加载完成")

    # 初始化串口
    ser = None
    try:
        ser = serial.Serial(COM_PORT, BAUDRATE, timeout=0.2)
        time.sleep(1.5)
        print(f"✓ 串口已连接: {COM_PORT} @ {BAUDRATE}")
    except Exception as e:
        print(f"✗ 串口未连接: {e}")

    # 导入 Orbbec SDK
    try:
        import pyorbbecsdk as ob
        print("✓ pyorbbecsdk 导入成功")
    except ImportError as e:
        print(f"✗ 无法导入 pyorbbecsdk: {e}")
        print("  请确保 OrbbecSDK.dll 在 build 目录中")
        return

    # 初始化深度相机
    try:
        # 创建 Pipeline 和配置
        pipeline = ob.Pipeline()
        config = ob.Config()

        # 启用彩色流
        color_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        color_profile = color_profiles.get_default_video_stream_profile()
        config.enable_stream(color_profile)
        print(f"✓ 彩色流: {color_profile.get_width()}x{color_profile.get_height()} @ {color_profile.get_fps()}fps")

        # 启用深度流
        depth_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
        depth_profile = depth_profiles.get_default_video_stream_profile()
        config.enable_stream(depth_profile)
        print(f"✓ 深度流: {depth_profile.get_width()}x{depth_profile.get_height()} @ {depth_profile.get_fps()}fps")

        # 启用帧同步
        pipeline.enable_frame_sync()
        print("✓ 帧同步已启用")

        # 启动相机
        pipeline.start(config)
        print("✓ 相机已启动")

        # 创建深度对齐滤波器
        align_filter = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        print("✓ 深度对齐滤波器已创建")

        # 获取相机内参
        camera_param = pipeline.get_camera_param()
        camera_params = {
            'fx': camera_param.rgb_intrinsic.fx,
            'fy': camera_param.rgb_intrinsic.fy,
            'cx': camera_param.rgb_intrinsic.cx,
            'cy': camera_param.rgb_intrinsic.cy,
        }
        print(f"✓ 相机内参: fx={camera_params['fx']:.2f}, fy={camera_params['fy']:.2f}, "
              f"cx={camera_params['cx']:.2f}, cy={camera_params['cy']:.2f}")

        print("\n" + "="*70)
        print("系统运行中... 按 'q' 退出")
        print("="*70 + "\n")

        while True:
            try:
                if not (frames := pipeline.wait_for_frames(100)):
                    continue
                if not (frames := align_filter.process(frames)):
                    continue
                frames = frames.as_frame_set()

                if not (color_frame := frames.get_color_frame()):
                    continue

                # 解码彩色帧
                if color_frame.get_format() == ob.OBFormat.MJPG:
                    if (frame := cv2.imdecode(np.frombuffer(color_frame.get_data(), dtype=np.uint8), cv2.IMREAD_COLOR)) is None:
                        continue
                else:
                    color_data = np.frombuffer(color_frame.get_data(), dtype=np.uint8).reshape((color_frame.get_height(), color_frame.get_width(), 3))
                    frame = cv2.cvtColor(color_data, cv2.COLOR_RGB2BGR)

                # 获取深度数据
                depth_data = None
                if depth_frame := frames.get_depth_frame():
                    depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((depth_frame.get_height(), depth_frame.get_width()))

                # 处理并显示
                frame, metrics = process_frame(frame, pose_model, body_model, depth_data, camera_params, ser)
                cv2.imshow("Driver Monitoring - 3D (Orbbec Gemini 2)", frame)
                show_depth_colormap(depth_data)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n退出系统...")
                    break

            except KeyboardInterrupt:
                print("\n用户中断...")
                break
            except Exception as e:
                print(f"[ERROR] 帧处理错误: {e}")
                continue

        # 清理
        pipeline.stop()
        print("✓ 相机已停止")

    except Exception as e:
        print(f"✗ 相机初始化失败: {e}")
        import traceback
        traceback.print_exc()

    # 关闭串口
    if ser:
        ser.close()
        print("✓ 串口已关闭")

    cv2.destroyAllWindows()
    print("\n系统已退出")

if __name__ == "__main__":
    main()
