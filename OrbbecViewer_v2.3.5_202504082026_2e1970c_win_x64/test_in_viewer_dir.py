# -*- coding: utf-8 -*-
import sys
import os

# 确保当前目录在路径中
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
os.add_dll_directory(current_dir)

# 从pyorbbecsdk项目复制.pyd文件到这里
pyd_src = r"D:\Gemini2\pyorbbecsdk-2-main\pyorbbecsdk.cp38-win_amd64.pyd"
pyd_dst = os.path.join(current_dir, "pyorbbecsdk.cp38-win_amd64.pyd")

if not os.path.exists(pyd_dst):
    import shutil
    shutil.copy(pyd_src, pyd_dst)
    print(f"Copied {pyd_src} to {pyd_dst}")

print(f"Current dir: {current_dir}")
print(f"Python version: {sys.version}\n")

try:
    import pyorbbecsdk as ob
    print("[OK] pyorbbecsdk imported successfully")

    ctx = ob.Context()
    print("[OK] Context created")

    device_list = ctx.query_devices()
    count = device_list.get_count()
    print(f"[OK] Found {count} device(s)")

    if count > 0:
        for i in range(count):
            info = device_list.get_device_info(i)
            print(f"\nDevice {i}:")
            print(f"  Name: {info.get_name()}")
            print(f"  S/N: {info.get_serial_number()}")
    else:
        print("\n[WARNING] No devices found")

except Exception as e:
    print(f"[ERROR] {e}")
    import traceback
    traceback.print_exc()
