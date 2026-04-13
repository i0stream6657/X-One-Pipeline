import json
import os
import threading
import time

import serial

# ================= 配置区 =================
LEFT_COM = '/dev/ttyUSB0'   # 左手串口号
RIGHT_COM = '/dev/ttyUSB1'  # 右手串口号
BAUD_RATE = 921600

recording = False
left_buffer = bytearray()
right_buffer = bytearray()


def read_serial(port, hand):
    try:
        ser = serial.Serial(port, BAUD_RATE, timeout=0.1)
        while True:
            data = ser.read(ser.in_waiting or 1024)
            if recording and data:
                if hand == 'left':
                    left_buffer.extend(data)
                else:
                    right_buffer.extend(data)
    except Exception as e:
        print(f"\n[{hand}手] 串口连接失败或断开: {e}")


def extract_pressure_frames(raw_bytes, hand):
    header1 = b'\x01\x01' if hand == 'left' else b'\x01\x02'
    header2 = b'\x02\x01' if hand == 'left' else b'\x02\x02'

    # 按照尾部 AA 55 03 99 进行切割
    blocks = raw_bytes.split(b'\xAA\x55\x03\x99')
    pressure_frames = []

    i = 0
    # 寻找相邻且匹配的 包1(长130) + 包2(长146)
    while i < len(blocks) - 1:
        c1 = blocks[i]
        c2 = blocks[i + 1]

        # 严格校验：包1长130且头正确，包2长146且头正确
        if len(c1) == 130 and c1.startswith(header1) and len(c2) == 146 and c2.startswith(header2):
            # 只取压力数据：每包去掉2字节包头，第二包忽略16字节陀螺仪
            pressure_frames.append(list(c1[2:130]) + list(c2[2:130]))
            i += 2  # 成功匹配完整一帧（包1+包2），跳过下一个块
        else:
            i += 1  # 匹配失败（不完整帧），丢弃并步进

    return pressure_frames


def average_to_hex(frames):
    if not frames:
        return []
    num_frames = len(frames)
    return [f"{int(round(sum(col) / num_frames)):02X}" for col in zip(*frames)]


def save_glove_calibration_json(left_frames, right_frames):
    result = {}
    left_avg = average_to_hex(left_frames)
    right_avg = average_to_hex(right_frames)

    if left_avg:
        result["left_hand"] = left_avg
    if right_avg:
        result["right_hand"] = right_avg

    if not result:
        print("[结束]没有可用数据生成 GloveCalibration.json")
        return

    # 保存到脚本同目录
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'GloveCalibration.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=4)

    print(f"[完成]平均值标定数据已保存在GloveCalibration.json")


def main():
    # 启动后台监听线程
    threading.Thread(target=read_serial, args=(LEFT_COM, 'left'), daemon=True).start()
    threading.Thread(target=read_serial, args=(RIGHT_COM, 'right'), daemon=True).start()

    input("[准备]按 Enter 开始校准采集...")

    print("[流程]3 秒后开始采集...")
    time.sleep(3)

    left_buffer.clear()
    right_buffer.clear()

    global recording
    recording = True
    print("[采集]正在采集 3 秒数据...")
    time.sleep(3)
    recording = False

    print("正在处理和校验帧数据...")
    l_frames = extract_pressure_frames(left_buffer, 'left')
    r_frames = extract_pressure_frames(right_buffer, 'right')

    # 与原采集逻辑一致，以较少的一方为准
    min_len = min(len(l_frames), len(r_frames))
    l_frames = l_frames[:min_len]
    r_frames = r_frames[:min_len]

    print(f"✅ 采集完成，已采集帧数: {min_len} 应用于校准")
    save_glove_calibration_json(l_frames, r_frames)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n程序手动退出。")
