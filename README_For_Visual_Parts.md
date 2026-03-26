# Glove + Camera 新增模块使用说明

本文档说明关于新增的矩桥手套的数采功能说明

## 共新增了8个代码文件，其中包含两套数采系统：
1. src/robot/robot/x_one_glove.py
2. src/robot/sensor/glove_sensor.py
3. config/x-one-glove.yml
4. scripts/GloveCamera_visual.py
5. scripts/GloveCamera_visual.sh
6. config/x-one-camera-glove.yml
7. tools/GloveCalibration.py
8. tools/GloveCalibration.json

## 第一套数采系统使用到的代码：
1. src/robot/robot/x_one_glove.py
2. src/robot/sensor/glove_sensor.py
3. config/x-one-glove.yml
此套为基础的手套压力传感+陀螺仪的数据采集，不包括可视化功能。
运行方法示例：
```bash
bash scripts/collect.sh glove_smoke x-one-glove --st_idx 0
```

## 第二套数采系统使用到的代码：
1. src/robot/robot/x_one_glove.py
2. src/robot/sensor/glove_sensor.py
4. scripts/GloveCamera_visual.py
5. scripts/GloveCamera_visual.sh
6. config/x-one-camera-glove.yml
此套为手套压力传感+陀螺仪+头部相机的数据采集，包括采集时的可视化功能。
运行方法示例：
```bash
bash scripts/GloveCamera_visual.sh --base_cfg x-one-camera-glove --task_name GloveCamera_smoke
```

## 校准功能(默认启用)：
7. tools/GloveCalibration.py
8. tools/GloveCalibration.json
由于手套面料较紧，自然戴上就会产生压力数据。采用作差的方法消除此误差。
使用方法：运行X-One-Pipeline/tools/GloveCalibration.py，双手自然张开3s，生成GloveCalibration.json即可。
△若运行采集时没有GloveCalibration.json，则会改为采集未经作差校准的原始压力数据。

## 推荐采集流程：
1. 先做手套标定，更新 tools/GloveCalibration.json。
2. 修改 config/x-one-camera-glove.yml：串口和 /dev/video 设备号，选择bluetooth/usb。
3. 在图形终端运行：
```bash
bash scripts/GloveCamera_visual.sh --base_cfg x-one-camera-glove --task_name <your_task>
```
4. 在界面中设置 Dataset / Worker，点击 Start 开始采集。
5. 点击 Stop 保存当前 episode，数据写入 data/<task>/<type>/。

## 手套具体数据帧格式：
见飞书文档

## 常见问题汇总
1. 当前款相机貌似占两个端口，使用
```bash
ls /dev/video*
```
时会出现两个端口号。若运行采集时报错，可以尝试在yml中换另一个端口
2. 若运行采集时左右手收不到任何帧，可视化压力图表是一片白，查看是否是双手串口号填反了
3. 若使用usb时某一只手出现延迟，则检查GLOVE_PAIR_MODE是否写错
4. 若使用蓝牙时明显掉帧，则检查GLOVE_PAIR_MODE是否写错
5. 使用蓝牙时会小概率出现掉帧情况，尝试重启脚本来清空队列



# 各代码详细介绍：

## 1) src/robot/robot/x_one_glove.py

### 功能
- 定义机器人类型 x-one-glove（仅手套采集，不含相机/机械臂控制）。
- 在 set_up 中加载手套串口参数和标定文件，并启动 GloveSensor。
- 设定采集字段为 left_glove、right_glove、frame_count。

### 何时使用
- 只做双手手套数据采集。
- 不需要相机可视化界面时。

### 用法
- 配合 config/x-one-glove.yml，通过标准采集入口运行。

## 2) src/robot/sensor/glove_sensor.py

### 功能
- 负责左右手串口读取与帧解析。
- 按 marker AA 55 03 99 分帧。
- 每帧输出：
	- left_glove（bytes）
	- right_glove（bytes）
	- frame_count（左右可配对有效帧数）
- 支持标定补偿（从 GloveCalibration.json 读取）。

### 关键点
- 每次 get_information 会返回“当前可配对帧”的拼接字符串（ASCII bytes）。
- 数据格式保持采集原始格式，适配 hdf5 写入。

## 3) config/x-one-glove.yml

### 关键配置
- robot.type: x-one-glove
- robot.GLOVE_SERIALS.left / right: 左右手串口
- robot.GLOVE_BAUD_RATE: 串口波特率
- robot.GLOVE_CALIB_PATH: 标定文件路径
- collect.save_freq: 采样频率

### 用法
- 修改串口后，直接通过 collect.sh 启动（见第 1 节命令）。

## 4) tools/GloveCalibration.py

### 功能
- 用于生成/更新手套标定结果。
- 输出标定文件供 glove_sensor.py 在运行时读取。

### 推荐流程
1. 保持手套稳定并运行标定脚本。
2. 生成新的 GloveCalibration.json。
3. 在对应配置文件中确认 GLOVE_CALIB_PATH 指向该 json。

## 5) tools/GloveCalibration.json

### 功能
- 保存左右手标定偏置（left_hand / right_hand）。
- 被 glove_sensor.py 在 set_up 时加载。

### 用法
- 通常由 tools/GloveCalibration.py 生成。
- 若手套硬件或佩戴状态变化，建议重新标定并覆盖此文件。

## 6) config/x-one-camera-glove.yml

### 功能
- 融合配置：头部相机 + 双手手套。
- 对应机器人类型：x-one-camera-glove。

### 关键配置
- robot.CAMERA_SERIALS.head: 头相机设备（例如 /dev/video0）
- robot.GLOVE_SERIALS.left / right: 手套串口
- robot.GLOVE_BAUD_RATE
- robot.GLOVE_CALIB_PATH
- collect.type: x-one-camera-glove

### 使用场景
- 需要同时采集相机与手套，并在同一窗口可视化。

## 7) scripts/GloveCamera_visual.py

### 功能
- 图形化采集界面（PyQt5）。
- 中间显示头相机画面，左右显示手套压力矩阵（映射后 12x16）。
- 采集中支持 Start / Stop / Abort。
- 采集元数据写入 ratings.json。

### 启动参数
- --base_cfg: 配置名（不带 .yml），默认 x-one-camera-glove
- --task_name: 预设任务名
- --test_mode: 不连硬件，使用 Mock 数据

## 8) scripts/GloveCamera_visual.sh

### 功能
- GloveCamera_visual.py 的启动包装脚本。
- 自动切换到仓库根目录执行，避免相对路径问题。
- 在无图形环境时提前报错（DISPLAY/WAYLAND_DISPLAY 为空）。
