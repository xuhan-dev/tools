# 机器人工具集 (Robot Tools)

这个工具集包含用于机器人运动学分析和数据处理的实用脚本。

## 📋 目录结构

```
tools/
├── README.md                     # 项目说明文档
├── requirements.txt              # Python依赖
├── scripts/                      # 脚本目录
│   ├── dh_visualization.py       # DH参数可视化工具
│   ├── hdf5_parser.py            # HDF5数据解析工具
│   ├── robot_arm_ik.py           # 机器人逆运动学求解器
│   └── utils/                    # 工具模块
│       └── weighted_moving_filter.py
└── urdf/                         # URDF模型文件
    └── rm_65_b_description.urdf  # RM 65-B机器人模型
```

## 🛠️ 功能模块

### 1. DH参数可视化工具 (`dh_visualization.py`)

用于6自由度机器人的DH参数正运动学计算和可视化。

**主要功能：**
- DH变换矩阵计算
- 正运动学求解
- 多视角3D可视化（主视图、俯视图、正视图）
- 坐标系显示（X-红，Y-绿，Z-蓝）
- 关节信息面板展示
- 工作空间分析

**使用方法：**
```bash
python scripts/dh_visualization.py
```

**可配置参数：**
- `dh_params`: DH参数表（d, a, alpha, offset）
- `joint_angles`: 关节角度（单位：弧度或度）

**输出信息：**
- 末端执行器位置和姿态
- 关节位置坐标
- 工作空间范围
- 连杆长度统计
- DH参数表格

### 2. HDF5数据解析工具 (`hdf5_parser.py`)

用于解析和可视化HDF5格式的机器人数据。

**主要功能：**
- HDF5文件结构遍历
- 时间戳数据提取
- 动作数据（actions）可视化
- 观测数据（observations/states）可视化
- 自动适配1D和2D数据的绘图

**使用方法：**
```bash
# 修改文件中的文件路径
file_name = "/path/to/your/episode_data.hdf5"

# 运行脚本
python scripts/hdf5_parser.py
```

**支持的数据结构：**
- `timestamps/actions`: 动作时间戳
- `timestamps/observations`: 观测时间戳
- `actions/right_arm_cmd`: 右臂控制命令
- `observations/states`: 状态观测数据

### 3. 机器人逆运动学求解器 (`robot_arm_ik.py`)

基于Pinocchio和CasADi的高性能机器人逆运动学求解器，支持实时动态IK求解。

**主要功能：**
- 基于URDF模型的机器人建模
- CasADi符号计算优化求解
- 实时动态逆运动学（IK）求解
- Meshcat 3D可视化
- 平滑滤波器（加权移动平均）
- 关节限位约束
- 位置和姿态误差最小化
- 正则化和平滑性优化

**使用方法：**
```bash
# 基本使用（带可视化）
python scripts/robot_arm_ik.py

# 在代码中使用
from scripts.robot_arm_ik import ArmIK
import numpy as np

# 初始化（带可视化）
arm_ik = ArmIK(Visualization=True)

# 准备目标位姿（4x4齐次变换矩阵）
target_pose = np.eye(4)
target_pose[:3, 3] = [0.3, 0.2, 0.5]  # 目标位置

# 求解IK（左右臂，这里示例只用左臂）
q_solution, tau = arm_ik.solve_ik(
    left_wrist=target_pose,
    right_wrist=target_pose,
    current_lr_arm_motor_q=current_joint_angles,  # 可选：当前关节角
    current_lr_arm_motor_dq=current_joint_velocities  # 可选：当前关节速度
)
```

**优化目标：**
- 位置误差最小化（权重：50）
- 姿态误差最小化（权重：1）
- 关节角正则化（权重：0.02）
- 运动平滑性（权重：0.1）

**技术特点：**
- 使用IPOPT优化器进行非线性优化
- 支持自定义关节限位
- 加权移动平均滤波器平滑输出
- 错误处理和调试信息输出
- 测试模式包含动态轨迹跟踪示例

## 📦 依赖安装

```bash
pip install numpy matplotlib h5py pinocchio casadi meshcat
```

或使用requirements.txt：
```bash
pip install -r requirements.txt
```

**依赖说明：**
- `numpy`: 数值计算
- `matplotlib`: 数据可视化
- `h5py`: HDF5文件处理
- `pinocchio`: 机器人运动学/动力学库
- `casadi`: 符号计算和优化
- `meshcat`: 3D可视化

## 🎯 使用示例

### 示例1：可视化机器人运动学

```python
import numpy as np
from scripts.dh_visualization import forward_kinematics, plot_robot_enhanced

# 定义DH参数
dh_params = [
    {"d": 267,   "a": 0,         "alpha": -np.pi/2, "offset": 0},
    {"d": 0,     "a": 289.48866, "alpha": 0,        "offset": -1.3849179},
    {"d": 0,     "a": 77.5,      "alpha": -np.pi/2, "offset": 1.3849179},
    {"d": 342.5, "a": 0,         "alpha": np.pi/2,  "offset": 0},
    {"d": 0,     "a": 76,        "alpha": -np.pi/2, "offset": 0},
    {"d": 97,    "a": 0,         "alpha": 0,        "offset": 0},
]

# 设置关节角度
joint_angles = np.deg2rad([0, 30, -45, 0, 90, 0])

# 计算正运动学
T_06, positions, transforms = forward_kinematics(dh_params, joint_angles)

# 可视化
end_effector_pos = T_06[:3, 3]
plot_robot_enhanced(positions, transforms, joint_angles, end_effector_pos, show_frames=True)
```

### 示例2：解析HDF5数据

```python
from scripts.hdf5_parser import explore_and_plot

# 解析并可视化HDF5文件
file_path = "/path/to/episode_data.hdf5"
explore_and_plot(file_path)
```

### 示例3：机器人逆运动学求解

```python
from scripts.robot_arm_ik import ArmIK
import numpy as np
import pinocchio as pin

# 初始化IK求解器
arm_ik = ArmIK(Visualization=True)

# 设置目标位姿
target_pose = pin.SE3()
target_pose.translation = np.array([0.4, 0.3, 0.5])
target_pose.rotation = np.eye(3)  # 或自定义旋转矩阵

# 当前关节角度（可选，用于平滑优化）
current_q = np.deg2rad([0, 30, 45, 0, 90, 0])

# 求解IK
joint_angles, joint_torques = arm_ik.solve_ik(
    left_wrist=target_pose.homogeneous,
    right_wrist=target_pose.homogeneous,
    current_lr_arm_motor_q=current_q
)

print("求解的关节角度:", np.rad2deg(joint_angles))
```

## 📝 注意事项

1. **DH可视化工具：**
   - 单位：长度为毫米(mm)，角度为弧度(rad)
   - 坐标系遵循DH标准约定
   - 可通过修改`joint_angles`测试不同机器人姿态

2. **HDF5解析工具：**
   - 确保文件路径正确
   - 支持嵌套的HDF5数据结构
   - 自动打印文件结构和属性信息

3. **逆运动学求解器：**
   - URDF文件路径自动处理，无需手动配置
   - 首次运行会打开Meshcat可视化窗口
   - 优化求解时间约为几毫秒到几十毫秒
   - 如果求解失败，会输出调试信息
   - 支持实时动态轨迹跟踪

## 🔧 自定义配置

### 修改DH参数

在`dh_visualization.py`中找到`dh_params`变量并修改：

```python
dh_params = [
    {"d": your_d, "a": your_a, "alpha": your_alpha, "offset": your_offset},
    # ... 添加更多关节
]
```

### 修改可视化样式

可以调整以下参数：
- `scale`: 坐标轴长度（默认50-120mm）
- `linewidth`: 线条粗细
- `figsize`: 图像尺寸
- `view_init(elev, azim)`: 视角

## 📄 许可证

本项目仅供学习和研究使用。

## 👤 作者

xuhan

## 📅 更新日期

2025-12-18
