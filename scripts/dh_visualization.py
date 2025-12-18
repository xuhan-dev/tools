import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# 设置中文字体支持（如果系统没有中文字体，使用英文）
try:
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
except:
    pass

def dh_transform(theta, d, a, alpha):
    """DH变换矩阵"""
    return np.array([
        [np.cos(theta), -np.sin(theta)*np.cos(alpha),  np.sin(theta)*np.sin(alpha), a*np.cos(theta)],
        [np.sin(theta),  np.cos(theta)*np.cos(alpha), -np.cos(theta)*np.sin(alpha), a*np.sin(theta)],
        [0,              np.sin(alpha),               np.cos(alpha),              d],
        [0,              0,                            0,                           1]
    ])

def forward_kinematics(dh_params, joint_angles):
    """正运动学计算，返回末端变换矩阵和所有关节位置及变换矩阵"""
    T = np.eye(4)
    positions = [T[:3, 3]]
    transforms = [T.copy()]

    for i, param in enumerate(dh_params):
        theta = joint_angles[i] + param["offset"]
        T_i = dh_transform(theta, param["d"], param["a"], param["alpha"])
        T = T @ T_i
        positions.append(T[:3, 3])
        transforms.append(T.copy())

    return T, np.array(positions), transforms

def draw_coordinate_frame(ax, T, scale=50, linewidth=2):
    """绘制坐标系（X-红, Y-绿, Z-蓝）"""
    origin = T[:3, 3]
    x_axis = T[:3, 0] * scale
    y_axis = T[:3, 1] * scale
    z_axis = T[:3, 2] * scale
    
    ax.quiver(origin[0], origin[1], origin[2], x_axis[0], x_axis[1], x_axis[2], 
              color='red', linewidth=linewidth, arrow_length_ratio=0.3, alpha=0.8)
    ax.quiver(origin[0], origin[1], origin[2], y_axis[0], y_axis[1], y_axis[2], 
              color='green', linewidth=linewidth, arrow_length_ratio=0.3, alpha=0.8)
    ax.quiver(origin[0], origin[1], origin[2], z_axis[0], z_axis[1], z_axis[2], 
              color='blue', linewidth=linewidth, arrow_length_ratio=0.3, alpha=0.8)

def plot_robot_enhanced(positions, transforms, joint_angles, end_effector_pose, show_frames=True):
    """增强版机器人可视化"""
    fig = plt.figure(figsize=(18, 12))
    
    # 主3D视图
    ax1 = fig.add_subplot(2, 2, 1, projection='3d')
    plot_3d_view(ax1, positions, transforms, joint_angles, show_frames, "Main View (Isometric)")
    
    # XY平面视图 (Top View)
    ax2 = fig.add_subplot(2, 2, 2, projection='3d')
    plot_3d_view(ax2, positions, transforms, joint_angles, show_frames, "Top View (XY Plane)")
    ax2.view_init(elev=90, azim=-90)
    
    # XZ平面视图 (Front View)
    ax3 = fig.add_subplot(2, 2, 3, projection='3d')
    plot_3d_view(ax3, positions, transforms, joint_angles, show_frames, "Front View (XZ Plane)")
    ax3.view_init(elev=0, azim=-90)
    
    # 信息面板
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')
    plot_info_panel(ax4, positions, joint_angles, end_effector_pose)
    
    plt.tight_layout()
    plt.show()

def plot_3d_view(ax, positions, transforms, joint_angles, show_frames, title):
    """绘制3D视图"""
    # 绘制地面网格
    x_range = np.linspace(-500, 500, 11)
    y_range = np.linspace(-500, 500, 11)
    X, Y = np.meshgrid(x_range, y_range)
    Z = np.zeros_like(X)
    ax.plot_surface(X, Y, Z, alpha=0.1, color='gray', linewidth=0.5, edgecolors='gray')
    
    # 绘制连杆（更粗的线条）
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 
            'o-', linewidth=3, markersize=8, color='steelblue', 
            markerfacecolor='orange', markeredgecolor='black', markeredgewidth=2,
            label='Robot Links')
    
    # 标注关节编号
    for i, pos in enumerate(positions):
        ax.text(pos[0], pos[1], pos[2], f'  J{i}', fontsize=9, color='darkred', weight='bold')
    
    # 绘制坐标系
    if show_frames:
        # 基座坐标系（更大）
        draw_coordinate_frame(ax, transforms[0], scale=100, linewidth=3)
        # 各关节坐标系
        for i in range(1, len(transforms)-1):
            draw_coordinate_frame(ax, transforms[i], scale=60, linewidth=2)
        # 末端坐标系（最大）
        draw_coordinate_frame(ax, transforms[-1], scale=120, linewidth=3)
    
    # 高亮末端执行器
    end_pos = positions[-1]
    ax.scatter([end_pos[0]], [end_pos[1]], [end_pos[2]], 
               c='red', s=200, marker='*', edgecolors='darkred', 
               linewidths=2, label='End Effector', zorder=10)
    
    # 设置坐标轴
    max_range = max(np.ptp(positions, axis=0))
    mid = positions.mean(axis=0)
    ax.set_xlim(mid[0] - max_range/1.5, mid[0] + max_range/1.5)
    ax.set_ylim(mid[1] - max_range/1.5, mid[1] + max_range/1.5)
    ax.set_zlim(0, max_range*1.2)
    
    ax.set_xlabel('X (mm)', fontsize=10, weight='bold')
    ax.set_ylabel('Y (mm)', fontsize=10, weight='bold')
    ax.set_zlabel('Z (mm)', fontsize=10, weight='bold')
    ax.set_title(title, fontsize=12, weight='bold', pad=10)
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)

def plot_info_panel(ax, positions, joint_angles, end_effector_pose):
    """信息面板显示"""
    info_text = "=" * 50 + "\n"
    info_text += "   Robot Status Information\n"
    info_text += "=" * 50 + "\n\n"
    
    # 关节角度
    info_text += "Joint Angles:\n"
    for i, angle in enumerate(joint_angles):
        info_text += f"  J{i+1}: {np.rad2deg(angle):7.2f}deg ({angle:7.4f} rad)\n"
    
    info_text += "\nJoint Positions (mm):\n"
    for i, pos in enumerate(positions):
        info_text += f"  J{i}: [{pos[0]:7.2f}, {pos[1]:7.2f}, {pos[2]:7.2f}]\n"
    
    # 末端执行器信息
    info_text += "\n" + "=" * 50 + "\n"
    info_text += "End Effector:\n"
    info_text += f"  Position (mm):\n"
    info_text += f"    X: {end_effector_pose[0]:8.2f}\n"
    info_text += f"    Y: {end_effector_pose[1]:8.2f}\n"
    info_text += f"    Z: {end_effector_pose[2]:8.2f}\n"
    
    # 距离基座的距离
    distance = np.linalg.norm(end_effector_pose)
    info_text += f"\n  Distance from Base: {distance:.2f} mm\n"
    
    # 工作空间范围
    info_text += "\nWorkspace:\n"
    info_text += f"  X Range: [{positions[:, 0].min():.1f}, {positions[:, 0].max():.1f}] mm\n"
    info_text += f"  Y Range: [{positions[:, 1].min():.1f}, {positions[:, 1].max():.1f}] mm\n"
    info_text += f"  Z Range: [{positions[:, 2].min():.1f}, {positions[:, 2].max():.1f}] mm\n"
    
    # 总连杆长度
    total_length = sum(np.linalg.norm(positions[i+1] - positions[i]) for i in range(len(positions)-1))
    info_text += f"\n  Total Link Length: {total_length:.2f} mm\n"
    
    # 连杆段长度
    info_text += "\nLink Segments:\n"
    for i in range(len(positions)-1):
        length = np.linalg.norm(positions[i+1] - positions[i])
        info_text += f"  Link {i}->{i+1}: {length:.2f} mm\n"
    
    ax.text(0.05, 0.95, info_text, transform=ax.transAxes, 
            fontsize=9, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))


# =========================
# 主程序
# =========================
if __name__ == "__main__":
    # DH 参数（单位：mm, rad）
    dh_params = [
        {"d": 267,   "a": 0,    "alpha": -np.pi/2,        "offset": 0},
        {"d": 0,     "a": 289.48866,    "alpha": 0, "offset": -1.3849179},
        {"d": 0,     "a": 77.5,  "alpha": -np.pi/2,"offset":  1.3849179},
        {"d": 342.5, "a": 0, "alpha": np.pi/2, "offset": 0},
        {"d": 0,     "a": 76,    "alpha": -np.pi/2,  "offset": 0},
        {"d": 97,    "a": 0,   "alpha": 0, "offset": 0},
    ]

    # 关节角（rad）- 可以修改这里来测试不同姿态
    joint_angles = np.deg2rad([0, 0, 0, 0, 0, 0])
    
    print("=" * 70)
    print("  6-DOF Robot Forward Kinematics Visualization".center(70))
    print("=" * 70)
    print(f"\nInput Joint Angles (deg): {np.rad2deg(joint_angles).round(2)}")
    
    # 正运动学计算
    T_06, positions, transforms = forward_kinematics(dh_params, joint_angles)
    
    # 末端执行器位姿
    end_effector_pos = T_06[:3, 3]
    
    print(f"\nEnd Effector Position (mm): [{end_effector_pos[0]:.2f}, {end_effector_pos[1]:.2f}, {end_effector_pos[2]:.2f}]")
    print(f"Distance from Base: {np.linalg.norm(end_effector_pos):.2f} mm")
    
    # 旋转矩阵转欧拉角（ZYX）
    R = T_06[:3, :3]
    # 简化的欧拉角计算
    if R[2, 0] < 1:
        if R[2, 0] > -1:
            pitch = np.arcsin(-R[2, 0])
            yaw = np.arctan2(R[1, 0], R[0, 0])
            roll = np.arctan2(R[2, 1], R[2, 2])
        else:
            pitch = np.pi / 2
            yaw = -np.arctan2(-R[1, 2], R[1, 1])
            roll = 0
    else:
        pitch = -np.pi / 2
        yaw = np.arctan2(-R[1, 2], R[1, 1])
        roll = 0
    
    print(f"End Effector Orientation (Roll, Pitch, Yaw): [{np.rad2deg(roll):.2f}deg, {np.rad2deg(pitch):.2f}deg, {np.rad2deg(yaw):.2f}deg]")
    
    # DH参数表格
    print("\n" + "=" * 70)
    print("DH Parameters Table:")
    print("-" * 70)
    print(f"{'Joint':<8} {'d (mm)':<12} {'a (mm)':<12} {'alpha (rad)':<15} {'offset (rad)':<15}")
    print("-" * 70)
    for i, param in enumerate(dh_params):
        print(f"J{i+1:<7} {param['d']:<12.2f} {param['a']:<12.2f} {param['alpha']:<15.4f} {param['offset']:<15.4f}")
    print("=" * 70)
    
    print("\nStarting enhanced visualization...\n")
    
    # 增强版可视化
    plot_robot_enhanced(positions, transforms, joint_angles, end_effector_pos, show_frames=True)
