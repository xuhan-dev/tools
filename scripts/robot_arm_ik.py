import casadi                                                                       
import meshcat.geometry as mg
import numpy as np
import pinocchio as pin                             
import time
import os
from pinocchio import casadi as cpin    
from pinocchio.visualize import MeshcatVisualizer   




from utils.weighted_moving_filter import WeightedMovingFilter

class ArmIK:
    def __init__(self, Visualization = False):
        np.set_printoptions(precision=5, suppress=True, linewidth=200)

        self.Visualization = Visualization
        
        # Load the robot model with absolute path
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        urdf_file = os.path.join(project_root, 'urdf', 'rm_65_b_description.urdf')
        urdf_dir = os.path.join(project_root, 'urdf')
        
        self.robot = pin.RobotWrapper.BuildFromURDF(urdf_file, urdf_dir)
        # self.robot = pin.RobotWrapper.BuildFromURDF('path of urdf file', 'path of urdf folder')
        self.robot.model.addFrame(
            pin.Frame('L_ee',
                      self.robot.model.getJointId('joint6'),
                      pin.SE3(np.eye(3),
                              np.array([0.00,0,0]).T),
                      pin.FrameType.OP_FRAME)
        )
        
        # for i in range(self.reduced_robot.model.nframes):
        #     frame = self.reduced_robot.model.frames[i]
        #     frame_id = self.reduced_robot.model.getFrameId(frame.name)
        #     print(f"Frame ID: {frame_id}, Name: {frame.name}")
        for idx, name in enumerate(self.robot.model.names):
            print(f"{idx}: {name}")
        # Creating Casadi models and data for symbolic computing
        self.cmodel = cpin.Model(self.robot.model)
        self.cdata = self.cmodel.createData()

        # Creating symbolic variables
        self.cq = casadi.SX.sym("q", self.robot.model.nq, 1) 
        self.cTf_l = casadi.SX.sym("tf_l", 4, 4)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)

        # Get the hand joint ID and define the error function
        self.L_hand_id = self.robot.model.getFrameId("L_ee")

        self.translational_error = casadi.Function(
            "translational_error",
            [self.cq, self.cTf_l],
            [
                casadi.vertcat(
                    self.cdata.oMf[self.L_hand_id].translation - self.cTf_l[:3,3]                )
            ],
        )
        self.rotational_error = casadi.Function(
            "rotational_error",
            [self.cq, self.cTf_l],
            [
                casadi.vertcat(
                    cpin.log3(self.cdata.oMf[self.L_hand_id].rotation @ self.cTf_l[:3,:3].T)                )
            ],
        )

        # Defining the optimization problem
        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(self.robot.model.nq)
        self.var_q_last = self.opti.parameter(self.robot.model.nq)   # for smooth
        self.param_tf_l = self.opti.parameter(4, 4)
        self.param_tf_r = self.opti.parameter(4, 4)
        self.translational_cost = casadi.sumsqr(self.translational_error(self.var_q, self.param_tf_l))
        self.rotation_cost = casadi.sumsqr(self.rotational_error(self.var_q, self.param_tf_l))
        self.regularization_cost = casadi.sumsqr(self.var_q)
        self.smooth_cost = casadi.sumsqr(self.var_q - self.var_q_last)

        # Setting optimization constraints and goals
        self.opti.subject_to(self.opti.bounded(
            self.robot.model.lowerPositionLimit,
            self.var_q,
            self.robot.model.upperPositionLimit)
        )
        self.opti.minimize(50*self.translational_cost+self.rotation_cost + 0.02 * self.regularization_cost + 0.1 * self.smooth_cost)

        opts = {
            'ipopt':{
                'print_level': 0,
                'max_iter':50,
                'tol':1e-6
            },
            'print_time':False,# print or not
            'calc_lam_p':False # https://github.com/casadi/casadi/wiki/FAQ:-Why-am-I-getting-%22NaN-detected%22in-my-optimization%3F
        }
        self.opti.solver("ipopt", opts)

        self.init_data = np.zeros(self.robot.model.nq)
        self.smooth_filter = WeightedMovingFilter(np.array([0.4, 0.3, 0.2, 0.1]), 6)
        self.vis = None

        if self.Visualization:
            # Initialize the Meshcat visualizer for visualization
            self.vis = MeshcatVisualizer(self.robot.model, self.robot.collision_model, self.robot.visual_model)
            self.vis.initViewer(open=True) 
            self.vis.loadViewerModel("pinocchio") 
            self.vis.displayFrames(True, frame_ids=[107, 108], axis_length = 0.15, axis_width = 5)
            self.vis.display(pin.neutral(self.robot.model))

            # Enable the display of end effector target frames with short axis lengths and greater width.
            frame_viz_names = ['L_ee_target']
            FRAME_AXIS_POSITIONS = (
                np.array([[0, 0, 0], [1, 0, 0],
                          [0, 0, 0], [0, 1, 0],
                          [0, 0, 0], [0, 0, 1]]).astype(np.float32).T
            )
            FRAME_AXIS_COLORS = (
                np.array([[1, 0, 0], [1, 0.6, 0],
                          [0, 1, 0], [0.6, 1, 0],
                          [0, 0, 1], [0, 0.6, 1]]).astype(np.float32).T
            )
            axis_length = 0.1
            axis_width = 20
            for frame_viz_name in frame_viz_names:
                self.vis.viewer[frame_viz_name].set_object(
                    mg.LineSegments(
                        mg.PointsGeometry(
                            position=axis_length * FRAME_AXIS_POSITIONS,
                            color=FRAME_AXIS_COLORS,
                        ),
                        mg.LineBasicMaterial(
                            linewidth=axis_width,
                            vertexColors=True,
                        ),
                    )
                )
    # If the robot arm is not the same size as your arm :)
    def scale_arms(self, human_left_pose, human_right_pose, human_arm_length=0.60, robot_arm_length=0.75):
        scale_factor = robot_arm_length / human_arm_length
        robot_left_pose = human_left_pose.copy()
        robot_right_pose = human_right_pose.copy()
        robot_left_pose[:3, 3] *= scale_factor
        robot_right_pose[:3, 3] *= scale_factor
        return robot_left_pose, robot_right_pose

    def solve_ik(self, left_wrist, right_wrist, current_lr_arm_motor_q = None, current_lr_arm_motor_dq = None):
        if current_lr_arm_motor_q is not None:
            self.init_data = current_lr_arm_motor_q
        self.opti.set_initial(self.var_q, self.init_data)

        # left_wrist, right_wrist = self.scale_arms(left_wrist, right_wrist)
        if self.Visualization:
            self.vis.viewer['L_ee_target'].set_transform(left_wrist)   # for visualization
            self.vis.viewer['R_ee_target'].set_transform(right_wrist)  # for visualization

        self.opti.set_value(self.param_tf_l, left_wrist)
        self.opti.set_value(self.param_tf_r, right_wrist)
        self.opti.set_value(self.var_q_last, self.init_data) # for smooth

        try:
            sol = self.opti.solve()
            # sol = self.opti.solve_limited()

            sol_q = self.opti.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            if current_lr_arm_motor_dq is not None:
                v = current_lr_arm_motor_dq * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            self.init_data = sol_q

            sol_tauff = pin.rnea(self.robot.model, self.robot.data, sol_q, v, np.zeros(self.robot.model.nv))

            if self.Visualization:
                self.vis.display(sol_q)  # for visualization

            return sol_q, sol_tauff
        
        except Exception as e:
            print(f"ERROR in convergence, plotting debug info.{e}")

            sol_q = self.opti.debug.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            if current_lr_arm_motor_dq is not None:
                v = current_lr_arm_motor_dq * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            self.init_data = sol_q

            sol_tauff = pin.rnea(self.robot.model, self.robot.data, sol_q, v, np.zeros(self.robot.model.nv))

            print(f"sol_q:{sol_q} \nmotorstate: \n{current_lr_arm_motor_q} \nleft_pose: \n{left_wrist} \nright_pose: \n{right_wrist}")
            if self.Visualization:
                self.vis.display(sol_q)  # for visualization

            # return sol_q, sol_tauff
            return current_lr_arm_motor_q, np.zeros(self.robot.model.nv)
  
        
if __name__ == "__main__":
    # 测试ArmIK的单臂动态IK，参考C++风格
    arm_ik = ArmIK(Visualization=True)

    # 初始关节角度
    q_vec = np.deg2rad([90.0, 90.0, 90.0, 90.0, 90.0, 90.0])
    print("初始关节角度:", np.rad2deg(q_vec))

    # 获取初始末端位姿
    model = arm_ik.robot.model
    data = arm_ik.robot.data
    q = q_vec.copy()
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    ee_id = model.getFrameId("joint6")
    pose_init = data.oMf[ee_id]
    base_position = pose_init.translation.copy()
    base_rotation = pose_init.rotation.copy()

    print("初始末端位置:", base_position)
    print("初始末端旋转矩阵:\n", base_rotation)

    # 动态IK测试参数
    step = 0
    rotation_speed = 0.01
    noise_amplitude_rotation = 0.01
    noise_amplitude_translation = 0.001
    q_result_vec = q.copy()
    q_last_vec = q.copy()

    print("\n开始动态IK测试...\n")
    import math
    import random
    total_time = 0.0

    for iteration in range(1000):
        angle = rotation_speed * step
        target_pose = pin.SE3()
        if step <= 120:
            # 正向运动
            rot_y = pin.Quaternion(np.cos(angle/2), 0, np.sin(angle/2), 0).toRotationMatrix()
            target_pose.rotation = base_rotation @ rot_y
            translation_offset = np.array([
                0.15 * math.sin(angle) + random.gauss(0, noise_amplitude_translation),
                0.02 * step / 120.0 + random.gauss(0, noise_amplitude_translation),
                0.05 * math.cos(angle) + random.gauss(0, noise_amplitude_translation)
            ])
            target_pose.translation = base_position + translation_offset
        else:
            # 反向运动
            reverse_angle = rotation_speed * (240 - step)
            rot_y = pin.Quaternion(np.cos(reverse_angle/2), 0, np.sin(reverse_angle/2), 0).toRotationMatrix()
            target_pose.rotation = base_rotation @ rot_y
            translation_offset = np.array([
                0.01 * math.sin(reverse_angle) + random.gauss(0, noise_amplitude_translation),
                0.005 * (240 - step) / 120.0 + random.gauss(0, noise_amplitude_translation),
                0.01 * math.cos(reverse_angle) + random.gauss(0, noise_amplitude_translation)
            ])
            target_pose.translation = base_position + translation_offset

        # 可选：添加旋转噪声
        # noise_rot = pin.Quaternion(np.cos(random.gauss(0, noise_amplitude_rotation)/2), 0, 0, random.gauss(0, noise_amplitude_rotation/2)).toRotationMatrix()
        # target_pose.rotation = target_pose.rotation @ noise_rot

        print(f"=== 步骤 {step} (迭代 {iteration}) ===")
        print("目标位姿 平移:", target_pose.translation)
        print("目标位姿 旋转矩阵:\n", target_pose.rotation)

        # IK求解
        try:
            # 计算平均耗时
            start_time = time.time()
            sol_q, _ = arm_ik.solve_ik(target_pose.homogeneous, target_pose.homogeneous, current_lr_arm_motor_q=q_last_vec)
            end_time = time.time()
            
            print(f"IK求解时间: {end_time - start_time:.6f}秒")
            total_time += (end_time - start_time)
            print("IK求解成功: 关节角度(deg):", np.rad2deg(sol_q))
            # 正向运动学验证
            pin.forwardKinematics(model, data, sol_q)
            pin.updateFramePlacements(model, data)
            pose_result = data.oMf[ee_id]
            pos_error = np.linalg.norm(pose_result.translation - target_pose.translation)
            rot_error = np.linalg.norm(pose_result.rotation - target_pose.rotation)
            print(f"实际末端位置: {pose_result.translation}")
            print(f"位置误差: {pos_error:.6f}, 旋转误差: {rot_error:.6f}")
            q_last_vec = sol_q.copy()
        except Exception as e:
            print("IK求解失败:", e)

        step += 1
        if step > 240:
            step = 0
            print("\n--- 循环重置 ---\n")
        time.sleep(0.1)
    print(f"\n平均IK求解时间: {total_time :.6f}毫秒\n")