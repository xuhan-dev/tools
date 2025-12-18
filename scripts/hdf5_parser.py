import h5py
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_group_data(group_data):
    """可视化组数据的辅助函数"""
    for key in group_data.keys():
        data = group_data[key]
        print(f"Visualizing {key} with shape {data.shape}")
        plt.figure()
        if data.ndim == 1:
            plt.plot(data)
            plt.title(f"{key} over time")
            plt.xlabel("Time step")
            plt.ylabel(key)
        elif data.ndim == 2:
            for i in range(data.shape[1]):
                plt.plot(data[:, i], label=f"{key}_{i}")
            plt.title(f"{key} components over time")
            plt.xlabel("Time step")
            plt.ylabel(key)
            plt.legend()
        else:
            print(f"Data for {key} has unsupported dimensions: {data.ndim}")
        plt.show()

def explore_and_plot(file_path):
    """遍历HDF5文件并可视化数据"""
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return

    print(f"\n正在打开文件: {file_path}")
    
    with h5py.File(file_path, 'r') as f:
        # 打印文件结构
        print("\n--- HDF5 文件结构 ---")
        def print_attrs(name, obj):
            print(name)
            for key, val in obj.attrs.items():
                print(f"    Attribute: {key} = {val}")
        f.visititems(print_attrs)
        print("---------------------\n")
        
        # 检查时间戳
        if "timestamps" in f:
            if "actions" in f["timestamps"]:
                ts_act = f["timestamps"]["actions"]
                print(f"Found timestamps/actions: {ts_act.shape}")
                if ts_act.shape[0] == 0:
                    print("WARNING: timestamps/actions is EMPTY!")
            if "observations" in f["timestamps"]:
                ts_obs = f["timestamps"]["observations"]
                print(f"Found timestamps/observations: {ts_obs.shape}")
            else:
                print("timestamps/observations NOT found")
        else:
            print("timestamps group NOT found")

        # 检查动作和观测
        if "actions" in f:
            print(f"Actions group members: {list(f['actions'].keys())}")
            if "right_arm_cmd" in f["actions"]:
                actions = f["actions"]
                print(f"Found right_arm_cmd: {list(actions.keys())} ")
                plot_group_data(actions)
            else:
                print("right_arm_cmd NOT found in actions")
        else:
            print("actions group NOT found")
            
        if "observations" in f:
            print(f"Observations group members: {list(f['observations'].keys())}")
            if "states" in f["observations"]:
                observations = f["observations"]["states"]
                print(f"Found states: {list(f['observations']['states'].keys())} ")
                plot_group_data(observations)
            else:
                print("states NOT found in observations")
                
if __name__ == "__main__":
    # 示例文件路径
    file_name = "data/example_data.hdf5"
    
    # 解析并可视化
    explore_and_plot(file_name)
