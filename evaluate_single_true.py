import torch
from formular.vector_FSO import *
from formular.THz_Link import *
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
import os 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n_episodes = 2500
n_steps_test = 500

# Tham số mô phỏng
area_size = 1500
num_cells = 12
cell_size = 120
num_users = 200
num_uav = 3
H_OGS = 250
H_atm = 20000
radius = 250
num_steps = 300
STEP = 20

# DQN params
action_size = 5
batch_size = 64
gamma = 0.99
epsilon_start = 1.0
epsilon_min = 0.05
epsilon_decay = (epsilon_start - epsilon_min) / (3000 * 300 * 0.75)
learning_rate = 0.001


class QNetwork(nn.Module):

    def __init__(self, n_observations, n_actions):
        # Define the architecture of the DQN
        super(QNetwork, self).__init__()
        self.layer1 = nn.Linear(n_observations, 256)
        self.layer2 = nn.Linear(256, 128)
        self.layer3 = nn.Linear(128, 64)
        self.layer4 = nn.Linear(64, n_actions)


    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = F.relu(self.layer3(x))
        return self.layer4(x)
#user
import numpy as np


def simulate_user_mobility(n_users, n_steps, center=750, distribution="normal", n_hotspot=1):
    """
    Simulate user mobility over multiple steps, with only 20% of users moving.
    Movement is continuous based on speed and direction, similar to update_pos_GU in version 1.

    Args:
        n_users (int): Number of users.
        n_steps (int): Number of time steps.
        center (float): Half of the area size (default=750 for area_size=1500).
        distribution (str): User distribution type ("normal" or "uniform").
        n_hotspot (int): Number of hotspots for normal distribution.

    Returns:
        positions: np.ndarray of shape (n_users, n_steps, 2)
    """
    # Initialize arrays
    positions = np.zeros((n_users, n_steps, 2))
    n_mobile = int(0.2 * n_users)  # 20% of users move
    mobile_indices = np.random.choice(n_users, n_mobile, replace=False)
    static_indices = [i for i in range(n_users) if i not in mobile_indices]

    # Parameters for movement (from update_pos_GU)
    alpha = 0.5
    s_avr = 0.67  # Average speed in m/s
    delta_t = 1.0  # Time step duration

    # Initialize speed and direction for mobile users
    speeds = np.zeros(n_users)
    directions = np.random.uniform(0, 360, n_users)  # Current direction
    d_avr = directions.copy()  # Average direction

    # Generate initial positions (same as pos_GU_gen in version 1)
    if distribution == "normal":
        if n_hotspot > 1:
            spot_centers = []
            for _ in range(n_hotspot):
                mean = np.random.uniform(300, center * 2 - 300, 2)
                spot_centers.append(mean)

            spot_users = [0]
            while any(np.array(spot_users) <= 0):
                nums = np.random.normal(n_users // n_hotspot, 20, size=n_hotspot)
                spot_users = [int(num) for num in nums]
                spot_users[-1] = n_users - sum(spot_users[:-1])

            idx = 0
            for i in range(n_hotspot):
                count = spot_users[i]
                group = np.arange(idx, idx + count)
                init_pos = np.random.normal(spot_centers[i], 200, (count, 2))
                positions[group, 0, :] = init_pos
                idx += count
        else:
            mean = np.random.uniform(300, center * 2 - 300, 2)
            positions[:, 0, :] = np.random.normal(mean, 300, (n_users, 2))
    elif distribution == "uniform":
        positions[:, 0, :] = np.random.uniform(0, center * 2, (n_users, 2))

    # Clip initial positions to boundaries
    positions[:, 0, :] = np.clip(positions[:, 0, :], 0, center * 2)

    # Copy initial positions for static users across all steps
    positions[static_indices, :, :] = positions[static_indices, 0, :][:, None, :]

    # Update positions for mobile users
    for t in range(1, n_steps):
        positions[:, t, :] = positions[:, t - 1, :].copy()  # Copy previous positions
        for i in mobile_indices:
            # Update speed and direction
            s_x = np.random.normal(0, 1)
            d_x = np.random.normal(0, 45)
            speeds[i] = alpha * speeds[i] + (1 - alpha) * s_avr + np.sqrt(1 - alpha ** 2) * s_x
            directions[i] = alpha * directions[i] + (1 - alpha) * d_avr[i] + np.sqrt(1 - alpha ** 2) * d_x

            # Calculate new position
            x_i = positions[i, t - 1, 0] + speeds[i] * np.cos(np.radians(directions[i])) * delta_t
            y_i = positions[i, t - 1, 1] + speeds[i] * np.sin(np.radians(directions[i])) * delta_t

            # Handle boundaries by changing average direction (d_avr)
            if x_i > center * 2 and y_i > center * 2:
                d_avr[i] = 225
                x_i = center * 2
                y_i = center * 2
            elif x_i > center * 2 and y_i < 0:
                d_avr[i] = 135
                x_i = center * 2
                y_i = 0
            elif x_i < 0 and y_i < 0:
                d_avr[i] = 45
                x_i = 0
                y_i = 0
            elif x_i < 0 and y_i > center * 2:
                d_avr[i] = 315
                x_i = 0
                y_i = center * 2
            elif x_i > center * 2:
                x_i = center * 2
                d_avr[i] = 180
            elif x_i < 0:
                x_i = 0
                d_avr[i] = 0
            elif y_i > center * 2:
                y_i = center * 2
                d_avr[i] = 270
            elif y_i < 0:
                y_i = 0
                d_avr[i] = 90

            positions[i, t, :] = [x_i, y_i]

    return positions

def build_user_heatmap(user_positions_t, area_size=1500, cell_size=250):
    num_cells = area_size // cell_size
    heatmap = np.zeros((num_cells, num_cells))
    for x, y in user_positions_t:
        col = int(x // cell_size)
        row = int(y // cell_size)
        if col == num_cells:
            col -= 1
        if row == num_cells:
            row -= 1
        if 0 <= row < num_cells and 0 <= col < num_cells:
            heatmap[row, col] += 1

    heatmap = heatmap / np.max(heatmap) if np.max(heatmap) > 0 else heatmap
    return heatmap
#cloud
import torch
import torch.nn.functional as F

import torch

MIN_POINTS = 4

def get_full_cloud_torch(cloud_size = 6, clwc_range = [0.5, 7.5], device='cpu'):
    n_cloud = 5
    full_cloud = torch.ones((cloud_size, cloud_size * n_cloud), device=device) * MIN_POINTS

    centers = torch.rand(n_cloud, device=device) * cloud_size

    for i, center in enumerate(centers):
        # 225 điểm mây quanh mỗi tâm
        points = torch.randn((225, 2), device=device) * 1.5 + center

        points[:, 1] += i * cloud_size

        # Clip các điểm ra ngoài vùng [0, width]
        points[:, 0] = torch.clamp(points[:, 0], 0, cloud_size - 1)
        points[:, 1] = torch.clamp(points[:, 1], 0, cloud_size * n_cloud - 1)

        # Chuyển về int index để cập nhật full_cloud
        x = points[:, 0].long()
        y = points[:, 1].long()

        full_cloud.index_put_((x, y), torch.ones_like(x, dtype=full_cloud.dtype), accumulate=True)

    full_cloud = clwc_range[1] * MIN_POINTS / full_cloud
    # Giả sử cloud_map là tensor có shape (H, W)
    cloud_map = full_cloud.unsqueeze(0).unsqueeze(0)  # thêm batch & channel -> (1, 1, H, W)

    # Interpolate
    upscaled_cloud = F.interpolate(cloud_map, size=(1500, 7500), mode='nearest')


    return upscaled_cloud

# def get_clwc_map(t, cloud_map):
#     num_cells = 10         # 10x10 cell
#     cell_size = 150        # mỗi cell là 150x150
#     region_size = num_cells * cell_size  # 1500
#
#     shift = int(10 * t)
#     max_shift = cloud_map.shape[1] - region_size
#     shift = min(shift, max_shift)
#
#     region = cloud_map[:, shift:shift + region_size]
#
#     clwc = np.zeros((num_cells, num_cells))
#     for i in range(num_cells):
#         for j in range(num_cells):
#             cell = region[i * cell_size:(i + 1) * cell_size, j * cell_size:(j + 1) * cell_size]
#             clwc[i, j] = np.mean(cell) if cell.size > 0 else 0
#
#     clwc = clwc / 7.5
#     return region, clwc  # Trả về ma trận 10x10
def get_clwc_map(t, cloud_map):
    num_cells = 10         # 10x10 cell
    cell_size = 150        # mỗi cell là 150x150
    region_size = num_cells * cell_size  # 1500

    shift = int(10 * t)
    width = cloud_map.shape[1]

    if shift + region_size <= width:
        # Trường hợp đủ dài, cắt bình thường
        region = cloud_map[:, shift : shift + region_size]
    else:
        # Wrap-around: phần đầu + phần cuối
        end_part = cloud_map[:, shift:]
        start_part = cloud_map[:, :region_size - (width - shift)]
        region = np.concatenate([end_part, start_part], axis=1)

    # Chia thành ô 10x10 và tính trung bình
    clwc = np.zeros((num_cells, num_cells))
    for i in range(num_cells):
        for j in range(num_cells):
            cell = region[i * cell_size:(i + 1) * cell_size,
                          j * cell_size:(j + 1) * cell_size]
            clwc[i, j] = np.mean(cell) if cell.size > 0 else 0

    clwc = clwc / 7.5
    return region, clwc


def build_observations_vector_single(uav_pos, user_pos, clwc_map, alpha, beta, area_size=1500, num_cells=12):
    obs_list = []

    uav_xy_norm = uav_pos[:, :2] / area_size

    for i in range(num_uav):
        served_mask = (alpha[:, i] == 1) | (beta == 1)
        served_users_xy = user_pos[served_mask]
        user_heat = build_user_heatmap(served_users_xy, area_size=area_size)
        obs_vector = np.concatenate([uav_xy_norm[i], user_heat.flatten(), clwc_map.flatten()])
        obs_list.append(obs_vector)

    obs_batch = np.stack(obs_list, axis=0).astype(np.float32)
    return torch.tensor(obs_batch, device=device)


# Di chuyển UAV
def move_uavs(uav_pos, actions):
    moved = uav_pos.copy().astype(np.float32)
    for i, a in enumerate(actions):
        if a == 0: moved[i][0] += STEP
        elif a == 1: moved[i][0] -= STEP
        elif a == 2: moved[i][1] += STEP
        elif a == 3: moved[i][1] -= STEP
        elif a == 4: pass
        moved[i][0] = np.clip(moved[i][0], 0, area_size - 1)
        moved[i][1] = np.clip(moved[i][1], 0, area_size - 1)
        # moved[i][2] = H_OGS
    return moved



def user_association_and_reward_opti_single(uav_pos, user_pos_np, clwc_map_t, HAP_position, actions, t, device="cuda"):
    import torch, numpy as np, time
    from torch import sqrt

    with torch.no_grad():
        t0 = time.time()

        num_users = user_pos_np.shape[0]
        num_uav = uav_pos.shape[0]

        if user_pos_np.shape[1] == 2:
            user_pos_np = np.hstack([user_pos_np, np.zeros((num_users, 1))])

        HAP_pos_torch = torch.tensor(HAP_position, dtype=torch.float32, device=device)
        if not isinstance(user_pos_np, torch.Tensor):
            user_pos = torch.tensor(user_pos_np, dtype=torch.float32, device=device)
        else:
            user_pos = user_pos_np.detach().to(torch.float32).to(device)

        if not isinstance(uav_pos, torch.Tensor):
            uav_pos_torch = torch.tensor(uav_pos, dtype=torch.float32, device=device)
        else:
            uav_pos_torch = uav_pos.detach().to(torch.float32).to(device)

        if not isinstance(clwc_map_t, torch.Tensor):
            clwc_map_torch = torch.tensor(clwc_map_t, dtype=torch.float32, device=device)
        else:
            clwc_map_torch = clwc_map_t.detach().to(torch.float32).to(device)

        Rthres = torch.tensor(0.6e9, device=device)
        w, p = 0.3, 0.5

        x_idx = uav_pos_torch[:, 0].long().clamp(0, clwc_map_torch.shape[1] - 1)
        y_idx = uav_pos_torch[:, 1].long().clamp(0, clwc_map_torch.shape[0] - 1)
        Lc = clwc_map_torch[y_idx, x_idx]

        CFSO = compute_avg_fso_capacity_torch(
            x_h=HAP_pos_torch[0], y_h=HAP_pos_torch[1], z_h=HAP_pos_torch[2],
            x_uav=uav_pos_torch[:, 0], y_uav=uav_pos_torch[:, 1], z_uav=uav_pos_torch[:, 2],
            Lc=Lc, H_cl=torch.tensor(2000.0, device=device), PARAMS=PARAMS, device=device
        )

        cfso_remaining = CFSO.clone().cpu().numpy()

        dists = torch.norm(user_pos[:, :2].unsqueeze(1) - uav_pos_torch[:, :2], dim=2)
        in_range = dists <= radius
        all_uav_rates = cal_R_UAV_batch(user_pos, uav_pos_torch)
        hap_rates = cal_R_HAP_batch(user_pos, HAP_pos_torch)
        better_than_HAP = all_uav_rates > hap_rates.unsqueeze(1)
        valid = in_range & better_than_HAP
        valid = valid.clone().cpu().numpy()
        all_uav_rates_2 = all_uav_rates.clone().cpu().numpy()

        alpha = np.zeros((num_users, num_uav), dtype=np.float32)
        beta = np.ones(num_users, dtype=np.float32)
        RUAV = np.zeros(num_uav, dtype=np.float32)

        for n in range(num_users):
            candidates = np.where(valid[n])[0]
            if candidates.size == 0:
                continue
            rates = all_uav_rates_2[n, candidates]
            sorted_idx = np.argsort(rates)[::-1]

            for idx in sorted_idx:
                uav_idx = candidates[idx]
                rate = rates[idx]
                if cfso_remaining[uav_idx] >= rate:
                    alpha[n, uav_idx] = 1
                    beta[n] = 0
                    RUAV[uav_idx] += rate
                    cfso_remaining[uav_idx] -= rate
                    break

        RUAV = torch.from_numpy(RUAV).to(device)
        delta = uav_pos_torch[:, :2].unsqueeze(1) - uav_pos_torch[:, :2].unsqueeze(0)
        dists_uav = torch.norm(delta, dim=2)
        overlaps = (dists_uav < 2 * radius) & (~torch.eye(num_uav, device=device, dtype=torch.bool))
        nc = overlaps.sum(dim=1)
        total_rate = torch.sum(RUAV)
        total_capac = torch.sum(CFSO)
        thres = 3 * Rthres
        sqrt_sum = torch.sqrt((total_rate * total_capac / thres ** 2))
        r_global = sqrt_sum - (0.0 if torch.all(RUAV > Rthres) else 1.0)

        sqrt_term = torch.sqrt((RUAV / Rthres) * (CFSO / Rthres))
        r_local = torch.where(RUAV > Rthres, sqrt_term , sqrt_term  - 1)

        r_total = w * r_global + (1 - w) * r_local
        rewards = r_total.tolist()
        return rewards, alpha, beta, RUAV.cpu().numpy(),CFSO.cpu().numpy()


def evaluate_trained_policy(
    device=device,
    save_dir="/kaggle/input/models/trangng71/dean2894/pytorch/default/1",
    episode_to_load=str(n_episodes ),
    n_steps_test=n_steps_test,
):
    # 1. Khởi tạo mạng Q và load trọng số đã huấn luyện (138 = 2 + 6*6 + 10*10)
    Q_nets = [QNetwork(138, action_size).to(device) for _ in range(num_uav)]
    for i in range(num_uav):
        path = f"{save_dir}/target_q_net_{i}_ep{episode_to_load}.pt"
        Q_nets[i].load_state_dict(torch.load(path, map_location=device))
        Q_nets[i].eval()

    # 2. Khởi tạo môi trường mô phỏng (dùng chung cho n_steps_test bước)
    cloud_map_tensor = get_full_cloud_torch(device=device)          # (1, 1, 1500, 7500)
    cloud_map_np = cloud_map_tensor.squeeze(0).squeeze(0).cpu().numpy()  # (1500, 7500)

    user_positions = simulate_user_mobility(num_users, n_steps_test, center=area_size / 2)
    HAP_position = np.array([area_size / 2, area_size / 2, H_atm], dtype=np.float32)

    uav_pos = np.zeros((num_uav, 3), dtype=np.float32)
    uav_pos[:, 0] = np.random.randint(0, area_size, size=num_uav)
    uav_pos[:, 1] = np.random.randint(0, area_size, size=num_uav)
    uav_pos[:, 2] = H_OGS

    alpha, beta = None, None
    RUAV_log, CFSO_log, uav_traj, uav_rewards, alpha_log = [], [], [], [], []

    # 3. Chạy vòng lặp đánh giá
    for t in range(n_steps_test):
        region_t, clwc_map_t = get_clwc_map(t, cloud_map_np)
        user_pos_t = user_positions[:, t, :]

        if t == 0:
            _, alpha, beta, _, _ = user_association_and_reward_opti_single(
                uav_pos, user_pos_t, region_t, HAP_position, [], t, device
            )

        obs = build_observations_vector_single(
            uav_pos, user_pos_t, clwc_map_t, alpha, beta, area_size=area_size
        )

        with torch.no_grad():
            actions = [Q_nets[i](obs[i].unsqueeze(0)).argmax().item() for i in range(num_uav)]

        uav_pos = move_uavs(uav_pos, actions)

        rewards, alpha, beta, RUAV, CFSO = user_association_and_reward_opti_single(
            uav_pos, user_pos_t, region_t, HAP_position, actions, t, device
        )

        uav_rewards.append(rewards)
        RUAV_log.append(RUAV)
        CFSO_log.append(CFSO)
        uav_traj.append(uav_pos.copy())
        alpha_log.append(alpha.copy())

    return (
        RUAV_log,
        CFSO_log,
        uav_traj,
        uav_rewards,
        cloud_map_np,
        HAP_position,
        user_positions,
        alpha_log,
    )



def draw_gif(t):
    uav_colors = ["blue", "orange", "green"]
    hap_color = "red"

    ax.clear()
    ax.set_xlim(0, area_size)
    ax.set_ylim(0, area_size)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_title(f"Time step {t}")

    # Khớp đúng logic trượt & wrap-around của get_clwc_map()
    region_t, _ = get_clwc_map(t, cloud_map)
    discrete_cmap = plt.get_cmap("Blues", 7)
    ax.imshow(
        region_t,
        cmap=discrete_cmap,
        origin="lower",
        extent=[0, area_size, 0, area_size],
        alpha=0.5,
        vmin=0.5,
        vmax=7.5,
    )

    # Vẽ HAP
    ax.scatter(hap_pos[0], hap_pos[1], marker="s", s=80, color=hap_color, label="HAP", zorder=5)

    # Vẽ UAV và vùng phủ
    current_uav_pos = uav_traj[t]
    for i, uav in enumerate(current_uav_pos):
        ax.scatter(uav[0], uav[1], marker="^", s=90, color=uav_colors[i % len(uav_colors)],
                   label=f"UAV {i+1}", zorder=5)
        circle = patches.Circle(
            (uav[0], uav[1]), radius=radius, fill=False,
            color=uav_colors[i % len(uav_colors)], linestyle="--", linewidth=1.5
        )
        ax.add_patch(circle)

    # Vẽ người dùng theo màu UAV phục vụ (gom theo nhóm để chạy nhanh hơn scatter từng điểm)
    current_alpha = alpha_log[t]
    user_xy = user_pos[:, t, :2]
    for i in range(len(current_uav_pos)):
        mask = current_alpha[:, i] == 1
        if np.any(mask):
            ax.scatter(user_xy[mask, 0], user_xy[mask, 1], marker="o",
                       color=uav_colors[i % len(uav_colors)], edgecolors="k", s=20)

    hap_mask = np.sum(current_alpha, axis=1) == 0
    if np.any(hap_mask):
        ax.scatter(user_xy[hap_mask, 0], user_xy[hap_mask, 1], marker="o",
                   color="gray", edgecolors="k", s=20, label="UE (HAP)")

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="upper right")

def plot_training_rewards(episode_return, window_size =50):
    print("Đang vẽ biểu đồ quá trình huấn luyện (Training Rewards)...")
    returns_arr = []
    for r in episode_return:
        if torch.is_tensor(r):
            returns_arr.append(r.cpu().numpy())
        else:
            returns_arr.append(r)
    returns_arr = np.array(returns_arr, dtype=np.float32)
    n_episodes = returns_arr.shape[0]
    n_uavs = returns_arr.shape[1]
    
    # 2. Khởi tạo đồ thị
    plt.figure(figsize=(10, 6), dpi=120)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    # 3. Vẽ đường phần thưởng cho từng UAV
    for i in range(n_uavs):
        uav_rewards = returns_arr[:, i]
        
        # Nếu số episode đủ lớn, áp dụng Moving Average để làm mượt
        if n_episodes >= window_size:
            # Tính trung bình trượt
            weights = np.ones(window_size) / window_size
            smoothed_rewards = np.convolve(uav_rewards, weights, mode='valid')
            
            # Vẽ đường dữ liệu gốc (mờ đi để làm nền)
            plt.plot(uav_rewards, color=colors[i % len(colors)], alpha=0.25)
            # Vẽ đường đã làm mượt (đậm và nổi bật)
            plt.plot(range(window_size - 1, n_episodes), smoothed_rewards, 
                     label=f'UAV {i+1} (Avg {window_size})', 
                     color=colors[i % len(colors)], linewidth=2)
        else:
            # Nếu ít episode quá thì vẽ bình thường
            plt.plot(uav_rewards, label=f'UAV {i+1}', color=colors[i % len(colors)], linewidth=2)

    # 4. Trang trí theo chuẩn bài báo
    plt.title('Training Learning Curve (Episode Rewards)', fontsize=15, fontweight='bold')
    plt.xlabel('Training Episode', fontsize=13)
    plt.ylabel('Average Reward', fontsize=13)
    plt.grid(True, linestyle='-', alpha=0.4)
    plt.legend(loc='lower right', fontsize=11)
    plt.tight_layout()
    
    # 5. Lưu và hiển thị
    save_dir = '/kaggle/working/results'
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f'{save_dir}/training_learning_curve.png', bbox_inches='tight')
    plt.show()
    
def plot_evaluation_logs(RUAV_log, CFSO_log, uav_rewards):
    """
    Vẽ 3 biểu đồ đánh giá: Phần thưởng, Dung lượng FSO (CFSO), và Tốc độ phục vụ User (RUAV)
    """
    print("Đang xử lý dữ liệu để vẽ biểu đồ...")
    
    # 1. Chuyển đổi dữ liệu về dạng NumPy mảng 2D: kích thước (n_steps_test, n_uavs)
    # Xử lý trường hợp dữ liệu bên trong vẫn là PyTorch Tensor
    def to_numpy_array(log_data):
        clean_log = []
        for step_data in log_data:
            if torch.is_tensor(step_data):
                clean_log.append(step_data.cpu().numpy())
            elif isinstance(step_data, list) and torch.is_tensor(step_data[0]):
                clean_log.append([x.cpu().item() for x in step_data])
            else:
                clean_log.append(step_data)
        return np.array(clean_log, dtype=np.float32)

    reward_arr = to_numpy_array(uav_rewards)
    cfso_arr = to_numpy_array(CFSO_log)
    ruav_arr = to_numpy_array(RUAV_log)

    n_steps_test = reward_arr.shape[0]
    n_uavs = reward_arr.shape[1]
    steps = np.arange(n_steps_test)

    # 2. Khởi tạo khung vẽ (3 biểu đồ xếp dọc)
    fig, axs = plt.subplots(3, 1, figsize=(12, 12), dpi=100)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'] # Bảng màu chuẩn

    # --- Biểu đồ 1: Phần thưởng (Rewards) ---
    for i in range(n_uavs):
        axs[0].plot(steps, reward_arr[:, i], label=f'UAV {i+1}', color=colors[i%len(colors)], linewidth=2)
    axs[0].set_title('UAV Rewards Over Time', fontsize=14, fontweight='bold')
    axs[0].set_ylabel('Reward')
    axs[0].grid(True, linestyle='--', alpha=0.7)
    axs[0].legend(loc='upper right')

    # --- Biểu đồ 2: Dung lượng quang học (CFSO) ---
    for i in range(n_uavs):
        axs[1].plot(steps, cfso_arr[:, i], label=f'UAV {i+1}', color=colors[i%len(colors)], linewidth=2)
    axs[1].set_title('FSO Link Capacity', fontsize=14, fontweight='bold')
    axs[1].set_ylabel('CFSO Capacity (bps/Hz)')
    axs[1].grid(True, linestyle='--', alpha=0.7)
    axs[1].legend(loc='upper right')

    # --- Biểu đồ 3: Thông lượng người dùng (RUAV) ---
    for i in range(n_uavs):
        axs[2].plot(steps, ruav_arr[:, i], label=f'UAV {i+1}', color=colors[i%len(colors)], linewidth=2)
    axs[2].set_title('Total Access Link Data Rate', fontsize=14, fontweight='bold')
    axs[2].set_xlabel('Time Step (s)', fontsize=12)
    axs[2].set_ylabel('RUAV Data Rate (bps/Hz)')
    axs[2].grid(True, linestyle='--', alpha=0.7)
    axs[2].legend(loc='upper right')

    # 3. Chỉnh khoảng cách và hiển thị
    plt.tight_layout()
    
    # Nếu chạy trên Kaggle, lưu ảnh ra file trước khi show để phòng bị mất
    plt.savefig('/kaggle/working/results/evaluation_metrics.png', bbox_inches='tight')
    plt.show()

def plot_ruav_vs_cfso(RUAV_log, CFSO_log):
    print("Đang vẽ biểu đồ chồng RUAV lên CFSO...")
    
    # 1. Hàm chuyển đổi dữ liệu an toàn sang NumPy
    def to_numpy_array(log_data):
        clean_log = []
        for step_data in log_data:
            if torch.is_tensor(step_data):
                clean_log.append(step_data.cpu().numpy())
            elif isinstance(step_data, list) and torch.is_tensor(step_data[0]):
                clean_log.append([x.cpu().item() for x in step_data])
            else:
                clean_log.append(step_data)
        return np.array(clean_log, dtype=np.float32)

    cfso_arr = to_numpy_array(CFSO_log)
    ruav_arr = to_numpy_array(RUAV_log)

    n_steps_test = cfso_arr.shape[0]
    n_uavs = cfso_arr.shape[1]
    steps = np.arange(n_steps_test)

    # 2. Khởi tạo khung vẽ (n_uavs biểu đồ xếp dọc)
    fig, axs = plt.subplots(n_uavs, 1, figsize=(12, 4 * n_uavs), dpi=100, sharex=True)
    
    # Ép kiểu list nếu n_uavs = 1 để tránh lỗi khi duyệt vòng lặp
    if n_uavs == 1:
        axs = [axs]

    # 3. Vẽ chồng 2 đường cho từng UAV
    for i in range(n_uavs):
        # Đường CFSO (Trần) - Nét đứt (--), màu đỏ gạch
        axs[i].plot(steps, cfso_arr[:, i], linestyle='--', linewidth=2.5, 
                    color='#d62728', label='CFSO (Ceiling / Backhaul)')
        
        # Đường RUAV (Thực tế) - Nét liền (-), màu xanh lam
        axs[i].plot(steps, ruav_arr[:, i], linestyle='-', linewidth=2, 
                    color='#1f77b4', label='RUAV (Served Data Rate)')
        
        # TÔ MÀU KHOẢNG TRỐNG: Giúp nhìn rõ khoảng cách giữa Trần và Thực tế
        axs[i].fill_between(steps, ruav_arr[:, i], cfso_arr[:, i], 
                            color='gray', alpha=0.15, label='Wasted Capacity')

        # Trang trí biểu đồ
        axs[i].set_title(f'UAV {i+1}: CFSO vs RUAV', fontsize=14, fontweight='bold')
        axs[i].set_ylabel('Data Rate (bps/Hz)')
        axs[i].grid(True, linestyle=':', alpha=0.7)
        axs[i].legend(loc='upper right')

    # Đặt nhãn trục X ở biểu đồ dưới cùng
    axs[-1].set_xlabel('Time Step (s)', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('/kaggle/working/results/ruav_vs_cfso.png', bbox_inches='tight')
    plt.show()

def plot_total_system_capacity(RUAV_log, CFSO_log):
    print("Đang vẽ biểu đồ Tổng dung lượng hệ thống (Total System Capacity)...")
    
    # 1. Hàm chuyển đổi dữ liệu an toàn sang NumPy
    def to_numpy_array(log_data):
        clean_log = []
        for step_data in log_data:
            if torch.is_tensor(step_data):
                clean_log.append(step_data.cpu().numpy())
            elif isinstance(step_data, list) and torch.is_tensor(step_data[0]):
                clean_log.append([x.cpu().item() for x in step_data])
            else:
                clean_log.append(step_data)
        return np.array(clean_log, dtype=np.float32)

    # Chuyển dữ liệu log sang NumPy array
    cfso_arr = to_numpy_array(CFSO_log)
    ruav_arr = to_numpy_array(RUAV_log)

    # Xử lý an toàn: Nếu chỉ có 1 UAV, mảng có thể mất chiều thứ 2, ta ép nó về mảng 2D (n_steps, 1)
    if len(cfso_arr.shape) == 1:
        cfso_arr = cfso_arr.reshape(-1, 1)
        ruav_arr = ruav_arr.reshape(-1, 1)

    n_uavs = cfso_arr.shape[1]
    
    # 2. TÍNH TỔNG TOÀN HỆ THỐNG TẠI MỖI THỜI ĐIỂM
    total_cfso = np.sum(cfso_arr, axis=1)
    total_ruav = np.sum(ruav_arr, axis=1)
    steps = np.arange(len(total_cfso))

    # 3. Khởi tạo khung vẽ đồ thị
    plt.figure(figsize=(10, 6), dpi=120)

    # Đường Tổng CFSO (Trần băng thông của cả hệ thống) - Nét đứt màu đỏ
    plt.plot(steps, total_cfso, linestyle='--', linewidth=2.5, 
             color='#d62728', label='Total CFSO (System Backhaul Ceiling)')
    
    # Đường Tổng RUAV (Lưu lượng thực tế phục vụ) - Nét liền màu xanh lam
    plt.plot(steps, total_ruav, linestyle='-', linewidth=2.5, 
             color='#1f77b4', label='Total RUAV (System Served Data Rate)')
    
    # TÔ MÀU KHOẢNG TRỐNG: Thể hiện lượng băng thông quang học bị lãng phí do UAV không phủ sóng hết
    plt.fill_between(steps, total_ruav, total_cfso, 
                     color='gray', alpha=0.15, label='Total Wasted Capacity')

    # 4. Trang trí biểu đồ
    plt.title(f'Total System Capacity Over Time ({n_uavs} UAVs)', fontsize=15, fontweight='bold')
    plt.xlabel('Time Step (s)', fontsize=13)
    plt.ylabel('Total Data Rate (bps/Hz)', fontsize=13)
    
    # Đặt giá trị nhỏ nhất của trục Y về 0 để nhìn đúng tỷ lệ phần trăm lãng phí
    plt.ylim(bottom=0)
    
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='lower right', fontsize=12)

    plt.tight_layout()
    
    # 5. Lưu và hiển thị
    save_dir = '/kaggle/working/results'
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f'{save_dir}/total_system_capacity.png', bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # episode_return = train()
     # ==== Lưu thành GIF ====
    save_dir = '/kaggle/working/results'
    os.makedirs(save_dir, exist_ok=True)
    
    # print("Bắt đầu vẽ biểu đồ phần thưởng")

    # plot_training_rewards(episode_return, window_size=50) # Cửa sổ 50 episodes để làm mượt
    
    print("Bắt đầu đánh giá mô hình AI...")
    # BỎ COMMENT DÒNG NÀY ĐỂ KẾT NỐI VỚI BỘ NÃO AI
    RUAV_log, CFSO_log, uav_traj, uav_rewards, cloud_map_tensor, hap_pos_tensor, user_pos_tensor, alpha_log = evaluate_trained_policy()
    
    # Ép dữ liệu Tensor từ GPU/CPU về mảng Numpy để Matplotlib vẽ
    cloud_map = cloud_map_tensor
    hap_pos = hap_pos_tensor
    user_pos = user_pos_tensor
    
    # Ghi chú: uav_traj đã là list của numpy arrays ở trong hàm evaluate_trained_policy rồi
    
    print("Đang tạo file Mp4 (vui lòng chờ)...")
    fig, ax = plt.subplots(figsize=(8, 8)) # n_cells có thể gây lỗi nếu chưa định nghĩa, dùng số cụ thể
    
    dummy_cmap = plt.get_cmap('Blues', 7)
    dummy_img = ax.imshow([[0,0],[0,0]], cmap=dummy_cmap, vmin=0.5, vmax=7.5, visible=False)
    cbar = fig.colorbar(dummy_img, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('CLWC Value (g/m³)')
    
    
    ani = animation.FuncAnimation(fig, draw_gif,  frames=range(0, n_steps_test, 5))
    
    name_gif = "trained_uav_policy"
    ani.save(f"{save_dir}/{name_gif}.mp4", writer='ffmpeg', fps=10)
    print(f"✅ Đã lưu Video: {save_dir}/{name_gif}.mp4")
    
    # BỎ COMMENT để vẽ các biểu đồ phân tích
    plot_evaluation_logs(RUAV_log, CFSO_log, uav_rewards)
    plot_ruav_vs_cfso(RUAV_log, CFSO_log)
    plot_total_system_capacity(RUAV_log, CFSO_log)
    print("Hoàn tất đánh giá!")
