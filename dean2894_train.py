import torch.optim as optim
import torch
from formular.vector_FSO import *
from formular.RF_Link import cal_R_HAP_batch
from formular.THz_Link import cal_R_UAV_batch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
import os 
from  collections import deque
from tqdm import trange
import pickle
import time 
import random 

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


def build_observations_vector(uav_pos, user_pos, clwc_map, alpha, beta,cloud_awareness, area_size=1500, num_cells=12):
    obs_list = []

    uav_xy_norm = uav_pos[:, :2] / area_size

    for i in range(num_uav):
        served_mask = (alpha[:, i] == 1) | (beta == 1)
        served_users_xy = user_pos[served_mask]
        user_heat = build_user_heatmap(served_users_xy, area_size=area_size)
        if cloud_awareness :
            obs_vector = np.concatenate([uav_xy_norm[i], user_heat.flatten(), clwc_map.flatten()])
        else :
            obs_vector = np.concatenate([uav_xy_norm[i], user_heat.flatten()])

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



def user_association_and_reward_opti_single(uav_pos, user_pos_np, clwc_map_t, HAP_position,cloud_awareness, device="cuda"):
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
        total_rate = torch.sum(RUAV)
        total_capac = torch.sum(CFSO)
        thres = 3 * Rthres

        if cloud_awareness:
            sqrt_sum = torch.sqrt((total_rate * total_capac / thres ** 2))
        else :
            sqrt_sum = torch.sqrt((total_rate / thres))  # khong co cloud

        r_global = sqrt_sum - (0.0 if torch.all(RUAV > Rthres) else 1.0)

        if cloud_awareness :
            sqrt_term = torch.sqrt((RUAV / Rthres) * (CFSO / Rthres))
        else :
            sqrt_term = torch.sqrt((RUAV / Rthres))

        r_local = torch.where(RUAV > Rthres, sqrt_term , sqrt_term  - 1)

        r_total = w * r_global + (1 - w) * r_local
        rewards = r_total.tolist()
        return rewards, alpha, beta, RUAV.cpu().numpy(),CFSO.cpu().numpy()


def train(cloud_awareness=True, n_episodes=2500, save_dir=None):
    if save_dir is None:
        save_dir = "save_cloud" if cloud_awareness else "save_nocloud"
    os.makedirs(save_dir, exist_ok=True)

    obs_dim = 138 if cloud_awareness else 38
    Q_nets = [QNetwork(obs_dim, action_size).to(device) for _ in range(num_uav)]
    target_Q_nets = [QNetwork(obs_dim, action_size).to(device) for _ in range(num_uav)]

    for i in range(num_uav):
        target_Q_nets[i].load_state_dict(Q_nets[i].state_dict())
        for param in target_Q_nets[i].parameters():
            param.requires_grad = False

    optimizers = [optim.Adam(Q_nets[i].parameters(), lr=learning_rate, amsgrad=True) for i in range(num_uav)]
    replay_buffers = [deque(maxlen=100000) for _ in range(num_uav)]

    HAP_position = np.array([area_size / 2, area_size / 2, H_atm], dtype=np.float32)
    steps_done = 0
    episode_return = []

    for episode in trange(n_episodes, desc=f"Train (cloud={cloud_awareness})"):
        cloud_map = get_full_cloud_torch(device=device).squeeze().cpu().numpy()
        positions = simulate_user_mobility(num_users, num_steps, center=area_size / 2)

        uav_pos = np.zeros((num_uav, 3), dtype=np.float32)
        uav_pos[:, 0] = np.random.randint(0, area_size, size=num_uav)
        uav_pos[:, 1] = np.random.randint(0, area_size, size=num_uav)
        uav_pos[:, 2] = H_OGS

        total_rewards = np.zeros(num_uav)

        for t in range(num_steps):
            steps_done += 1
            region_t, clwc_map_t = get_clwc_map(t, cloud_map)
            user_pos_t = positions[:, t, :]

            if t == 0:
                _, alpha, beta, _, _ = user_association_and_reward_opti_single(
                    uav_pos, user_pos_t, region_t, HAP_position, cloud_awareness, device
                )

            obs = build_observations_vector(
                uav_pos, user_pos_t, clwc_map_t, alpha, beta,
                cloud_awareness=cloud_awareness, area_size=area_size
            )

            actions = []
            epsilon = max(epsilon_min, epsilon_start - epsilon_decay * steps_done)
            for i in range(num_uav):
                if random.random() < epsilon:
                    actions.append(random.randint(0, action_size - 1))
                else:
                    with torch.no_grad():
                        actions.append(Q_nets[i](obs[i].unsqueeze(0)).argmax(1).item())

            uav_pos = move_uavs(uav_pos, actions)

            t_next = min(t + 1, num_steps - 1)
            region_next, clwc_map_next = get_clwc_map(t_next, cloud_map)
            user_pos_next = positions[:, t_next, :]

            rewards, alpha, beta, _, _ = user_association_and_reward_opti_single(
                uav_pos, user_pos_next, region_next, HAP_position, cloud_awareness, device
            )

            next_obs = build_observations_vector(
                uav_pos, user_pos_next, clwc_map_next, alpha, beta,
                cloud_awareness=cloud_awareness, area_size=area_size
            )

            done = 1.0 if t == num_steps - 1 else 0.0
            for i in range(num_uav):
                replay_buffers[i].append((
                    obs[i].detach().cpu(),
                    actions[i],
                    rewards[i],
                    next_obs[i].detach().cpu(),
                    done,
                ))

            total_rewards += np.array(rewards)

            for i in range(num_uav):
                if len(replay_buffers[i]) >= batch_size:
                    minibatch = random.sample(replay_buffers[i], batch_size)
                    states = torch.stack([s[0] for s in minibatch]).to(device)
                    actions_batch = torch.tensor([s[1] for s in minibatch], dtype=torch.long, device=device).unsqueeze(1)
                    rewards_batch = torch.tensor([s[2] for s in minibatch], dtype=torch.float32, device=device)
                    next_states = torch.stack([s[3] for s in minibatch]).to(device)
                    dones_batch = torch.tensor([s[4] for s in minibatch], dtype=torch.float32, device=device)

                    with torch.no_grad():
                        max_next_q = target_Q_nets[i](next_states).max(1).values
                        y = rewards_batch + (1 - dones_batch) * gamma * max_next_q

                    q_values = Q_nets[i](states).gather(1, actions_batch).squeeze(1)
                    loss = nn.SmoothL1Loss()(q_values, y)

                    optimizers[i].zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_value_(Q_nets[i].parameters(), clip_value=1.0)
                    optimizers[i].step()

            # Soft update target network
            tau = 0.005
            for i in range(num_uav):
                for target_param, param in zip(target_Q_nets[i].parameters(), Q_nets[i].parameters()):
                    target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

        episode_return.append(total_rewards)

        if (episode + 1) % 500 == 0 or (episode + 1) == n_episodes:
            for i in range(num_uav):
                torch.save(Q_nets[i].state_dict(), os.path.join(save_dir, f"q_net_{i}_ep{episode+1}.pt"))
                # torch.save(target_Q_nets[i].state_dict(), os.path.join(save_dir, f"target_q_net_{i}_ep{episode+1}.pt"))
            
            ret_arr = np.array(episode_return, dtype=np.float32)
            np.save(os.path.join(save_dir, "episode_return.npy"), ret_arr)
            with open(os.path.join(save_dir, "episode_return.pkl"), "wb") as f:
                pickle.dump(episode_return, f)
            print(f"✅ Saved at episode {episode+1} -> {save_dir}")

    return episode_return

if __name__ == '__main__':
    train(cloud_awareness=True, n_episodes=2500, save_dir="save_cloud")