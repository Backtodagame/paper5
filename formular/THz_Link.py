if __name__ =='__main__':
    from parameters import * 
else :
    from .parameters import * 
import numpy as np
import torch
import math

# ==============================================================================
# THAM SỐ MẶC ĐỊNH CỦA KÊNH THz (theo Mục 4 của bài báo)
# ==============================================================================
THZ_C = 3e8                      # Tốc độ ánh sáng (m/s)
THZ_FC_HZ = 0.3e12               # Tần số sóng mang: 0.3 THz (300 GHz)
THZ_FC_GHZ = THZ_FC_HZ / 1e9     # 300.0 GHz (dùng cho công thức sương mù ITU-R P.840-9)

THZ_G_T_DBI = 30.0               # Độ lợi anten phát UAV (dBi)
THZ_G_R_DBI = 3.0                # Độ lợi anten thu user (dBi)
THZ_G_T_LIN = 10 ** (THZ_G_T_DBI / 10.0)
THZ_G_R_LIN = 10 ** (THZ_G_R_DBI / 10.0)
THZ_TEMP_C = 20.0 

def compute_kappa_alpha_paper(
    f_hz=0.3e12,
    rh=0.5,         # Độ ẩm tương đối (0.5 = 50%, theo Mục VI của bài báo)
    temp_c = 20,     # Nhiệt độ (C)
    p_pa=101325.0,  # Áp suất (Pa)
    c=3e8
):  
    T_k = temp_c+ 273.15 
    p_hpa = p_pa / 100.0
    p_w_hpa = 6.1121 * (1.0007 + 3.46e-6 * p_hpa) * math.exp(
        (17.502 * (T_k - 273.15)) / (T_k - 32.18)
    )
    varsigma = rh * (p_w_hpa / p_hpa)

    c1, c2 = 10.835, 12.664
    p1, p2, p3, p4 = 5.54e-37, -3.94e-25, 9.06e-14, -6.36e-3

    A = 0.2205 * varsigma * (0.1303 * varsigma + 0.0294)
    B = (0.4093 * varsigma + 0.0925) ** 2
    C = 2.014 * varsigma * (0.1702 * varsigma + 0.0303)
    D = (0.537 * varsigma + 0.0956) ** 2

    k_cm = f_hz / (100.0 * c)
    y1 = A / (B + (k_cm - c1) ** 2)
    y2 = C / (D + (k_cm - c2) ** 2)
    g = p1 * f_hz**3 + p2 * f_hz**2 + p3 * f_hz + p4

    return y1 + y2 + g

THZ_KAPPA_ALPHA = compute_kappa_alpha_paper(f_hz=THZ_FC_HZ, temp_c=THZ_TEMP_C)
# Kết quả: ~0.000585 m^-1 (~2.54 dB/km)                                 

# Sương mù (ITU-R P.840-9) tại 0.3 THz
THZ_L_F = 0.05                   # Hàm lượng nước lỏng trong sương mù L_f (g/m^3) = 50 mg/m^3
THZ_DELTA_H = 25.0                # Độ dày lớp sương mù Δh (m)

def compute_water_permittivity_itur(fc_ghz=300.0, temp_c=20.0):
    T = temp_c + 273.15
    theta = 300.0 / T

    eps0 = 77.66 + 103.3 * (theta - 1.0)
    eps1 = 0.0671 * eps0
    eps2 = 3.52

    fp = 20.20 - 146.0 * (theta - 1.0) + 316.0 * (theta - 1.0) ** 2
    fs = 39.8 * fp

    eps_real = (eps0 - eps1) / (1.0 + (fc_ghz / fp) ** 2) + (eps1 - eps2) / (1.0 + (fc_ghz / fs) ** 2) + eps2
    eps_imag = (fc_ghz * (eps0 - eps1)) / (fp * (1.0 + (fc_ghz / fp) ** 2)) + (fc_ghz * (eps1 - eps2)) / (fs * (1.0 + (fc_ghz / fs) ** 2))
    return eps_real, eps_imag

THZ_EPS_REAL, THZ_EPS_IMAG = compute_water_permittivity_itur(fc_ghz=300.0, temp_c=THZ_TEMP_C)

# Fading α-μ (mục 4: (α, μ) = (2, 1) hoặc (2, 3))
THZ_ALPHA = 2.0
THZ_MU = 3.0
THZ_BETA = 1.0

# Sai số CSI (Remark 2, Eq. 9): eps_csi = 0.0 là Perfect CSI; bài báo dùng 4.0 cho Imperfect CSI
THZ_EPS_CSI = 0.0

# Công suất phát & nhiễu & băng thông
THZ_P_HAP_DBM = 40.0             # Công suất HAP (nếu dùng chung hàm cho HAP)
THZ_BW_HZ = 5e9
THZ_NOISE_DBM = -174.0 + 10.0 * math.log10(THZ_BW_HZ) + 5.8
THZ_P_UAV_DBM = 35
# ==============================================================================
# CÁC HÀM PHỤ TRỢ (NumPy & PyTorch)
# ==============================================================================
def distance(x_user, y_user, z_user, x_des, y_des, z_des):
    dx = x_des - x_user
    dy = y_des - y_user
    dz = z_des - z_user
    return np.sqrt(dx**2 + dy**2 + dz**2)


def _fog_kl_coefficient(fc_ghz=THZ_FC_GHZ, eps_real=THZ_EPS_REAL, eps_imag=THZ_EPS_IMAG):
    chi = (2.0 + eps_real) / eps_imag
    return (0.819 * fc_ghz) / (eps_imag * (1.0 + chi**2))


def _sample_alpha_mu_np(alpha=THZ_ALPHA, mu=THZ_MU, beta=THZ_BETA):
    z = np.random.gamma(shape=mu, scale=1.0 / mu)
    return beta * (z ** (1.0 / alpha))


def _sample_alpha_mu_torch(shape, alpha=THZ_ALPHA, mu=THZ_MU, beta=THZ_BETA, device="cuda"):
    dist = torch.distributions.Gamma(
        concentration=torch.tensor(mu, dtype=torch.float32, device=device),
        rate=torch.tensor(mu, dtype=torch.float32, device=device),
    )
    z = dist.sample(shape)
    return beta * torch.pow(z, 1.0 / alpha)


# ==============================================================================
# 1. PHIÊN BẢN NUMPY (ĐƠN LẺ)
# ==============================================================================
def _cal_R_THz_single(
    d, z, P_dBm,
    use_fading=True,
    L_f=THZ_L_F,
    delta_h=THZ_DELTA_H,
    eps_csi=THZ_EPS_CSI,
):
    d = max(float(d), 1e-6)
    sin_theta = np.clip(z / d, 1e-6, 1.0)

    # Eq. (6): Free-space path loss + molecular absorption
    h_pl = (THZ_C * np.sqrt(THZ_G_T_LIN * THZ_G_R_LIN)) / (4.0 * np.pi * THZ_FC_HZ * d)
    h_al = np.exp(-0.5 * THZ_KAPPA_ALPHA * d)
    h_l = h_pl * h_al

    # Eq. (7): Fog attenuation (ITU-R P.840-9)
    # Lưu ý: K_l có đơn vị (dB/km)/(g/m^3); nếu delta_h tính bằng mét thì đổi sang km (/1000)
    K_l = _fog_kl_coefficient()
    fog_exponent = (L_f * K_l * (delta_h / 1000.0)) / (10.0 * sin_theta)
    h_g = 10.0 ** (-fog_exponent)

    # Eq. (8): Small-scale fading α-μ
    h_f = _sample_alpha_mu_np() if use_fading else 1.0

    # Composite channel coefficient
    h = h_l * h_g * h_f

    # Eq. (9): Imperfect CSI (nếu eps_csi > 0)
    if eps_csi > 0.0:
        k = np.random.uniform(-eps_csi, eps_csi)
        h = (10.0 ** (k / 10.0)) * h

    P_W = 10.0 ** ((P_dBm - 30.0) / 10.0)
    sigma2_W = 10.0 ** ((THZ_NOISE_DBM - 30.0) / 10.0)

    SNR = (P_W * (h ** 2)) / sigma2_W
    R = (THZ_BW_HZ / N) * np.log2(1.0 + SNR)
    return R


def cal_R_UAV(x_user, y_user, z_user, x_uav, y_uav, z_uav, use_fading=True, eps_csi=THZ_EPS_CSI):
    d = distance(x_user, y_user, z_user, x_uav, y_uav, z_uav)
    z = abs(z_uav - z_user) if z_uav != z_user else 250.0
    return _cal_R_THz_single(d, z, THZ_P_UAV_DBM, use_fading=use_fading, eps_csi=eps_csi)


def cal_R_HAP(x_user, y_user, z_user, x_h, y_h, z_h, use_fading=True, eps_csi=THZ_EPS_CSI):
    d = distance(x_user, y_user, z_user, x_h, y_h, z_h)
    z = abs(z_h - z_user) if z_h != z_user else 20000.0
    return _cal_R_THz_single(d, z, THZ_P_HAP_DBM, use_fading=use_fading, eps_csi=eps_csi)


# ==============================================================================
# 2. PHIÊN BẢN PYTORCH (BATCH — dùng trong vòng lặp DRL)
# ==============================================================================
def cal_R_UAV_batch(
    user_pos,
    uav_pos,
    device="cuda",
    use_fading=False,        # Mặc định False khi train DRL để giảm phương sai phần thưởng
    L_f=THZ_L_F,
    delta_h=THZ_DELTA_H,
    eps_csi=THZ_EPS_CSI,
):
    z = 250.0  # Độ cao UAV (giống code cũ; hoặc lấy từ uav_pos[:, 2])

    d_xy = torch.norm(user_pos[:, :2].unsqueeze(1) - uav_pos[:, :2].unsqueeze(0), dim=2)  # (N, M)
    d = torch.sqrt(d_xy ** 2 + z ** 2).clamp(min=1e-6)
    sin_theta = torch.clamp(z / d, min=1e-6, max=1.0)

    # Eq. (6): Path loss + molecular absorption
    h_pl = (THZ_C * np.sqrt(THZ_G_T_LIN * THZ_G_R_LIN)) / (4.0 * torch.pi * THZ_FC_HZ * d)
    h_al = torch.exp(-0.5 * THZ_KAPPA_ALPHA * d)
    h_l = h_pl * h_al

    # Eq. (7): Fog attenuation (ITU-R P.840-9)
    K_l = _fog_kl_coefficient()
    fog_exponent = (L_f * K_l * (delta_h / 1000.0)) / (10.0 * sin_theta)
    h_g = torch.pow(10.0, -fog_exponent)

    # Eq. (8): Small-scale fading α-μ
    if use_fading:
        h_f = _sample_alpha_mu_torch(d.shape, device=user_pos.device)
    else:
        h_f = torch.ones_like(d)

    h = h_l * h_g * h_f

    # Eq. (9): Imperfect CSI
    if eps_csi > 0.0:
        k = (torch.rand_like(h) * 2.0 - 1.0) * eps_csi
        h = torch.pow(10.0, k / 10.0) * h

    P_W = 10.0 ** ((THZ_P_UAV_DBM - 30.0) / 10.0)
    sigma2_W = 10.0 ** ((THZ_NOISE_DBM - 30.0) / 10.0)

    SNR = (P_W * (h ** 2)) / sigma2_W
    R = (THZ_BW_HZ / N) * torch.log2(1.0 + SNR)
    return R  # shape (N, M)


def cal_R_HAP_batch(
    user_pos,
    HAP_position,
    device="cuda",
    use_fading=False,
    L_f=THZ_L_F,
    delta_h=THZ_DELTA_H,
    eps_csi=THZ_EPS_CSI,
):
    z = 20000.0
    hap_pos = HAP_position.clone().detach().to(dtype=torch.float32, device=device)

    d_xy = torch.norm(user_pos[:, :2] - hap_pos[:2], dim=1)  # (N,)
    d = torch.sqrt(d_xy ** 2 + z ** 2).clamp(min=1e-6)
    sin_theta = torch.clamp(z / d, min=1e-6, max=1.0)

    h_pl = (THZ_C * np.sqrt(THZ_G_T_LIN * THZ_G_R_LIN)) / (4.0 * torch.pi * THZ_FC_HZ * d)
    h_al = torch.exp(-0.5 * THZ_KAPPA_ALPHA * d)
    h_l = h_pl * h_al

    K_l = _fog_kl_coefficient()
    fog_exponent = (L_f * K_l * (delta_h / 1000.0)) / (10.0 * sin_theta)
    h_g = torch.pow(10.0, -fog_exponent)

    if use_fading:
        h_f = _sample_alpha_mu_torch(d.shape, device=user_pos.device)
    else:
        h_f = torch.ones_like(d)

    h = h_l * h_g * h_f

    if eps_csi > 0.0:
        k = (torch.rand_like(h) * 2.0 - 1.0) * eps_csi
        h = torch.pow(10.0, k / 10.0) * h

    P_W = 10.0 ** ((THZ_P_HAP_DBM - 30.0) / 10.0)
    sigma2_W = 10.0 ** ((THZ_NOISE_DBM - 30.0) / 10.0)

    SNR = (P_W * (h ** 2)) / sigma2_W
    R = (THZ_BW_HZ / N) * torch.log2(1.0 + SNR)
    return R  # shape (N,)