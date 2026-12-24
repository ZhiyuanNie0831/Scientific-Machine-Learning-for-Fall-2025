import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
import os

# ==============================
# 0. Global Config
# ==============================
np.random.seed(1234)
torch.manual_seed(1234)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(1234)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {DEVICE}")

# ==========================================
# 1. Network Architecture
# ==========================================
class PINN(nn.Module):
    """
    Input: (x, y) -> 2
    Output: (u, v, p) -> 3
    """
    def __init__(self, layers, activation_type='tanh'):
        super(PINN, self).__init__()
        if activation_type == 'tanh':
            self.activation = nn.Tanh()
        elif activation_type == 'relu':
            self.activation = nn.ReLU()
        elif activation_type == 'sigmoid':
            self.activation = nn.Sigmoid()
        else:
            raise ValueError(f"Unsupported activation: {activation_type}")

        self.linears = nn.ModuleList()
        for i in range(len(layers) - 1):
            linear = nn.Linear(layers[i], layers[i+1])
            if activation_type == 'relu':
                nn.init.kaiming_normal_(linear.weight)
            else:
                nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            self.linears.append(linear)

    def forward(self, x):
        a = x
        for i in range(len(self.linears) - 1):
            z = self.linears[i](a)
            a = self.activation(z)
        return self.linears[-1](a)  # (u, v, p)

# ==========================================
# 2. Physics & Utils
# ==========================================
def compute_grad(u, x):
    """
    Compute du/dx with support for second derivatives.
    Always use create_graph=True and retain_graph=True to enable multiple grad calls.
    """
    return torch.autograd.grad(
        u, x,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

def physics_loss_function(model, x_in, Re=100.0):
    """
    Steady 2D Navier-Stokes + continuity:
      u*u_x + v*u_y + p_x - (1/Re)(u_xx + u_yy) = 0
      u*v_x + v*v_y + p_y - (1/Re)(v_xx + v_yy) = 0
      u_x + v_y = 0
    """
    x_in.requires_grad_(True)

    pred = model(x_in)
    u = pred[:, 0:1]
    v = pred[:, 1:2]
    p = pred[:, 2:3]

    # First-order derivatives
    u_g = compute_grad(u, x_in)
    v_g = compute_grad(v, x_in)
    p_g = compute_grad(p, x_in)
    u_x, u_y = u_g[:, 0:1], u_g[:, 1:2]
    v_x, v_y = v_g[:, 0:1], v_g[:, 1:2]
    p_x, p_y = p_g[:, 0:1], p_g[:, 1:2]

    # Second-order derivatives
    u_xx = compute_grad(u_x, x_in)[:, 0:1]
    u_yy = compute_grad(u_y, x_in)[:, 1:2]
    v_xx = compute_grad(v_x, x_in)[:, 0:1]
    v_yy = compute_grad(v_y, x_in)[:, 1:2]

    # PDE residuals
    f_u = (u * u_x + v * u_y) + p_x - (1.0 / Re) * (u_xx + u_yy)
    f_v = (u * v_x + v * v_y) + p_y - (1.0 / Re) * (v_xx + v_yy)
    f_c = u_x + v_y

    loss_f = torch.mean(f_u**2) + torch.mean(f_v**2) + torch.mean(f_c**2)
    return loss_f

def get_dataset(n_collocation=2000, n_boundary=200):
    """
    Steady cylinder flow:
      Domain: [-1,2] x [-1,1], remove a cylinder with radius 0.5.
      BC matches the fixed version.
    """
    # PDE collocation
    x = np.random.uniform(-1, 2, (n_collocation * 2, 1))
    y = np.random.uniform(-1, 1, (n_collocation * 2, 1))
    mask = (x**2 + y**2) > 0.5**2
    val_x = x[mask][:n_collocation].reshape(-1, 1)
    val_y = y[mask][:n_collocation].reshape(-1, 1)
    points_f = np.hstack((val_x, val_y))

    # Top/bottom walls y = ±1
    x_w = np.random.uniform(-1, 2, (n_boundary, 1))
    pts_wall = np.vstack([
        np.hstack([x_w,  np.ones_like(x_w)]),
        np.hstack([x_w, -np.ones_like(x_w)])
    ])
    u_wall = np.zeros((pts_wall.shape[0], 2))

    # Cylinder r = 0.5
    theta = np.random.uniform(0, 2*np.pi, (n_boundary, 1))
    pts_cyl = np.hstack([0.5*np.cos(theta), 0.5*np.sin(theta)])
    u_cyl = np.zeros((pts_cyl.shape[0], 2))

    # Inlet x = -1, (u,v)=(1,0)
    y_in = np.random.uniform(-1, 1, (n_boundary, 1))
    pts_in = np.hstack([-np.ones_like(y_in), y_in])
    u_in = np.hstack([np.ones_like(y_in), np.zeros_like(y_in)])

    X_b = np.vstack([pts_wall, pts_cyl, pts_in])
    U_b = np.vstack([u_wall, u_cyl, u_in])

    return (
        torch.tensor(points_f, dtype=torch.float32).to(DEVICE),
        torch.tensor(X_b,     dtype=torch.float32).to(DEVICE),
        torch.tensor(U_b,     dtype=torch.float32).to(DEVICE)
    )

# ==========================================
# 3. AutoWeight module
# ==========================================
class AutoLossWeight(nn.Module):
    """
    Kendall multi-task uncertainty weighting:
      L_total = Σ (exp(-s_i) * L_i + s_i), where s_i = log σ_i^2
    """
    def __init__(self, num_losses, init_log_vars=None):
        super(AutoLossWeight, self).__init__()
        if init_log_vars is None:
            init_log_vars = torch.zeros(num_losses)
        self.log_vars = nn.Parameter(init_log_vars)

    def forward(self, losses):
        total = 0.0
        for i, L in enumerate(losses):
            precision = torch.exp(-self.log_vars[i])  # 1/σ^2
            total = total + precision * L + self.log_vars[i]
        return total

    def current_weights(self):
        # Return 1/σ^2 as the effective weights
        with torch.no_grad():
            return torch.exp(-self.log_vars.detach())

    def current_log_vars(self):
        with torch.no_grad():
            return self.log_vars.detach()

# ==========================================
# 4. Single experiment: AutoWeight + visualization
# ==========================================
def run_experiment_autoweight(
    exp_name,
    activation,
    learning_rate,
    epochs,
    save_dir,
    Re=100.0,
    seed=None
):
    print(f"\n{'='*10} Running AutoWeight Experiment: {exp_name} ({activation.upper()}) {'='*10}")

    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    os.makedirs(save_dir, exist_ok=True)

    X_f, X_b, U_b = get_dataset()

    layers = [2, 64, 128, 256, 128, 64, 3]
    model = PINN(layers, activation_type=activation).to(DEVICE)
    loss_weighter = AutoLossWeight(num_losses=2).to(DEVICE)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(loss_weighter.parameters()),
        lr=learning_rate
    )

    total_history = []
    bc_history = []
    pde_history = []
    w_bc_history = []
    w_pde_history = []

    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        pred_b = model(X_b)
        loss_bc = torch.mean((pred_b[:, 0:2] - U_b)**2)
        loss_pde = physics_loss_function(model, X_f, Re=Re)

        # Training objective (may be negative):
        loss_obj = loss_weighter([loss_bc, loss_pde])
        loss_obj.backward()
        optimizer.step()

        # Log the "physical total loss" (≥0) and weights
        with torch.no_grad():
            w_eff = loss_weighter.current_weights()
            w_bc, w_pde = w_eff[0].item(), w_eff[1].item()
            total_phys = (w_eff[0] * loss_bc + w_eff[1] * loss_pde).item()

        total_history.append(total_phys)
        bc_history.append(loss_bc.item())
        pde_history.append(loss_pde.item())
        w_bc_history.append(w_bc)
        w_pde_history.append(w_pde)

        print(
            f"Ep {epoch+1:5d}/{epochs} | "
            f"Total(phys)={total_phys:.3e} | BC={loss_bc.item():.3e} | PDE={loss_pde.item():.3e} | "
            f"w_bc={w_bc:.3e} | w_pde={w_pde:.3e}"
        )

    print(f"Training Time: {time.time() - start_time:.2f}s")

    epochs_arr = np.arange(1, epochs + 1)

    # Loss + weight evolution
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_arr, total_history, label='Total (phys)')
    plt.plot(epochs_arr, bc_history,   label='BC')
    plt.plot(epochs_arr, pde_history,  label='PDE')
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{exp_name} Loss (AutoWeight, {activation})')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_arr, w_bc_history,  label='w_bc')
    plt.plot(epochs_arr, w_pde_history, label='w_pde')
    plt.xlabel('Epoch')
    plt.ylabel('Weight (1/σ²)')
    plt.title('Auto-weight evolution')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    loss_path = os.path.join(save_dir, f"loss_weights_{exp_name}_{activation}_autoweight.png")
    plt.savefig(loss_path)
    plt.close()
    print(f"Loss & weight plot saved to: {loss_path}")

    # u(x,y) field
    x_np = np.linspace(-1, 2, 120)
    y_np = np.linspace(-1, 1, 80)
    Xg, Yg = np.meshgrid(x_np, y_np)
    XY_star = np.hstack((Xg.flatten()[:, None], Yg.flatten()[:, None]))
    XY_tensor = torch.tensor(XY_star, dtype=torch.float32).to(DEVICE)

    model.eval()
    with torch.no_grad():
        out = model(XY_tensor)
        u_pred = out[:, 0].cpu().numpy().reshape(Xg.shape)

    mask_cyl = (Xg**2 + Yg**2) < 0.5**2
    u_pred[mask_cyl] = np.nan

    plt.figure(figsize=(6, 4))
    cf = plt.contourf(Xg, Yg, u_pred, 100, cmap='jet')
    plt.colorbar(cf, label='u velocity')
    plt.title(f'Solution: {exp_name} ({activation}, AutoWeight)')
    plt.axis('equal')
    plt.tight_layout()
    field_path = os.path.join(save_dir, f"u_field_{exp_name}_{activation}_autoweight.png")
    plt.savefig(field_path)
    plt.close()
    print(f"u-field plot saved to: {field_path}")

    return np.array(total_history)

# ==========================================
# 5. AutoWeight + multi-seed training + testing
# ==========================================
def train_one_run_with_test_autoweight(
    exp_name,
    activation,
    learning_rate,
    epochs,
    seed,
    test_data,
    Re=100.0
):
    """
    One run:
      - Use seed to generate a training set
      - Compute test loss each epoch on fixed test_data
      - Return train_losses, test_losses (both are non-negative physical total losses)
    """
    print(f"\n=== AutoWeight {exp_name} | activation={activation}, seed={seed} ===")

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    X_f_train, X_b_train, U_b_train = get_dataset()
    X_f_test,  X_b_test,  U_b_test  = test_data

    layers = [2, 64, 128, 256, 128, 64, 3]
    model = PINN(layers, activation_type=activation).to(DEVICE)
    loss_weighter = AutoLossWeight(num_losses=2).to(DEVICE)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(loss_weighter.parameters()),
        lr=learning_rate
    )

    train_losses = []
    test_losses  = []

    for epoch in range(epochs):
        # ---- Train ----
        model.train()
        optimizer.zero_grad()

        pred_b = model(X_b_train)
        loss_bc = torch.mean((pred_b[:, 0:2] - U_b_train)**2)
        loss_pde = physics_loss_function(model, X_f_train, Re=Re)
        loss_obj = loss_weighter([loss_bc, loss_pde])
        loss_obj.backward()
        optimizer.step()

        with torch.no_grad():
            w_eff = loss_weighter.current_weights()
            total_train = (w_eff[0] * loss_bc + w_eff[1] * loss_pde).item()
        train_losses.append(total_train)

        # ---- Test ----
        model.eval()
        with torch.no_grad():
            pred_b_t = model(X_b_test)
            loss_bc_t = torch.mean((pred_b_t[:, 0:2] - U_b_test)**2)
        loss_pde_t = physics_loss_function(model, X_f_test, Re=Re)
        with torch.no_grad():
            w_eff = loss_weighter.current_weights()
            total_test = (w_eff[0] * loss_bc_t + w_eff[1] * loss_pde_t).item()
        test_losses.append(total_test)

        print(
            f"Seed {seed} Ep {epoch+1:5d}/{epochs} | "
            f"train={total_train:.3e} | test={total_test:.3e}"
        )

    return np.array(train_losses), np.array(test_losses)

# ==========================================
# 6. Main
# ==========================================
if __name__ == "__main__":
    # Set to the desired save path
    OUTPUT_FOLDER = "/Users/zhiyuannie0831/Downloads/PINN for N-S/results/steady/auto"
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    print(f"All images will be saved to: {os.path.abspath(OUTPUT_FOLDER)}")

    # ---- Single experiments: tanh (success) / relu (failure) ----
    EPOCHS_SINGLE = 6000
    LR = 1e-4

    loss_tanh = run_experiment_autoweight(
        exp_name="Success_Case_Auto",
        activation="tanh",
        learning_rate=LR,
        epochs=EPOCHS_SINGLE,
        save_dir=OUTPUT_FOLDER,
        Re=100.0,
        seed=1234
    )

    loss_relu = run_experiment_autoweight(
        exp_name="Failure_Case_Auto",
        activation="relu",
        learning_rate=LR,
        epochs=EPOCHS_SINGLE,
        save_dir=OUTPUT_FOLDER,
        Re=100.0,
        seed=5678
    )

    # Comparison plot for single experiments
    plt.figure(figsize=(6, 4))
    plt.plot(loss_tanh, label='Tanh (AutoWeight)', linewidth=2)
    plt.plot(loss_relu, label='ReLU (AutoWeight)', linewidth=2, linestyle='--')
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Total (phys) Loss')
    plt.title('Activation Comparison (Steady, AutoWeight)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    comp_path = os.path.join(OUTPUT_FOLDER, "comparison_loss_autoweight.png")
    plt.savefig(comp_path)
    plt.close()
    print(f"Comparison plot saved to: {comp_path}")

    # ---- 5-seed experiments (tanh + AutoWeight) ----
    N_RUNS   = 5
    EPOCHS_S = 6000
    BASE_SEED = 2025

    # Fix one test set
    np.random.seed(2025)
    torch.manual_seed(2025)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2025)

    X_f_test, X_b_test, U_b_test = get_dataset(n_collocation=2000, n_boundary=200)
    test_data = (X_f_test, X_b_test, U_b_test)

    all_train = []
    all_test  = []

    for i in range(N_RUNS):
        seed = BASE_SEED + i
        exp = f"tanh_auto_run{i+1}"
        train_l, test_l = train_one_run_with_test_autoweight(
            exp_name=exp,
            activation="tanh",
            learning_rate=LR,
            epochs=EPOCHS_S,
            seed=seed,
            test_data=test_data,
            Re=100.0
        )
        all_train.append(train_l)
        all_test.append(test_l)

    all_train = np.stack(all_train, axis=0)
    all_test  = np.stack(all_test,  axis=0)

    mean_train = all_train.mean(axis=0)
    std_train  = all_train.std(axis=0)
    mean_test  = all_test.mean(axis=0)
    std_test   = all_test.std(axis=0)

    epochs_arr = np.arange(1, EPOCHS_S + 1)

    plt.figure(figsize=(10, 4))

    # Train
    plt.subplot(1, 2, 1)
    plt.plot(epochs_arr, mean_train, label='train mean', linewidth=2)
    plt.fill_between(
        epochs_arr,
        mean_train - std_train,
        mean_train + std_train,
        alpha=0.3,
        label='±1 std'
    )
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Steady Train loss (mean ± std)\nTanh, AutoWeight')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Test
    plt.subplot(1, 2, 2)
    plt.plot(epochs_arr, mean_test, label='test mean', linewidth=2)
    plt.fill_between(
        epochs_arr,
        mean_test - std_test,
        mean_test + std_test,
        alpha=0.3,
        label='±1 std'
    )
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Steady Test loss (mean ± std)\nTanh, AutoWeight')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    sweep_path = os.path.join(OUTPUT_FOLDER, "steady_tanh_autoweight_seed_sweep.png")
    plt.savefig(sweep_path)
    plt.close()
    print(f"Seed sweep plot saved to: {sweep_path}")
