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

# Time horizon for the unsteady interval [0, T_MAX]
T_MAX = 3.0
EPS = 1e-8  # Small epsilon in auto-weights to avoid divide-by-zero

# ==========================================
# 1. Network Architecture
# ==========================================
class PINN(nn.Module):
    """
    Input: (x, y, t) -> 3 dims
    Output: (u, v, p) -> 3 dims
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
        out = self.linears[-1](a)
        return out  # [N, 3] -> (u, v, p)


# ==========================================
# 2. Physics & Utils
# ==========================================
def compute_grad(u, x, create_graph=True):
    """
    Compute du/dx while supporting second derivatives:
    - create_graph=True: keep the graph (train/test PDE need second-order grads)
    - retain_graph=True: allow multiple grad calls in one forward (u, v, p, u_xx...)
    """
    return torch.autograd.grad(
        u, x,
        grad_outputs=torch.ones_like(u),
        create_graph=create_graph,
        retain_graph=True,
        only_inputs=True
    )[0]


def physics_loss_function_unsteady(model, x_in, Re=5000.0, create_graph=True):
    """

    Unsteady 2D Navier-Stokes + continuity:
      u_t + u*u_x + v*u_y + p_x - (1/Re)(u_xx + u_yy) = 0
      v_t + u*v_x + v*v_y + p_y - (1/Re)(v_xx + v_yy) = 0
      u_x + v_y = 0

    Notes:
      - x_in: [N, 3] -> (x, y, t)
      - Laplacian uses second derivatives on x, y only (not t)
    """
    x = x_in
    x.requires_grad_(True)
    
    prediction = model(x)
    u = prediction[:, 0:1]
    v = prediction[:, 1:2]
    p = prediction[:, 2:3]
    
    # First-order derivatives: (x, y, t)
    u_g = compute_grad(u, x, create_graph=create_graph)
    v_g = compute_grad(v, x, create_graph=create_graph)
    p_g = compute_grad(p, x, create_graph=create_graph)
    u_x, u_y, u_t = u_g[:, 0:1], u_g[:, 1:2], u_g[:, 2:3]
    v_x, v_y, v_t = v_g[:, 0:1], v_g[:, 1:2], v_g[:, 2:3]
    p_x, p_y, _  = p_g[:, 0:1], p_g[:, 1:2], p_g[:, 2:3]

    # Second-order derivatives (x, y only)
    u_xx = compute_grad(u_x, x, create_graph=create_graph)[:, 0:1]
    u_yy = compute_grad(u_y, x, create_graph=create_graph)[:, 1:2]
    v_xx = compute_grad(v_x, x, create_graph=create_graph)[:, 0:1]
    v_yy = compute_grad(v_y, x, create_graph=create_graph)[:, 1:2]
    
    # PDE residuals
    f_u = u_t + (u * u_x + v * u_y) + p_x - (1.0 / Re) * (u_xx + u_yy)
    f_v = v_t + (u * v_x + v * v_y) + p_y - (1.0 / Re) * (v_xx + v_yy)
    f_c = u_x + v_y
    
    loss_f = torch.mean(f_u**2) + torch.mean(f_v**2) + torch.mean(f_c**2)
    return loss_f


def get_dataset_unsteady(n_collocation=2000, n_boundary=200, n_ic=200, t_max=T_MAX):
    """
    Unsteady cylinder flow:
      Domain: [-1, 2] x [-1, 1], remove a cylinder with radius 0.5
      Time: t ∈ [0, t_max]

    BC:
      - Top/bottom walls: y = ±1, u = v = 0
      - Cylinder wall: r = 0.5, u = v = 0
      - Inlet: x = -1, (u, v) = (1, 0), constant over time

    IC (t=0):
      - Inside domain (excluding cylinder interior): (u, v) = (1, 0)
    """
    # -------- Collocation points (PDE) --------
    x = np.random.uniform(-1, 2, (n_collocation * 2, 1))
    y = np.random.uniform(-1, 1, (n_collocation * 2, 1))
    t = np.random.uniform(0, t_max, (n_collocation * 2, 1))
    
    # Remove points inside the cylinder
    mask = (x**2 + y**2) > 0.5**2
    x_f = x[mask][:n_collocation].reshape(-1, 1)
    y_f = y[mask][:n_collocation].reshape(-1, 1)
    t_f = t[mask][:n_collocation].reshape(-1, 1)
    X_f = np.hstack((x_f, y_f, t_f))
    
    # -------- Boundary points --------
    # Top/bottom walls y = ±1, u=v=0
    x_w = np.random.uniform(-1, 2, (n_boundary, 1))
    t_w = np.random.uniform(0, t_max, (n_boundary, 1))
    pts_wall_top = np.hstack([x_w,  np.ones_like(x_w),  t_w])
    pts_wall_bot = np.hstack([x_w, -np.ones_like(x_w),  t_w])
    pts_wall = np.vstack([pts_wall_top, pts_wall_bot])
    u_wall = np.zeros((pts_wall.shape[0], 2))  # (u,v)=(0,0)
    
    # Cylinder r = 0.5, u=v=0
    theta = np.random.uniform(0, 2*np.pi, (n_boundary, 1))
    t_c = np.random.uniform(0, t_max, (n_boundary, 1))
    pts_cyl = np.hstack([0.5*np.cos(theta), 0.5*np.sin(theta), t_c])
    u_cyl = np.zeros((pts_cyl.shape[0], 2))
    
    # Inlet x = -1, (u,v)=(1,0)
    y_in = np.random.uniform(-1, 1, (n_boundary, 1))
    t_in = np.random.uniform(0, t_max, (n_boundary, 1))
    pts_in = np.hstack([-np.ones_like(y_in), y_in, t_in])
    u_in = np.hstack([np.ones_like(y_in), np.zeros_like(y_in)])
    
    X_b = np.vstack([pts_wall, pts_cyl, pts_in])
    U_b = np.vstack([u_wall,  u_cyl,    u_in])
    
    # -------- Initial Condition (t=0) --------
    x0 = np.random.uniform(-1, 2, (n_ic * 2, 1))
    y0 = np.random.uniform(-1, 1, (n_ic * 2, 1))
    mask0 = (x0**2 + y0**2) > 0.5**2
    x_ic = x0[mask0][:n_ic].reshape(-1, 1)
    y_ic = y0[mask0][:n_ic].reshape(-1, 1)
    t_ic = np.zeros_like(x_ic)  # t = 0
    X_ic = np.hstack([x_ic, y_ic, t_ic])
    # IC: initial flow is uniform inflow (u, v) = (1, 0)
    U_ic = np.hstack([np.ones_like(x_ic), np.zeros_like(x_ic)])
    
    return (
        torch.tensor(X_f,  dtype=torch.float32).to(DEVICE),
        torch.tensor(X_b,  dtype=torch.float32).to(DEVICE),
        torch.tensor(U_b,  dtype=torch.float32).to(DEVICE),
        torch.tensor(X_ic, dtype=torch.float32).to(DEVICE),
        torch.tensor(U_ic, dtype=torch.float32).to(DEVICE)
    )


# ==========================================
# 3. Single training run + visualization (Unsteady + Autoweight)
# ==========================================
def run_experiment(
    exp_name,
    activation,
    learning_rate,
    epochs,
    save_dir,
    seed=None
):
    """
    Unsteady + autoweight:
    - Track loss_bc / loss_ic / loss_pde during training
    - Track auto-weights w_bc / w_ic / w_pde
    - After training save:
        1) Loss curves + u field at one time snapshot
        2) Weight evolution over epochs
    """
    print(f"\n{'='*10} Running Experiment (Unsteady, Autoweight): {exp_name} ({activation.upper()}) {'='*10}")
    
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    X_f, X_b, U_b, X_ic, U_ic = get_dataset_unsteady()
    
    layers = [3, 64, 128, 256, 128, 64, 3]  # Input is 3 dims: (x, y, t)
    model = PINN(layers, activation_type=activation).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # ----- Track loss and weights -----
    loss_history = []
    bc_history = []
    ic_history = []
    pde_history = []
    
    w_bc_history = []
    w_ic_history = []
    w_pde_history = []
    
    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        # BC loss
        pred_b = model(X_b)
        loss_bc = torch.mean((pred_b[:, 0:2] - U_b)**2)
        
        # IC loss (t=0)
        pred_ic = model(X_ic)
        loss_ic = torch.mean((pred_ic[:, 0:2] - U_ic)**2)
        
        # PDE loss
        loss_pde = physics_loss_function_unsteady(
            model, X_f, Re=5000.0, create_graph=True
        )
        
        # -------- Auto weights (keep three terms roughly balanced) --------
        with torch.no_grad():
            sum_l = loss_bc.detach() + loss_ic.detach() + loss_pde.detach() + EPS
            w_bc = sum_l / (3.0 * loss_bc.detach() + EPS)
            w_ic = sum_l / (3.0 * loss_ic.detach() + EPS)
            w_pde = sum_l / (3.0 * loss_pde.detach() + EPS)
        
        loss = w_bc * loss_bc + w_ic * loss_ic + w_pde * loss_pde
        
        loss.backward()
        optimizer.step()
        
        # Record losses
        loss_history.append(loss.item())
        bc_history.append(loss_bc.item())
        ic_history.append(loss_ic.item())
        pde_history.append(loss_pde.item())
        
        # Record weights
        w_bc_history.append(float(w_bc.item()))
        w_ic_history.append(float(w_ic.item()))
        w_pde_history.append(float(w_pde.item()))
        
        # Print every epoch
        print(
            f"Ep {epoch+1:5d}/{epochs} | "
            f"Loss: {loss.item():.5e} | "
            f"BC: {loss_bc.item():.5e} | "
            f"IC: {loss_ic.item():.5e} | "
            f"PDE: {loss_pde.item():.5e} | "
            f"w_bc: {w_bc.item():.3e} | w_ic: {w_ic.item():.3e} | w_pde: {w_pde.item():.3e}"
        )
            
    print(f"Training Time: {time.time() - start_time:.2f}s")
    
    # ==========================================
    # Figure 1: loss curves + u(x,y,t=T_MAX)
    # ==========================================
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(loss_history, label='Total')
    plt.plot(bc_history,   label='BC')
    plt.plot(ic_history,   label='IC')
    plt.plot(pde_history,  label='PDE')
    plt.yscale('log')
    plt.title(f'{exp_name} Loss ({activation}) [unsteady, auto]')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # u field: plot u(x,y) at t = T_MAX
    plt.subplot(1, 2, 2)
    x_np = np.linspace(-1, 2, 100)
    y_np = np.linspace(-1, 1, 60)
    X, Y = np.meshgrid(x_np, y_np)
    XY_flat = np.hstack([
        X.flatten()[:, None],
        Y.flatten()[:, None]
    ])
    t_plot = T_MAX * np.ones_like(X.flatten()[:, None])
    XYT_star = np.hstack([XY_flat, t_plot])
    XYT_tensor = torch.tensor(XYT_star, dtype=torch.float32).to(DEVICE)
    
    with torch.no_grad():
        out = model(XYT_tensor)
        u_pred = out[:, 0].cpu().numpy().reshape(X.shape)
    
    # Mask cylinder region as NaN
    mask = (X**2 + Y**2) < 0.5**2
    u_pred[mask] = np.nan
    
    plt.contourf(X, Y, u_pred, 100, cmap='jet')
    plt.colorbar(label='u velocity')
    plt.title(f'Result at t={T_MAX:.2f}: {exp_name}')
    plt.axis('equal')
    
    plt.tight_layout()
    
    filename = f"result_unsteady_{exp_name}_{activation}_auto.png"
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path)
    print(f"Result saved to: {save_path}")
    plt.close()
    
    # ==========================================
    # Figure 2: weight evolution over epochs
    # ==========================================
    epochs_arr = np.arange(1, epochs + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs_arr, w_bc_history, label='w_bc')
    plt.plot(epochs_arr, w_ic_history, label='w_ic')
    plt.plot(epochs_arr, w_pde_history, label='w_pde')
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Weight value (log scale)')
    plt.title(f'Auto-weights over training\n{exp_name} ({activation})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    weight_path = os.path.join(save_dir, f"weights_unsteady_{exp_name}_{activation}_auto.png")
    plt.savefig(weight_path)
    print(f"Weight evolution plot saved to: {weight_path}")
    plt.close()
    
    return loss_history, w_bc_history, w_ic_history, w_pde_history


# ==========================================
# 4. Single training + test (for multiple seeds, Autoweight)
# ==========================================
def train_one_run_with_test(
    exp_name,
    activation,
    learning_rate,
    epochs,
    seed,
    test_data
):
    """
    One run (unsteady + autoweight):
    - Use seed to generate one training set
    - Use fixed test_data to compute test loss each epoch
    - Print train/test/BC/IC/PDE + weights every epoch
    - Return: train_losses, test_losses
    """
    print(f"\n=== {exp_name} | activation={activation}, seed={seed} (unsteady, auto) ===")
    
    # Set seed for this run
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # Training set
    X_f_train, X_b_train, U_b_train, X_ic_train, U_ic_train = get_dataset_unsteady()
    
    # Test set (passed in, fixed)
    X_f_test, X_b_test, U_b_test, X_ic_test, U_ic_test = test_data
    
    # Network
    layers = [3, 64, 128, 256, 128, 64, 3]
    model = PINN(layers, activation_type=activation).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    train_losses = []
    test_losses  = []
    
    for epoch in range(epochs):
        # -------- Train --------
        model.train()
        optimizer.zero_grad()
        
        # BC
        pred_b = model(X_b_train)
        loss_bc = torch.mean((pred_b[:, 0:2] - U_b_train)**2)
        
        # IC
        pred_ic = model(X_ic_train)
        loss_ic = torch.mean((pred_ic[:, 0:2] - U_ic_train)**2)
        
        # PDE (train, needs second derivatives + create_graph=True)
        loss_pde = physics_loss_function_unsteady(
            model, X_f_train, Re=5000.0, create_graph=True
        )
        
        # Auto-weights (based on training losses)
        with torch.no_grad():
            sum_l = loss_bc.detach() + loss_ic.detach() + loss_pde.detach() + EPS
            w_bc = sum_l / (3.0 * loss_bc.detach() + EPS)
            w_ic = sum_l / (3.0 * loss_ic.detach() + EPS)
            w_pde = sum_l / (3.0 * loss_pde.detach() + EPS)
        
        loss = w_bc * loss_bc + w_ic * loss_ic + w_pde * loss_pde
        
        loss.backward()
        optimizer.step()
        
        train_losses.append(loss.item())
        
        # -------- Test --------
        model.eval()
        # Do not use no_grad; PDE test needs higher-order grads
        pred_b_t = model(X_b_test)
        loss_bc_t = torch.mean((pred_b_t[:, 0:2] - U_b_test)**2)
        
        pred_ic_t = model(X_ic_test)
        loss_ic_t = torch.mean((pred_ic_t[:, 0:2] - U_ic_test)**2)
        
        # PDE test: needs second derivatives; create_graph=True (no backward anyway)
        loss_pde_t = physics_loss_function_unsteady(
            model, X_f_test, Re=5000.0, create_graph=True
        )
        
        # Reuse training-time w_bc/w_ic/w_pde to assemble a test total loss
        loss_t = w_bc * loss_bc_t + w_ic * loss_ic_t + w_pde * loss_pde_t
        test_losses.append(loss_t.item())
        
        # Print every epoch (train loss + weights)
        print(
            f"Seed {seed} Ep {epoch+1:5d}/{epochs} | "
            f"train={loss.item():.3e} | test={loss_t.item():.3e} | "
            f"BC={loss_bc.item():.3e} | IC={loss_ic.item():.3e} | PDE={loss_pde.item():.3e} | "
            f"w_bc={w_bc.item():.3e} | w_ic={w_ic.item():.3e} | w_pde={w_pde.item():.3e}"
        )
    
    return np.array(train_losses), np.array(test_losses)


# ==========================================
# 5. Main: single experiment + shaded plot for 5 seeds
# ==========================================
if __name__ == "__main__":
    # Output directory
    OUTPUT_FOLDER = "/Users/zhiyuannie0831/Downloads/PINN for N-S/results_high_Re/unsteady/auto"
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    print(f"All images will be saved to: {os.path.abspath(OUTPUT_FOLDER)}")
    
    # ===== Single visualization run: tanh success / relu failure (unsteady + autoweight) =====
    SINGLE_EPOCHS = 6000
    LR_SINGLE     = 1e-4

    # Tanh success case
    loss_success, wbc_s, wic_s, wpde_s = run_experiment(
        exp_name="Unsteady_Success_Case_Auto",
        activation="tanh",
        learning_rate=LR_SINGLE,
        epochs=SINGLE_EPOCHS,
        save_dir=OUTPUT_FOLDER,
        seed=1234
    )

    # ReLU "failure" case (for comparison)
    loss_failure, wbc_f, wic_f, wpde_f = run_experiment(
        exp_name="Unsteady_Failure_Case_Auto",
        activation="relu",
        learning_rate=LR_SINGLE,
        epochs=SINGLE_EPOCHS,
        save_dir=OUTPUT_FOLDER,
        seed=5678
    )
    
    # Comparison plot (total loss)
    plt.figure(figsize=(6, 4))
    plt.plot(loss_success, label='Tanh (auto, unsteady)', linewidth=2)
    plt.plot(loss_failure, label='ReLU (auto, unsteady)', linewidth=2, linestyle='--')
    plt.yscale('log')
    plt.title("Activation Comparison (Unsteady, Auto Weights)")
    plt.xlabel("Epoch")
    plt.ylabel("Total Loss (log)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    comparison_path = os.path.join(OUTPUT_FOLDER, "comparison_loss_unsteady_auto.png")
    plt.savefig(comparison_path)
    print(f"Comparison plot saved to: {comparison_path}")
    plt.close()
    
    # ===== 5-seed experiments (tanh, autoweight, unsteady) =====
    N_RUNS    = 5
    EPOCHS    = 6000
    LR        = 1e-4
    BASE_SEED = 2025

    # Fix one test set first
    np.random.seed(2025)
    torch.manual_seed(2025)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2025)

    X_f_test, X_b_test, U_b_test, X_ic_test, U_ic_test = get_dataset_unsteady(
        n_collocation=2000,
        n_boundary=200,
        n_ic=200,
        t_max=T_MAX
    )
    test_data = (X_f_test, X_b_test, U_b_test, X_ic_test, U_ic_test)

    all_train = []
    all_test  = []

    for i in range(N_RUNS):
        seed = BASE_SEED + i
        exp_name = f"unsteady_tanh_auto_run{i+1}"
        
        train_losses, test_losses = train_one_run_with_test(
            exp_name=exp_name,
            activation="tanh",
            learning_rate=LR,
            epochs=EPOCHS,
            seed=seed,
            test_data=test_data
        )
        
        all_train.append(train_losses)
        all_test.append(test_losses)

    all_train = np.stack(all_train, axis=0)   # [N_RUNS, EPOCHS]
    all_test  = np.stack(all_test,  axis=0)

    mean_train = all_train.mean(axis=0)
    std_train  = all_train.std(axis=0)
    mean_test  = all_test.mean(axis=0)
    std_test   = all_test.std(axis=0)

    epochs_arr = np.arange(1, EPOCHS + 1)

    # Plot mean ± std with shaded area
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
    plt.title('Unsteady Train loss (mean ± std)\nTanh, auto weights')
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
    plt.title('Unsteady Test loss (mean ± std)\nTanh, auto weights')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    sweep_path = os.path.join(OUTPUT_FOLDER, "unsteady_tanh_auto_seed_sweep.png")
    plt.savefig(sweep_path)
    print(f"\nSeed sweep plot saved to: {sweep_path}")
    plt.close()
