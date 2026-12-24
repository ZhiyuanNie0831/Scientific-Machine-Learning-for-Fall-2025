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
    Input: (x, y) -> 2 dims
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

def physics_loss_function(model, x_in, Re=5000.0, create_graph=True):
    """
    Steady 2D Navier-Stokes + continuity:
      u*u_x + v*u_y + p_x - (1/Re)(u_xx + u_yy) = 0
      u*v_x + v*v_y + p_y - (1/Re)(v_xx + v_yy) = 0
      u_x + v_y = 0
    """
    # Note: test also needs second derivatives, so keep create_graph=True
    x_in.requires_grad_(True)
    
    prediction = model(x_in)
    u = prediction[:, 0:1]
    v = prediction[:, 1:2]
    p = prediction[:, 2:3]
    
    # First-order derivatives
    u_g = compute_grad(u, x_in, create_graph=create_graph)
    v_g = compute_grad(v, x_in, create_graph=create_graph)
    p_g = compute_grad(p, x_in, create_graph=create_graph)
    u_x, u_y = u_g[:, 0:1], u_g[:, 1:2]
    v_x, v_y = v_g[:, 0:1], v_g[:, 1:2]
    p_x, p_y = p_g[:, 0:1], p_g[:, 1:2]

    # Second-order derivatives
    u_xx = compute_grad(u_x, x_in, create_graph=create_graph)[:, 0:1]
    u_yy = compute_grad(u_y, x_in, create_graph=create_graph)[:, 1:2]
    v_xx = compute_grad(v_x, x_in, create_graph=create_graph)[:, 0:1]
    v_yy = compute_grad(v_y, x_in, create_graph=create_graph)[:, 1:2]
    
    # PDE residuals
    f_u = (u * u_x + v * u_y) + p_x - (1.0 / Re) * (u_xx + u_yy)
    f_v = (u * v_x + v * v_y) + p_y - (1.0 / Re) * (v_xx + v_yy)
    f_c = u_x + v_y
    
    loss_f = torch.mean(f_u**2) + torch.mean(f_v**2) + torch.mean(f_c**2)
    return loss_f

def get_dataset(n_collocation=2000, n_boundary=200):
    """
    Steady cylinder flow:
      Domain: [-1, 2] x [-1, 1], remove a cylinder with radius 0.5
      BC:
        - Top/bottom walls: y = ±1, u = v = 0
        - Cylinder wall: r = 0.5, u = v = 0
        - Inlet: x = -1, (u, v) = (1, 0)
    """
    # Collocation points (PDE)
    x = np.random.uniform(-1, 2, (n_collocation * 2, 1))
    y = np.random.uniform(-1, 1, (n_collocation * 2, 1))
    
    # Remove points inside the cylinder
    mask = (x**2 + y**2) > 0.5**2
    val_x = x[mask][:n_collocation].reshape(-1, 1)
    val_y = y[mask][:n_collocation].reshape(-1, 1)
    points_f = np.hstack((val_x, val_y))
    
    # Boundary points
    x_w = np.random.uniform(-1, 2, (n_boundary, 1))
    # Top/bottom walls y = ±1
    pts_wall = np.vstack([
        np.hstack([x_w,  np.ones_like(x_w)]),
        np.hstack([x_w, -np.ones_like(x_w)])
    ])
    u_wall = np.zeros((pts_wall.shape[0], 2))  # (u,v)=(0,0)
    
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
# 3. Single training run + visualization (Success / Failure)
# ==========================================
def run_experiment(
    exp_name,
    activation,
    learning_rate,
    epochs,
    w_bc,
    w_pde,
    save_dir,
    seed=None
):
    print(f"\n{'='*10} Running Experiment: {exp_name} ({activation.upper()}) {'='*10}")
    
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    X_f, X_b, U_b = get_dataset()
    
    layers = [2, 64, 128, 256, 128, 64, 3] 
    model = PINN(layers, activation_type=activation).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    loss_history = []
    bc_history = []
    pde_history = []
    
    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        # BC loss
        pred_b = model(X_b)
        loss_bc = torch.mean((pred_b[:, 0:2] - U_b)**2)
        # PDE loss
        loss_pde = physics_loss_function(model, X_f, Re=5000.0, create_graph=True)
        # Total loss (manual weights)
        loss = w_bc * loss_bc + w_pde * loss_pde
        
        loss.backward()
        optimizer.step()
        
        loss_history.append(loss.item())
        bc_history.append(loss_bc.item())
        pde_history.append(loss_pde.item())
        
        # Print every epoch
        print(
            f"Ep {epoch+1:5d}/{epochs} | "
            f"Loss: {loss.item():.5e} | "
            f"BC: {loss_bc.item():.5e} | "
            f"PDE: {loss_pde.item():.5e}"
        )
            
    print(f"Training Time: {time.time() - start_time:.2f}s")
    
    # ---- Figure 1: loss + u(x,y) field ----
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(loss_history, label='Total')
    plt.plot(bc_history,   label='BC')
    plt.plot(pde_history,  label='PDE')
    plt.yscale('log')
    plt.title(f'{exp_name} Loss ({activation})')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # u field
    plt.subplot(1, 2, 2)
    x_np = np.linspace(-1, 2, 100)
    y_np = np.linspace(-1, 1, 60)
    X, Y = np.meshgrid(x_np, y_np)
    XY_star = np.hstack((X.flatten()[:, None], Y.flatten()[:, None]))
    XY_tensor = torch.tensor(XY_star, dtype=torch.float32).to(DEVICE)
    
    with torch.no_grad():
        out = model(XY_tensor)
        u_pred = out[:, 0].cpu().numpy().reshape(X.shape)
    
    # Mask cylinder region as NaN
    mask = (X**2 + Y**2) < 0.5**2
    u_pred[mask] = np.nan
    
    plt.contourf(X, Y, u_pred, 100, cmap='jet')
    plt.colorbar(label='u velocity')
    plt.title(f'Result: {exp_name}')
    plt.axis('equal')
    
    plt.tight_layout()
    
    filename = f"result_{exp_name}_{activation}_manual_wbc{w_bc}_wpde{w_pde}.png"
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path)
    print(f"Result saved to: {save_path}")
    plt.close()
    
    return loss_history

# ==========================================
# 4. Single training + test (for multiple seeds)
# ==========================================
def train_one_run_with_test(
    exp_name,
    activation,
    learning_rate,
    epochs,
    w_bc,
    w_pde,
    seed,
    test_data
):
    """
    One run:
    - Use seed to generate one training set
    - Use fixed test_data to compute test loss each epoch
    - Print train/test/BC/PDE every epoch
    - Return: train_losses, test_losses
    """
    print(f"\n=== {exp_name} | activation={activation}, seed={seed} ===")
    
    # Set seed for this run
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # Training set
    X_f_train, X_b_train, U_b_train = get_dataset()
    
    # Test set (passed in, fixed)
    X_f_test, X_b_test, U_b_test = test_data
    
    # Network
    layers = [2, 64, 128, 256, 128, 64, 3]
    model = PINN(layers, activation_type=activation).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    train_losses = []
    test_losses  = []
    
    for epoch in range(epochs):
        # -------- Train --------
        model.train()
        optimizer.zero_grad()
        
        pred_b = model(X_b_train)
        loss_bc = torch.mean((pred_b[:, 0:2] - U_b_train)**2)
        loss_pde = physics_loss_function(model, X_f_train, Re=5000.0, create_graph=True)
        loss = w_bc * loss_bc + w_pde * loss_pde
        
        loss.backward()
        optimizer.step()
        
        train_losses.append(loss.item())
        
        # -------- Test --------
        model.eval()
        with torch.no_grad():
            pred_b_t = model(X_b_test)
            loss_bc_t = torch.mean((pred_b_t[:, 0:2] - U_b_test)**2)
        # PDE test also needs second derivatives, so keep create_graph=True
        loss_pde_t = physics_loss_function(model, X_f_test, Re=5000.0, create_graph=True)
        loss_t = w_bc * loss_bc_t + w_pde * loss_pde_t
        test_losses.append(loss_t.item())
        
        # Print every epoch
        print(
            f"Seed {seed} Ep {epoch+1:5d}/{epochs} | "
            f"train={loss.item():.3e} | test={loss_t.item():.3e} | "
            f"BC={loss_bc.item():.3e} | PDE={loss_pde.item():.3e}"
        )
    
    return np.array(train_losses), np.array(test_losses)

# ==========================================
# 5. Main: single experiment + shaded plot for 5 seeds
# ==========================================
if __name__ == "__main__":
    OUTPUT_FOLDER = "/Users/zhiyuannie0831/Downloads/PINN for N-S/results_high_Re/steady/fixed"
    print(f"All images will be saved to: {os.path.abspath(OUTPUT_FOLDER)}")
    
    # ===== Single visualization run: tanh success / relu failure =====
    W_BC  = 1000.0
    W_PDE = 10.0

    # Tanh success case
    loss_success = run_experiment(
        exp_name="Success_Case_Manual",
        activation="tanh",
        learning_rate=1e-4,
        epochs=6000,
        w_bc=W_BC,
        w_pde=W_PDE,
        save_dir=OUTPUT_FOLDER,
        seed=1234
    )

    # ReLU "failure" case (for comparison)
    loss_failure = run_experiment(
        exp_name="Failure_Case_Manual",
        activation="relu",
        learning_rate=1e-4,
        epochs=6000,
        w_bc=W_BC,
        w_pde=W_PDE,
        save_dir=OUTPUT_FOLDER,
        seed=5678
    )
    
    # Comparison plot
    plt.figure(figsize=(6, 4))
    plt.plot(loss_success, label='Tanh (manual)', linewidth=2)
    plt.plot(loss_failure, label='ReLU (manual)', linewidth=2, linestyle='--')
    plt.yscale('log')
    plt.title("Activation Comparison (Steady, Manual Weights)")
    plt.xlabel("Epoch")
    plt.ylabel("Total Loss (log)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    comparison_path = os.path.join(OUTPUT_FOLDER, "comparison_loss_manual.png")
    plt.savefig(comparison_path)
    print(f"Comparison plot saved to: {comparison_path}")
    plt.close()
    
    # ===== 5-seed experiments (tanh, manual weights) =====
    N_RUNS    = 5
    EPOCHS    = 6000
    LR        = 1e-4
    BASE_SEED = 2025

    # Fix one test set first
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
        exp_name = f"tanh_run{i+1}"
        
        train_losses, test_losses = train_one_run_with_test(
            exp_name=exp_name,
            activation="tanh",
            learning_rate=LR,
            epochs=EPOCHS,
            w_bc=W_BC,
            w_pde=W_PDE,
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
    plt.title('Steady Train loss (mean ± std)\nTanh, manual weights')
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
    plt.title('Steady Test loss (mean ± std)\nTanh, manual weights')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    sweep_path = os.path.join(OUTPUT_FOLDER, "steady_tanh_manual_seed_sweep.png")
    plt.savefig(sweep_path)
    print(f"\nSeed sweep plot saved to: {sweep_path}")
    plt.close()
