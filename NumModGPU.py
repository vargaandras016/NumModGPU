import os
os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
# We need this line before importing numba. 
# Without this numba and PyTorch would use the same helper library (OpenMP) to split work between the CPU cores
# Which leads to the crash of the program.
# "workqueue" is Numba's own method for this.

import numpy as np
from numba import njit, prange
import torch
import time
import matplotlib.pyplot as plt

GPU = torch.device("mps") # PyTorch's name for the Apple GPU

h = 0.01
NUM_STEPS = 500

def initialize_data(N):
    rho = np.linspace(0, 50, N).astype(np.float32)
    initialvalues = np.ones((3, N), dtype=np.float32)
    return initialvalues, rho
# Apple GPU can work with float32 only

# ---------------------------------------------------------------------------------
""" A:  NUMPY, CPU, ARRAY approach """
# We use 1 CPU thread only. 
# Similar to what we did on the practical lesson
# But we consider x,y,z as N size arrays instead of numbers
# So in every calculation step we do the calculations for all N ODEs 

def lorenz_numpy(u, rho):
    x, y, z = u[0], u[1], u[2]
    dx = 10*(y - x)
    dy = x*(rho - z) - y
    dz = x*y - 8/3*z
    return np.stack([dx, dy, dz])

def rk4(f, u, rho, num_steps):
    for i in range(num_steps):
        k1 = f(u, rho)
        k2 = f(u + h/2*k1, rho)
        k3 = f(u + h/2*k2, rho)
        k4 = f(u + h*k3, rho)
        u = u + h/6*(k1 + 2*k2 + 2*k3 + k4)
    return u

def solve_numpy(initialvalues, rho, num_steps=NUM_STEPS):
    return rk4(lorenz_numpy, initialvalues, rho, num_steps)


# -------------------------------------------------------------------------------
""" B: NUMBA, CPU, KERNEL approach """
# We use all CPU threads here. 
# For this parallel computation we need Numba. 
# @njit: Numba compiles the function to machine code, so it runs as fast as C. 
# Without this it would be very slow, in part A) numpy did this work for us.
# prange: like range, but it splits the loop iterations between the CPU cores.

@njit
def lorenz_single_ODE(x, y, z, rho):
    return 10*(y - x), x*(rho - z) - y, x*y - 8/3*z

@njit(parallel=True)
def solve_numba(initialvalues, rho, num_steps=NUM_STEPS):
    N = len(rho)
    solution = np.zeros((3, N))
    for p in prange(N):
        x = initialvalues[0, p]
        y = initialvalues[1, p]
        z = initialvalues[2, p]
        r = rho[p]
        for _ in range(num_steps):
            k1x, k1y, k1z = lorenz_single_ODE(x, y, z, r)
            k2x, k2y, k2z = lorenz_single_ODE(x + h/2*k1x, y + h/2*k1y, z + h/2*k1z, r)
            k3x, k3y, k3z = lorenz_single_ODE(x + h/2*k2x, y + h/2*k2y, z + h/2*k2z, r)
            k4x, k4y, k4z = lorenz_single_ODE(x + h*k3x, y + h*k3y, z + h*k3z, r)
            x = x + h/6*(k1x + 2*k2x + 2*k3x + k4x)
            y = y + h/6*(k1y + 2*k2y + 2*k3y + k4y)
            z = z + h/6*(k1z + 2*k2z + 2*k3z + k4z)
        solution[0, p] = x
        solution[1, p] = y
        solution[2, p] = z
    return solution


# ------------------------------------------------------------------------------
""" C: PYTORCH, GPU, ARRAY approach"""
# Almost the same as A) but the data is on the GPU and we use PyTorch instead of NumPy arrays to run the calulation on the GPU
# Note that the rk4 function is exactly the same in A)

def lorenz_pytorch(u, rho):
    x, y, z = u[0], u[1], u[2]
    dx = 10*(y - x)
    dy = x*(rho - z) - y
    dz = x*y - 8/3*z
    return torch.stack([dx, dy, dz])

def solve_pytorch_gpu(initialvalues_gpu, rho_gpu, num_steps=NUM_STEPS):
    return rk4(lorenz_pytorch, initialvalues_gpu, rho_gpu, num_steps)

# ------------------------------------------------------------------------------
""" D: METAL, GPU, KERNEL approach """ 
# This part is written in Metal (MSL) which is the GPU's own language (similar to C)
# N GPU thread runs at the same time, each solving one dedicated ODE: 
# The pth thread solves the pth ODE 


METAL_KOD = """
#include <metal_stdlib>

// float3 datatype is a vector with 3 elements 
float3 lorenz(float3 u, float rho) {
    return float3(10.0f*(u.y - u.x),
                  u.x*(rho - u.z) - u.y,
                  u.x*u.y - 8.0f/3.0f*u.z);
}

// device float* means an array in the memory of the GPU 
// We give arguments from Python with "buffer" 
kernel void lorenz_rk4(device float* x            [[buffer(0)]],
                       device float* y            [[buffer(1)]],
                       device float* z            [[buffer(2)]],
                       device const float* rho    [[buffer(3)]],
                       constant float& h          [[buffer(4)]],
                       constant int& num_steps    [[buffer(5)]],
                       constant uint& N           [[buffer(6)]],
                       uint p [[thread_position_in_grid]])
{
    if (p >= N) return; 

    float3 u = float3(x[p], y[p], z[p]);
    float r = rho[p];

    for (int n = 0; n < num_steps; n++) {
        float3 k1 = lorenz(u, r);
        float3 k2 = lorenz(u + h/2*k1, r);
        float3 k3 = lorenz(u + h/2*k2, r);
        float3 k4 = lorenz(u + h*k3, r);
        u = u + h/6*(k1 + 2*k2 + 2*k3 + k4);
    }

    x[p] = u.x;  y[p] = u.y;  z[p] = u.z;
}
"""

# Compiling the metal code: 
gpu_kod = torch.mps.compile_shader(METAL_KOD)


def solve_metal(initialvalues_gpu, rho_gpu, num_steps=NUM_STEPS):
    N = len(rho_gpu)
    x = initialvalues_gpu[0].clone()
    y = initialvalues_gpu[1].clone()
    z = initialvalues_gpu[2].clone()
    gpu_kod.lorenz_rk4(x, y, z, rho_gpu, h, num_steps, N, threads=N)
    return torch.stack([x, y, z])


# ---------------------------------------------------------------------------
""" TIME MEASURMENT """ 

def measure_time(function):
    # Numba and Metal compiles during this first run, so we don't measure time here 
    function()
    torch.mps.synchronize()

    times = []
    # We will measure it 3 times and take the median  
    for _ in range(3):
        start = time.perf_counter()
        function()
        torch.mps.synchronize() # wait for the GPU
        times.append(time.perf_counter() - start)
    return np.median(times)


# ---------------------------------------------------------------------------------
""" MAIN """

N_VALUES = [10, 100, 1_000, 10_000, 100_000, 300_000, 1_000_000]
results = {"A": [], "B": [], "C": [], "D": []}   # run times in seconds

print("N,NumPy_ms,Numba_ms,PyTorch_ms,Metal_ms")

for N in N_VALUES:
    initialvalues, rho = initialize_data(N)
    initialvalues_gpu = torch.tensor(initialvalues, device=GPU)   # copy data to GPU
    rho_gpu = torch.tensor(rho, device=GPU)

    time_A = measure_time(lambda: solve_numpy(initialvalues, rho))
    time_B = measure_time(lambda: solve_numba(initialvalues, rho))
    time_C = measure_time(lambda: solve_pytorch_gpu(initialvalues_gpu, rho_gpu))
    time_D = measure_time(lambda: solve_metal(initialvalues_gpu, rho_gpu))

    results["A"].append(time_A)
    results["B"].append(time_B)
    results["C"].append(time_C)
    results["D"].append(time_D)

    print(f"{N},{time_A*1000:.2f},{time_B*1000:.2f},{time_C*1000:.2f},{time_D*1000:.2f}")

# Plot: throughput = how many (trajectory, step) pairs are computed in one second
labels = {
    "A": "A: NumPy, array (CPU)",
    "B": "B: Numba, kernel (CPU, 8 threads)",
    "C": "C: PyTorch, array (GPU)",
    "D": "D: Metal, kernel (GPU)",
}
plt.figure(figsize=(5.2, 3.4))
for key in "ABCD":
    throughput = np.array(N_VALUES)*NUM_STEPS/np.array(results[key])
    plt.loglog(N_VALUES, throughput, marker="o", label=labels[key])
plt.xlabel("ensemble size $N$ (independent Lorenz systems)")
plt.ylabel("throughput [trajectory-steps / s]")
plt.grid(alpha=0.3)
plt.legend(fontsize=7)
plt.savefig("exp1_throughput.pdf", bbox_inches="tight")