#include "data.h"
#include "main.h"
#include "solver.h"

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>

// from internet to dbg
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err),     \
              __FILE__, __LINE__);                                             \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

#define GETK(data, nx, i, j) ((data)[(nx) * (j) + (i)])
#define SETK(data, nx, i, j, val) ((data)[(nx) * (j) + (i)] = (val))
__global__ void upd_hx_kern(double *hx, const double *ez, int nx, int ny,
                            double chy) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i < nx && j < ny - 1) {
    double hx_ij = GETK(hx, nx, i, j) -
                   chy * (GETK(ez, nx, i, j + 1) - GETK(ez, nx, i, j));
    SETK(hx, nx, i, j, hx_ij);
  }
}
// to be fixed
/*
__global__ void upd_hy_kern(double *hy, const double *ez, int nx, int ny,
                            double chx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i < nx - 1 && j < ny) {
    double hy_ij = GETK(hy, nx, i, j) +
                   chx * (GETK(ez, nx, i + 1, j) - GETK(ez, nx, i, j));
    SETK(hy, nx, i, j, hy_ij);
  }
}
*/
__global__ void upd_hy_kern(double *hy, const double *ez, int nx, int ny,
                            double chx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i < nx - 1 && j < ny) {
    double hy_ij = GETK(hy, nx-1, i, j) +  // Changed: nx -> nx-1
                   chx * (GETK(ez, nx, i + 1, j) - GETK(ez, nx, i, j));
    SETK(hy, nx-1, i, j, hy_ij);  // Changed: nx -> nx-1
  }
}
__global__ void upd_ez_kern(double *ez, const double *hx, const double *hy,
                            int nx, int ny, double cex, double cey) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1) {
    double ez_ij = GETK(ez, nx, i, j) +
                   cex * (GETK(hy, nx, i, j) - GETK(hy, nx, i - 1, j)) -
                   cey * (GETK(hx, nx, i, j) - GETK(hx, nx, i, j - 1));
    SETK(ez, nx, i, j, ez_ij);
  }
}
int solve(struct SimulationParams *sim_params,
          struct PhysicalParams *phys_params, int problem_id) {

  DEBUG_PRINT("Starting computation on process %d, with :\n\tnx from %d to "
              "%d\n\tny from %d to %d\n",
              0, 0, sim_params->nx - 1, 0, sim_params->ny - 1);

  struct data ez, hx, hy;
  if (init_data(&ez, "ez", sim_params->nx, sim_params->ny, sim_params->dx,
                sim_params->dy, 0.) ||
      init_data(&hx, "hx", sim_params->nx, sim_params->ny - 1, sim_params->dx,
                sim_params->dy, 0.) ||
      init_data(&hy, "hy", sim_params->nx - 1, sim_params->ny, sim_params->dx,
                sim_params->dy, 0.)) {
    printf("Error: could not allocate data\n");
    return EXIT_FAILURE;
  }

    // precomputed constant over iterations
    double chy = sim_params->dt / (sim_params->dy * phys_params->mu),
           chx = sim_params->dt / (sim_params->dx * phys_params->mu);
    double cex = sim_params->dt / (sim_params->dx * phys_params->eps),
           cey = sim_params->dt / (sim_params->dy * phys_params->eps);
    dim3 blockDim(32, 8);  // 256 threads per block
    dim3 gridDim_hx((sim_params->nx + blockDim.x - 1) / blockDim.x,
                    (sim_params->ny - 1 + blockDim.y - 1) / blockDim.y);
    dim3 gridDim_hy((sim_params->nx - 1 + blockDim.x - 1) / blockDim.x,
                 (sim_params->ny + blockDim.y - 1) / blockDim.y);
    dim3 gridDim_ez((sim_params->nx + blockDim.x - 1) / blockDim.x,
                    (sim_params->ny + blockDim.y - 1) / blockDim.y);
  double start = GET_TIME();
  for (int n = 0; n < sim_params->nt; n++) {
    if (n && (n % (sim_params->nt / 10)) == 0) {
      double time_sofar = GET_TIME() - start;
      double eta = (sim_params->nt - n) * time_sofar / n;
      printf("Computing time step %d/%d (ETA: %g seconds)     \r", n,
             sim_params->nt, eta);
      fflush(stdout);
    }
    upd_hx_kern<<<gridDim_hx, blockDim>>>(hx.values, ez.values, sim_params->nx,
                                          sim_params->ny, chy);
    // Update hy on GPU
    upd_hy_kern<<<gridDim_hy, blockDim>>>(hy.values, ez.values, sim_params->nx,
                                          sim_params->ny, chx);
    // Update ez on GPU
    upd_ez_kern<<<gridDim_ez, blockDim>>>(ez.values, hx.values, hy.values,
                                          sim_params->nx, sim_params->ny, cex,
                                          cey);
    CUDA_CHECK(cudaDeviceSynchronize());
    // impose source
    double t = n * sim_params->dt;
    switch (problem_id) {
    case 1:
    case 2:
{
  int src_i = sim_params->nx / 2;
  int src_j = sim_params->ny / 2;
  int src_idx = sim_params->nx * src_j + src_i;
  double source_val = sin(2.0 * M_PI * 2.4e9 * t);
  cudaMemcpy(&ez.values[src_idx], &source_val, sizeof(double),
             cudaMemcpyHostToDevice);
  break;
}
      // sinusoidal excitation at 2.4 GHz in the middle of the domain
      // source_val = sin(2. * M_PI * 2.4e9 * t);
      // cudaMemcpy(&ez.values[src_idx], &source_val, sizeof(double),
      //           cudaMemcpyHostToDevice);
      break;
    default:
      printf("Error: unknown source\n");
      break;
    }

    // output step data in VTK format
    if (sim_params->sampling_rate && !(n % sim_params->sampling_rate)) {
      struct data ez_host;
      ez_host.name = ez.name;
      ez_host.nx = ez.nx;
      ez_host.ny = ez.ny;
      ez_host.dx = ez.dx;
      ez_host.dy = ez.dy;
      ez_host.values = (double *)malloc(ez.nx * ez.ny * sizeof(double));
      cudaMemcpy(ez_host.values, ez.values, ez.nx * ez.ny * sizeof(double),
                 cudaMemcpyDeviceToHost);
      write_data_vtk(&ez_host, n, 0);
      free(ez_host.values);
    }
  }

  // write VTK manifest, linking to individual step data files
  write_manifest_vtk("ez", sim_params->dt, sim_params->nt,
                     sim_params->sampling_rate, 1);
  // write_manifest_vtk("hx", sim_params->dt, sim_params->nt, sampling_rate, 1);
  // write_manifest_vtk("hy", sim_params->dt, sim_params->nt, sampling_rate, 1);

  double time = GET_TIME() - start;
#ifndef STABILITY_STUDY

  printf("\nDone: %g seconds (%g MUpdates/s)\n", time,
         1.e-6 * (double)sim_params->nx * (double)sim_params->ny *
             (double)sim_params->nt / time);

#endif

  cudaFree(ez.values);
  cudaFree(hx.values);
  cudaFree(hy.values);
  // free_data(&ez);
  // free_data(&hx);
  // free_data(&hy);

  return EXIT_SUCCESS;
}
