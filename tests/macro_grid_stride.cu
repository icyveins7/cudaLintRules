#define GRID_STRIDE(n) for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
#define STRIDE (blockDim.x * gridDim.x)
