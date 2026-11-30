__global__ void aliased_stride(int count) {
  int lane = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (unsigned index = lane; index < count; index += stride) {
  }
}
