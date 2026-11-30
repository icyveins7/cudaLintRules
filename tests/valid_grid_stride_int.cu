__global__ void grid_stride(int rows, int cols, int depths) {
  for (int row = blockIdx.y * blockDim.y + threadIdx.y;
       row < rows; row += blockDim.y * gridDim.y) {
    for (int col = threadIdx.x + blockDim.x * blockIdx.x;
         col < cols; col = col + gridDim.x * blockDim.x) {
    }
  }
  for (int depth = threadIdx.z + blockIdx.z * blockDim.z;
       depth < depths; depth += gridDim.z * blockDim.z) {
  }
  for (unsigned unrelated = 0; unrelated < cols; ++unrelated) {
  }
}
