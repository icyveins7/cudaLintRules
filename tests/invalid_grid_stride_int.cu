__global__ void wrong_grid_stride(int width, int height) {
  for (unsigned int linear = blockIdx.x * blockDim.x + threadIdx.x;
       linear < width; linear += gridDim.x * blockDim.x) {
  }
  for (size_t row = threadIdx.y + blockDim.y * blockIdx.y;
       row < height; row = row + blockDim.y * gridDim.y) {
  }
  for (auto column = blockIdx.x * blockDim.x + threadIdx.x;
       column < width; column += blockDim.x * gridDim.x) {
  }
  for (unsigned unrelated = 0; unrelated < width;
       unrelated += blockDim.x * gridDim.x) {
  }
}
