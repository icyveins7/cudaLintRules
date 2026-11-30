template <typename T> __global__ void valid(const T *d_in, T *d_out, int n, T d_array[]) {
  extern __shared__ int s_buf[];
  int *s_ptr = &s_buf[10], *s_next = s_ptr + 1;
  SharedMemory<T> smem;
  T *s_data = smem.getPointer();
  MyScratch<T> scratch;
  T *s_custom = scratch.data();
  int *other = nullptr;
}
