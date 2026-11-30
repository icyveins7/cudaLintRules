template <typename T> __global__ void invalid(T *input, T output[], int count) {
  extern __shared__ T buf[];
  T *ptr = &buf[10], *next = ptr + 1;
  SharedMemory<T> smem;
  T *wrapped = smem.getPointer();
  MyScratch<T> scratch;
  T *custom = scratch.data();
  T *unrelated = nullptr;
  __shared__ T *pointer_in_shared_storage;
}

__device__ void helper(int *input) {
  extern __shared__ int buf[];
  int *ptr = &buf[10];
}
