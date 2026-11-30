#define ALLOC(ptr, size) cudaMalloc(ptr, size)
#define ASYNC_ALLOC cudaMallocAsync
