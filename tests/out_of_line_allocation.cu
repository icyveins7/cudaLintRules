void ns::Buffer<int>::release() { cudaFreeAsync(ptr, stream); }
