/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef TEST_CUDA_COMMON_H
#define TEST_CUDA_COMMON_H

#include <cuda.h>
#include <mpi.h>
#include <stdio.h>


#define PRINT_ROOT(_fmt, ...) \
    do { \
        int _rank; \
        MPI_Comm_rank(MPI_COMM_WORLD, &_rank); \
        if (_rank == 0) { \
            fprintf(stdout, _fmt, ##__VA_ARGS__); \
        } \
    } while (0)


typedef struct init_params *init_params_h;


typedef struct {
    CUdeviceptr ptr;
    size_t      size;
    void        *obj;
} alloc_mem_t;


typedef struct {
    int         rank;
    alloc_mem_t send;
    alloc_mem_t recv;
    size_t      size;
    const void  *xfer_args;
    void        *xfer_data;
} xfer_params_t;


typedef void (*xfer_t)(const xfer_params_t*);


typedef void (*xfer_init_t)(xfer_params_t*);
typedef void (*xfer_cleanup_t)(xfer_params_t*);


int test_cuda_init(int argc, char **argv, init_params_h *init_params_p);


void test_cuda(const init_params_h init_params, const xfer_t xfer,
               const xfer_init_t init, const xfer_cleanup_t cleanup,
               const void *xfer_args);


/* Returns nonzero on rank 0 if any test case failed */
int test_cuda_cleanup(const init_params_h init_params);

#endif
