/*
 * Copyright 2026 Daniel Cederberg and William Zhang
 *
 * This file is part of the SparseDiffEngine project.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "atoms/affine.h"
#include "sparsediff_linalg/CSR_matrix.h"
#include "sparsediff_linalg/matmul.h"
#include "sparsediff_linalg/matrix.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include "subexpr.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 1D full convolution: y = conv(a, child), where a is a length-m kernel
 * held by param_source and child is a length-n vector. Output length is
 * m + n - 1. In matrix form, y = T(a) @ child, where T(a) is the
 * (m+n-1) x n Toeplitz/convolution matrix with T(a)[k, j] = a[k-j] when
 * 0 <= k-j < m. */

/* Fill T_csr's row pointers and column indices for the 1D full-convolution
   Toeplitz matrix T(a), sized (m+n-1) x n with m*n nonzeros. Values (x) are
   not written; call conv_matrix_fill_values to populate them. */
static void conv_matrix_fill_sparsity(CSR_matrix *T_csr, int m, int n)
{
    int nnz = 0;
    for (int r = 0; r < T_csr->m; r++)
    {
        T_csr->p[r] = nnz;
        int col_lo = r - m + 1 > 0 ? r - m + 1 : 0;
        int col_hi = r < n - 1 ? r : n - 1;
        for (int col = col_lo; col <= col_hi; col++)
        {
            T_csr->i[nnz] = col;
            nnz++;
        }
    }
    T_csr->p[T_csr->m] = nnz;
}

/* Overwrite T_csr->x from kernel a, using the sparsity already written by
   conv_matrix_fill_sparsity. T[r, col] = a[r - col]. */
static void conv_matrix_fill_values(CSR_matrix *T_csr, const double *a)
{
    for (int r = 0; r < T_csr->m; r++)
    {
        for (int k = T_csr->p[r]; k < T_csr->p[r + 1]; k++)
        {
            T_csr->x[k] = a[r - T_csr->i[k]];
        }
    }
}

static void forward(expr *node, const double *u)
{
    expr *child = node->left;
    convolve_expr *cnode = (convolve_expr *) node;

    if (cnode->base.needs_parameter_refresh)
    {
        expr_forward(cnode->param_source, NULL);
        /* refresh the convolution matrix values if it exists (necessary to check
           for null in case someone calls forward before initializing the jacobian,
           which might happen when we expose Python bindings to SparseDiffEngine) */
        if (cnode->T != NULL)
        {
            conv_matrix_fill_values(cnode->T->to_csr(cnode->T),
                                    cnode->param_source->value);
            matrix_values_changed(cnode->T);
        }
        cnode->base.needs_parameter_refresh = false;
    }

    expr_forward(child, u);

    const double *a = cnode->param_source->value;
    const double *x = child->value;
    double *y = node->value;

    memset(y, 0, node->size * sizeof(double));
    for (int j = 0; j < cnode->n; j++)
    {
        for (int i = 0; i < cnode->m; i++)
        {
            y[i + j] += a[i] * x[j];
        }
    }
}

static void jacobian_init_impl(expr *node)
{
    expr *child = node->left;
    convolve_expr *cnode = (convolve_expr *) node;
    int m = cnode->m;
    int n = cnode->n;
    const double *a = cnode->param_source->value;

    jacobian_init(child);

    /* Build convolution matrix of size (m+n-1) x n with m*n nonzeros */
    CSR_matrix *T = new_CSR_matrix(m + n - 1, n, m * n);
    conv_matrix_fill_sparsity(T, m, n);
    conv_matrix_fill_values(T, a);
    cnode->T = new_sparse_matrix(T);

    /* J = T @ J_child; its kind follows the child's (sparse, permuted_dense or
       stacked_pd) */
    node->jacobian = BA_matrices_alloc(cnode->T, child->jacobian);
}

static void eval_jacobian_impl(expr *node)
{
    expr *child = node->left;
    convolve_expr *cnode = (convolve_expr *) node;

    eval_jacobian(child);

    /* J = T @ J_child */
    BA_matrices_fill_values(cnode->T, child->jacobian, node->jacobian);
}

static void wsum_hess_init_impl(expr *node)
{
    expr *child = node->left;
    convolve_expr *cnode = (convolve_expr *) node;

    wsum_hess_init(child);
    node->wsum_hess = copy_sparsity_matrices_alloc(child->wsum_hess);
    node->work->dwork = (double *) sp_malloc(cnode->n * sizeof(double));
}

static void eval_wsum_hess_impl(expr *node, const double *w)
{
    expr *child = node->left;
    convolve_expr *cnode = (convolve_expr *) node;
    const double *a = cnode->param_source->value;
    double *w_prime = node->work->dwork;

    /* w' = conv_matrix.T w, so w'[j] = sum_{i=0..m-1} a[i] * w[i + j]. */
    for (int j = 0; j < cnode->n; j++)
    {
        double sum = 0.0;
        for (int i = 0; i < cnode->m; i++)
        {
            sum += a[i] * w[i + j];
        }
        w_prime[j] = sum;
    }

    eval_wsum_hess(child, w_prime);
    memcpy(node->wsum_hess->x, child->wsum_hess->x,
           node->wsum_hess->nnz * sizeof(double));
}

static bool is_affine(const expr *node)
{
    return node->left->is_affine(node->left);
}

/* param_source lives outside left/right, so the refresh walk reaches it
   here -- and reports whether it actually holds an updatable parameter. */
static bool set_needs_refresh_param_source(expr *node)
{
    return expr_set_needs_refresh(((convolve_expr *) node)->param_source);
}

static void free_type_data(expr *node)
{
    convolve_expr *cnode = (convolve_expr *) node;
    free_matrix(cnode->T);
    free_expr(cnode->param_source);
}

expr *new_convolve(expr *param_node, expr *child)
{
    /* Accept both (n, 1) column and (1, n) row shapes — numpy-style 1D
       arrays reach us as (1, n) through the Python bindings, and the math
       is shape-agnostic (flat buffers of size m + n - 1). Output shape
       matches the input orientation. */
    int m = param_node->size;
    int n, d1, d2;
    if (child->d2 == 1)
    {
        n = child->d1;
        d1 = m + n - 1;
        d2 = 1;
    }
    else if (child->d1 == 1)
    {
        n = child->d2;
        d1 = 1;
        d2 = m + n - 1;
    }
    else
    {
        fprintf(stderr, "Error in new_convolve: child must be a vector "
                        "(shape (n, 1) or (1, n))\n");
        exit(1);
    }

    convolve_expr *cnode = (convolve_expr *) sp_calloc(1, sizeof(convolve_expr));
    expr *node = &cnode->base;
    init_expr(node, d1, d2, child->n_vars, forward, jacobian_init_impl,
              eval_jacobian_impl, is_affine, wsum_hess_init_impl,
              eval_wsum_hess_impl, free_type_data);
    node->type = ATOM_CONVOLVE;
    node->left = child;
    expr_retain(child);

    cnode->param_source = param_node;
    expr_retain(param_node);
    cnode->m = m;
    cnode->n = n;

    /* Ensure first forward() pulls current param values through any
       broadcast/promote wrappers and reflects them in T (once T is built). */
    cnode->base.needs_parameter_refresh = true;
    cnode->base.set_needs_refresh_children = set_needs_refresh_param_source;

    return node;
}
