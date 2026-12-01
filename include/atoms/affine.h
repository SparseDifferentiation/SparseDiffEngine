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
#ifndef AFFINE_H
#define AFFINE_H

#include "expr.h"
#include "sparsediff_linalg/CSR_matrix.h"

expr *new_add(expr *left, expr *right);
expr *new_neg(expr *child);

/* Op predicates used by the vectorizer (vectorize.c). */
bool expr_is_add(const expr *node);
bool expr_is_hstack(const expr *node);
/* A constant leaf: parameter node with param_id == PARAM_FIXED. */
bool expr_is_fixed_parameter(const expr *node);

expr *new_sum(expr *child, int axis);
expr *new_hstack(expr **args, int n_args, int n_vars);
expr *new_vstack(expr **args, int n_args, int n_vars);
expr *new_promote(expr *child, int d1, int d2);
expr *new_trace(expr *child);

expr *new_parameter(int d1, int d2, int param_id, int n_vars, const double *values);
expr *new_variable(int d1, int d2, int var_id, int n_vars);

expr *new_index(expr *child, int d1, int d2, const int *indices, int n_idxs);
expr *new_reshape(expr *child, int d1, int d2);
expr *new_broadcast(expr *child, int target_d1, int target_d2);
expr *new_diag_vec(expr *child);
expr *new_diag_mat(expr *child);
expr *new_upper_tri(expr *child);
expr *new_transpose(expr *child);

/* Left matrix multiplication: A @ f(x) where A is a constant sparse matrix.
   param_node is NULL for fixed constants. We currently do not support sparse
   parameters, so param_node should always be null. */
expr *new_left_matmul(expr *param_node, expr *u, const CSR_matrix *A);

/* Left matrix multiplication: A @ f(x) where A is a constant dense matrix
   (in row-major, m x n, with values given by 'data') or a parameter
   representing a dense m x n matrix in row-major.

   The 'data' pointer only represents the values of the dense matrix if
   param_node is null. If param_node is not null, data must be null. */
expr *new_left_matmul_dense(expr *param_node, expr *u, int m, int n,
                            const double *data);

/* Right matrix multiplication: f(x) @ A where A is a constant sparse matrix.
   We currently do not support sparse parameters, so param_node should always be
   null. */
expr *new_right_matmul(expr *param_node, expr *u, const CSR_matrix *A);

/* Right matrix multiplication: f(x) @ A where A is a constant dense matrix
   (in row-major, m x n, with values given by 'data') or a parameter
   representing a dense m x n matrix in row-major.

   The 'data' pointer only represents the values of the dense matrix if
   param_node is null. If param_node is not null, data must be null. */
expr *new_right_matmul_dense(expr *param_node, expr *u, int m, int n,
                             const double *data);

/* Scalar multiplication: a * f(x) where a comes from param_node */
expr *new_scalar_mult(expr *param_node, expr *child);

/* Vector elementwise multiplication: a . f(x) where a comes from
 * param_node */
expr *new_vector_mult(expr *param_node, expr *child);

/* 1D full convolution: y = conv(param_node, child) where param_node is the
   kernel and may either represent a constant or an updatable parameter */
expr *new_convolve(expr *param_node, expr *child);

/* Kronecker product Z = kron(A, B), where A is p x q and B is r x s. param_node
   holds the variable-free constant/parameter operand and child the variable one.
   active_blocks lists the column-major indices of the constant operand's nonzero
   entries; only the output rows they cover are materialized.

   left_kron:  A = param_node, B = child; active_blocks index into A.
   right_kron: A = child, B = param_node; active_blocks index into B. */
expr *new_left_kron(expr *param_node, expr *child, int p, int q, int r, int s,
                    const int *active_blocks, int n_active);
expr *new_right_kron(expr *param_node, expr *child, int p, int q, int r, int s,
                     const int *active_blocks, int n_active);

#endif /* AFFINE_H */
