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
#include "sparsediff_linalg/matrix.h"
#include "sparsediff_linalg/matrix_sum.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include "vectorize.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

static void forward(expr *node, const double *u)
{
    /* children's forward passes */
    node->left->forward(node->left, u);
    node->right->forward(node->right, u);

    /* add left and right values */
    for (int i = 0; i < node->size; i++)
    {
        node->value[i] = node->left->value[i] + node->right->value[i];
    }
}

static void jacobian_init_impl(expr *node)
{
    /* initialize children's jacobians */
    jacobian_init(node->left);
    jacobian_init(node->right);

    /* we never have to store more than the sum of children's nnz */
    int nnz_max = node->left->jacobian->nnz + node->right->jacobian->nnz;
    node->jacobian = new_sparse_matrix_alloc(node->size, node->n_vars, nnz_max);

    /* fill sparsity pattern */
    sum_matrices_alloc(node->left->jacobian, node->right->jacobian, node->jacobian);
}

static void eval_jacobian_impl(expr *node)
{
    /* evaluate children's jacobians */
    eval_jacobian(node->left);
    eval_jacobian(node->right);

    /* sum children's jacobians */
    sum_matrices_fill_values(node->left->jacobian, node->right->jacobian,
                             node->jacobian);
}

static void wsum_hess_init_impl(expr *node)
{
    /* initialize children's wsum_hess */
    wsum_hess_init(node->left);
    wsum_hess_init(node->right);

    /* sparsity pattern of the sum of children's hessians */
    matrix *ops[2] = {node->left->wsum_hess, node->right->wsum_hess};
    node->wsum_hess = sum_n_matrices_alloc(ops, 2);
}

static void eval_wsum_hess_impl(expr *node, const double *w)
{
    /* add each child's hessian right after evaluating it: if the children
       share a subexpression, evaluating the right child may overwrite the left
       child's hessian values */
    sum_n_matrices_fill_zero(node->wsum_hess);
    eval_wsum_hess(node->left, w);
    sum_n_matrices_fill_add(node->left->wsum_hess, 0, node->wsum_hess);
    eval_wsum_hess(node->right, w);
    sum_n_matrices_fill_add(node->right->wsum_hess, 1, node->wsum_hess);
}

static bool is_affine(const expr *node)
{
    return node->left->is_affine(node->left) && node->right->is_affine(node->right);
}

bool expr_is_add(const expr *node)
{
    return node->forward == forward;
}

/* stack of k adds: add of the stacked children */
static expr *stack_add(expr **nodes, int k)
{
    expr *zl = vectorize_zip_children(nodes, k, false);
    expr *zr = vectorize_zip_children(nodes, k, true);
    vectorize_align(&zl, &zr);
    return new_add(zl, zr);
}

expr *new_add(expr *left, expr *right)
{
    assert(left->d1 == right->d1 && left->d2 == right->d2);
    expr *node = (expr *) sp_calloc(1, sizeof(expr));
    init_expr(node, left->d1, left->d2, left->n_vars, forward, jacobian_init_impl,
              eval_jacobian_impl, is_affine, wsum_hess_init_impl,
              eval_wsum_hess_impl, NULL);
    node->left = left;
    node->right = right;
    expr_retain(left);
    expr_retain(right);
    node->stack = stack_add;

    return node;
}
