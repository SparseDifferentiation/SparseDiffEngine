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
#include "sparsediff_linalg/tracked_alloc.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

/* Promote broadcasts a scalar expression to a vector/matrix shape.
 * This matches CVXPY's promote atom which only handles scalars. */

static void forward(expr *node, const double *u)
{
    expr_forward(node->left, u);

    /* broadcast scalar value to all output elements */
    for (int i = 0; i < node->size; i++)
    {
        node->value[i] = node->left->value[0];
    }
}

static void jacobian_init_impl(expr *node)
{
    expr *x = node->left;
    jacobian_init(x);

    /* every output row is the child's single row (row 0): a row gather with an
       all-zero map. The map is bound to node->jacobian, so it is not kept. */
    int *map = (int *) sp_calloc(node->size, sizeof(int));
    node->jacobian = x->jacobian->row_gather_alloc(x->jacobian, map, node->size);
    sp_free(map);
}

static void eval_jacobian_impl(expr *node)
{
    eval_jacobian(node->left);

    /* tile the child's single row into the preallocated output. */
    node->left->jacobian->row_gather_fill_values(node->left->jacobian,
                                                 node->jacobian);
}

static void wsum_hess_init_impl(expr *node)
{
    wsum_hess_init(node->left);
    node->wsum_hess = copy_sparsity_matrices_alloc(node->left->wsum_hess);
}

static void eval_wsum_hess_impl(expr *node, const double *w)
{
    /* Sum all weights (they all correspond to the same scalar child) */
    double sum_w = 0.0;
    for (int i = 0; i < node->size; i++)
    {
        sum_w += w[i];
    }

    /* evaluate child's wsum_hess with summed weight */
    eval_wsum_hess(node->left, &sum_w);

    /* copy values */
    memcpy(node->wsum_hess->x, node->left->wsum_hess->x,
           node->left->wsum_hess->nnz * sizeof(double));
}

static bool is_affine(const expr *node)
{
    return node->left->is_affine(node->left);
}

expr *new_promote(expr *child, int d1, int d2)
{
    assert(child->size == 1);
    expr *node = (expr *) sp_calloc(1, sizeof(expr));
    init_expr(node, d1, d2, child->n_vars, forward, jacobian_init_impl,
              eval_jacobian_impl, is_affine, wsum_hess_init_impl,
              eval_wsum_hess_impl, NULL);
    node->kind = ATOM_PROMOTE;
    node->left = child;
    expr_retain(child);

    return node;
}
