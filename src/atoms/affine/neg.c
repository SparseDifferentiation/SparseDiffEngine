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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void forward(expr *node, const double *u)
{
    /* child's forward pass */
    expr_forward(node->left, u);

    /* negate values */
    for (int i = 0; i < node->size; i++)
    {
        node->value[i] = -node->left->value[i];
    }
}

static void jacobian_init_impl(expr *node)
{
    expr *x = node->left;
    /* initialize child's jacobian */
    jacobian_init(x);

    /* same sparsity pattern as child */
    node->jacobian = copy_sparsity_matrices_alloc(x->jacobian);
}

static void eval_jacobian_impl(expr *node)
{
    /* evaluate child's jacobian */
    eval_jacobian(node->left);

    /* negate values only (sparsity pattern set in jacobian_init_impl) */
    for (int k = 0; k < node->left->jacobian->nnz; k++)
    {
        node->jacobian->x[k] = -node->left->jacobian->x[k];
    }
}

static void wsum_hess_init_impl(expr *node)
{
    expr *x = node->left;

    /* initialize child's wsum_hess */
    wsum_hess_init(x);

    /* weights passed to the child */
    node->work->dwork = (double *) sp_malloc(node->size * sizeof(double));

    /* same sparsity pattern as child (polymorphic copy) */
    node->wsum_hess = copy_sparsity_matrices_alloc(x->wsum_hess);
}

static void eval_wsum_hess_impl(expr *node, const double *w)
{
    /* For f(x) = -g(x): sum_i w_i Hf_i = sum_i (-w_i) Hg_i */
    for (int i = 0; i < node->size; i++)
    {
        node->work->dwork[i] = -w[i];
    }
    eval_wsum_hess(node->left, node->work->dwork);
    memcpy(node->wsum_hess->x, node->left->wsum_hess->x,
           node->wsum_hess->nnz * sizeof(double));
}

static bool is_affine(const expr *node)
{
    return node->left->is_affine(node->left);
}

static expr *new_same_atom(const expr *node, expr *left, expr *right)
{
    (void) node;
    (void) right;
    return new_neg(left);
}

expr *new_neg(expr *child)
{
    expr *node = (expr *) sp_calloc(1, sizeof(expr));
    init_expr(node, child->d1, child->d2, child->n_vars, forward, jacobian_init_impl,
              eval_jacobian_impl, is_affine, wsum_hess_init_impl,
              eval_wsum_hess_impl, NULL);
    node->type = ATOM_NEG;
    node->left = child;
    expr_retain(child);
    node->new_same_atom = new_same_atom;

    return node;
}
