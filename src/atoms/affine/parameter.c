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
#include "sparsediff_linalg/tracked_alloc.h"
#include "subexpr.h"
#include "vectorize.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void forward(expr *node, const double *u)
{
    /* Parameters/constants don't depend on u; values are already set */
    (void) node;
    (void) u;
}

static void jacobian_init_impl(expr *node)
{
    /* Zero jacobian: size x n_vars with 0 nonzeros. */
    node->jacobian = new_sparse_matrix_alloc(node->size, node->n_vars, 0);
}

static void eval_jacobian_impl(expr *node)
{
    (void) node;
}

static void wsum_hess_init_impl(expr *node)
{
    /* Zero Hessian: n_vars x n_vars with 0 nonzeros. */
    node->wsum_hess = new_sparse_matrix_alloc(node->n_vars, node->n_vars, 0);
}

static void eval_wsum_hess_impl(expr *node, const double *w)
{
    (void) node;
    (void) w;
}

/* A leaf has no children, so it reports its own parameter-ness here. */
static bool set_needs_refresh_children(expr *node)
{
    return ((parameter_expr *) node)->param_id >= 0;
}

static bool is_affine(const expr *node)
{
    (void) node;
    return true;
}

bool expr_is_fixed_parameter(const expr *node)
{
    return node->forward_impl == forward &&
           ((const parameter_expr *) node)->param_id == PARAM_FIXED;
}

/* stack of k constants: one constant holding the concatenated values. Updatable
   parameters are never merged (the host holds pointers to their nodes). */
static expr *stack_parameter(expr **nodes, int k)
{
    for (int j = 0; j < k; j++)
    {
        if (!expr_is_fixed_parameter(nodes[j])) return NULL;
    }
    int size = nodes[0]->size;
    double *values = (double *) sp_malloc(k * size * sizeof(double));
    for (int j = 0; j < k; j++)
    {
        memcpy(values + j * size, nodes[j]->value, size * sizeof(double));
    }
    expr *z = new_parameter(nodes[0]->d1, k * nodes[0]->d2, PARAM_FIXED,
                            nodes[0]->n_vars, values);
    sp_free(values);
    return z;
}

expr *new_parameter(int d1, int d2, int param_id, int n_vars, const double *values)
{
    parameter_expr *pnode = (parameter_expr *) sp_calloc(1, sizeof(parameter_expr));
    expr *node = &pnode->base;
    init_expr(node, d1, d2, n_vars, forward, jacobian_init_impl, eval_jacobian_impl,
              is_affine, wsum_hess_init_impl, eval_wsum_hess_impl, NULL);

    // TODO we should assert that the values array has the correct size.
    pnode->param_id = param_id;
    node->set_needs_refresh_children = set_needs_refresh_children;
    node->stack = stack_parameter;

    if (values == NULL)
    {
        fprintf(stderr, "Parameter values should always be set, this is a bug and"
                        " should be reported\n");
        exit(1);
    }
    memcpy(node->value, values, node->size * sizeof(double));
    return node;
}
