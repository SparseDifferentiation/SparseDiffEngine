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
#include <stdlib.h>
#include <string.h>

static void forward(expr *node, const double *u)
{
    memcpy(node->value, u + node->var_id, node->d1 * node->d2 * sizeof(double));
}

static void jacobian_init_impl(expr *node)
{
    CSR_matrix *jac = new_CSR_matrix(node->size, node->n_vars, node->size);
    for (int j = 0; j < node->size; j++)
    {
        jac->p[j] = j;
        jac->i[j] = j + node->var_id;
        jac->x[j] = 1.0;
    }
    jac->p[node->size] = node->size;
    node->jacobian = new_sparse_matrix(jac);
}

static void eval_jacobian_impl(expr *node)
{
    /* Variable jacobian never changes - nothing to evaluate */
    (void) node;
}

static void wsum_hess_init_impl(expr *node)
{
    /* Variables have zero Hessian */
    node->wsum_hess = new_sparse_matrix_alloc(node->n_vars, node->n_vars, 0);
}

static void wsum_hess_eval(expr *node, const double *w)
{
    /* Variables have zero Hessian */
    (void) node;
    (void) w;
}

static bool is_affine(const expr *node)
{
    (void) node;
    return true;
}

expr *new_variable(int d1, int d2, int var_id, int n_vars)
{
    expr *node = (expr *) sp_calloc(1, sizeof(expr));
    init_expr(node, d1, d2, n_vars, forward, jacobian_init_impl, eval_jacobian_impl,
              is_affine, wsum_hess_init_impl, wsum_hess_eval, NULL);
    node->type = ATOM_VARIABLE;
    node->var_id = var_id;

    return node;
}
