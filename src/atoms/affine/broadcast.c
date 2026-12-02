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
#include "subexpr.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Broadcast expands an array to a larger shape by replicating along dimensions.
 * Supports three types:
 * 1. "row": (1, n) -> (m, n) - replicate rows
 * 2. "col": (m, 1) -> (m, n) - replicate columns
 * 3. "scalar": (1, 1) -> (m, n) - replicate in both dimensions
 */

static void forward(expr *node, const double *u)
{
    expr *x = node->left;
    broadcast_expr *bcast = (broadcast_expr *) node;

    expr_forward(x, u);

    if (bcast->type == BROADCAST_ROW)
    {
        /* (1, n) -> (m, n): replicate row m times */
        for (int j = 0; j < node->d2; j++)
        {
            for (int i = 0; i < node->d1; i++)
            {
                node->value[i + j * node->d1] = x->value[j];
            }
        }
    }
    else if (bcast->type == BROADCAST_COL)
    {
        /* (m, 1) -> (m, n): replicate column n times */
        for (int j = 0; j < node->d2; j++)
        {
            memcpy(node->value + j * node->d1, x->value, node->d1 * sizeof(double));
        }
    }
    else
    {
        /* (1, 1) -> (m, n): fill with scalar value */
        for (int k = 0; k < node->size; k++)
        {
            node->value[k] = x->value[0];
        }
    }
}

static void jacobian_init_impl(expr *node)
{
    expr *x = node->left;
    jacobian_init(x);

    /* Every output row (i, j) at column-major index i + j*d1 is a copy of one
       child row: j for ROW ((1, d2) child), i for COL ((d1, 1) child), 0 for
       SCALAR. A row gather with that map; the map is bound to node->jacobian
       and not kept. */
    broadcast_expr *bcast = (broadcast_expr *) node;
    int d1 = node->d1;
    int *map = (int *) sp_malloc(node->size * sizeof(int));
    for (int j = 0; j < node->d2; j++)
    {
        for (int i = 0; i < d1; i++)
        {
            int src = 0;
            if (bcast->type == BROADCAST_ROW) src = j;
            if (bcast->type == BROADCAST_COL) src = i;
            map[i + j * d1] = src;
        }
    }
    node->jacobian = x->jacobian->row_gather_alloc(x->jacobian, map, node->size);
    sp_free(map);
}

static void eval_jacobian_impl(expr *node)
{
    eval_jacobian(node->left);

    /* fill values into the preallocated output. */
    node->left->jacobian->row_gather_fill_values(node->left->jacobian,
                                                 node->jacobian);
}

static void wsum_hess_init_impl(expr *node)
{
    expr *x = node->left;
    wsum_hess_init(x);

    /* Same sparsity as child - weights get summed */
    node->wsum_hess = copy_sparsity_matrices_alloc(x->wsum_hess);

    /* allocate space for weight vector */
    node->work->dwork = sp_malloc(node->size * sizeof(double));
}

static void eval_wsum_hess_impl(expr *node, const double *w)
{
    broadcast_expr *bcast = (broadcast_expr *) node;
    expr *x = node->left;

    /* Zero out the work array first */
    memset(node->work->dwork, 0, x->size * sizeof(double));

    if (bcast->type == BROADCAST_ROW)
    {
        /* (1, n) -> (m, n): each input element has m weights to sum */
        for (int j = 0; j < node->d2; j++)
        {
            for (int i = 0; i < node->d1; i++)
            {
                node->work->dwork[j] += w[i + j * node->d1];
            }
        }
    }
    else if (bcast->type == BROADCAST_COL)
    {
        /* (m, 1) -> (m, n): each input element has n weights to sum */
        for (int j = 0; j < node->d2; j++)
        {
            for (int i = 0; i < node->d1; i++)
            {
                node->work->dwork[i] += w[i + j * node->d1];
            }
        }
    }
    else
    {
        /* (1, 1) -> (m, n): scalar has m*n weights to sum */
        node->work->dwork[0] = 0.0;
        for (int k = 0; k < node->size; k++)
        {
            node->work->dwork[0] += w[k];
        }
    }

    eval_wsum_hess(x, node->work->dwork);
    memcpy(node->wsum_hess->x, x->wsum_hess->x,
           node->wsum_hess->nnz * sizeof(double));
}

static bool is_affine(const expr *node)
{
    return node->left->is_affine(node->left);
}

bool expr_is_broadcast(const expr *node)
{
    return node->forward_impl == forward;
}

expr *new_broadcast(expr *child, int d1, int d2)
{
    // ---------------------------------------------------------------------------
    //                       determine broadcast type
    // ---------------------------------------------------------------------------
    broadcast_type type;

    if (child->d1 == 1 && child->d2 == d2)
    {
        type = BROADCAST_ROW;
    }
    else if (child->d1 == d1 && child->d2 == 1)
    {
        type = BROADCAST_COL;
    }
    else if (child->d1 == 1 && child->d2 == 1)
    {
        type = BROADCAST_SCALAR;
    }
    else
    {
        fprintf(stderr,
                "ERROR: inconsistency of broadcasting between SparseDifferentiation"
                " and CVXPY. \n");
        exit(1);
    }

    broadcast_expr *bcast = (broadcast_expr *) sp_calloc(1, sizeof(broadcast_expr));
    expr *node = (expr *) bcast;

    // --------------------------------------------------------------------------
    //                  initialize the rest of the expression
    // --------------------------------------------------------------------------
    init_expr(node, d1, d2, child->n_vars, forward, jacobian_init_impl,
              eval_jacobian_impl, is_affine, wsum_hess_init_impl,
              eval_wsum_hess_impl, NULL);
    node->type = ATOM_BROADCAST;
    node->left = child;
    expr_retain(child);
    bcast->type = type;

    return node;
}
