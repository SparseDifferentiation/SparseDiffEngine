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
#include "sparsediff_linalg/cblas_wrapper.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include "subexpr.h"
#include "vectorize.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Scalar multiplication: y = a * child where a comes from param_source */

static void forward(expr *node, const double *u)
{
    expr *child = node->left;
    scalar_mult_expr *snode = (scalar_mult_expr *) node;

    /* call forward for param_source expr tree (this extra logic is needed
       in case the parameter is a broadcast or promote node which needs to refresh
       its values) */
    if (snode->base.needs_parameter_refresh)
    {
        expr_forward(snode->param_source, NULL);
        snode->base.needs_parameter_refresh = false;
    }

    double a = snode->param_source->value[0];

    /* child's forward pass */
    expr_forward(child, u);

    /* local forward pass: multiply each element by scalar a */
    for (int i = 0; i < node->size; i++)
    {
        node->value[i] = a * child->value[i];
    }
}

static void jacobian_init_impl(expr *node)
{
    expr *x = node->left;

    /* initialize child jacobian */
    jacobian_init(x);

    /* same sparsity as child */
    node->jacobian = copy_sparsity_matrices_alloc(x->jacobian);
}

static void eval_jacobian_impl(expr *node)
{
    expr *child = node->left;
    double a = ((scalar_mult_expr *) node)->param_source->value[0];

    /* evaluate child */
    eval_jacobian(child);

    /* scale child's jacobian */
    for (int j = 0; j < child->jacobian->nnz; j++)
    {
        node->jacobian->x[j] = a * child->jacobian->x[j];
    }
}

static void wsum_hess_init_impl(expr *node)
{
    expr *x = node->left;

    /* initialize child's weighted Hessian */
    wsum_hess_init(x);

    /* weights passed to the child */
    node->work->dwork = (double *) sp_malloc(node->size * sizeof(double));

    /* same sparsity as child */
    node->wsum_hess = copy_sparsity_matrices_alloc(x->wsum_hess);
}

static void eval_wsum_hess_impl(expr *node, const double *w)
{
    expr *x = node->left;
    double a = ((scalar_mult_expr *) node)->param_source->value[0];

    memcpy(node->work->dwork, w, node->size * sizeof(double));
    cblas_dscal(node->size, a, node->work->dwork, 1);
    eval_wsum_hess(x, node->work->dwork);
    memcpy(node->wsum_hess->x, x->wsum_hess->x,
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
    return expr_set_needs_refresh(((scalar_mult_expr *) node)->param_source);
}

static void free_type_data(expr *node)
{
    scalar_mult_expr *snode = (scalar_mult_expr *) node;
    if (snode->param_source != NULL)
    {
        free_expr(snode->param_source);
        snode->param_source = NULL;
    }
}

/* stack of k scalar mults by constants: one vector mult by the constant
   vector that repeats each scalar over its block */
static expr *stack_scalar_mult(expr **nodes, int k)
{
    for (int j = 0; j < k; j++)
    {
        expr *a = ((scalar_mult_expr *) nodes[j])->param_source;
        if (!expr_is_fixed_parameter(a)) return NULL;
    }
    expr *z = vectorize_zip_children(nodes, k, false);
    int size = nodes[0]->size;
    double *coef = (double *) sp_malloc(z->size * sizeof(double));
    for (int j = 0; j < k; j++)
    {
        double a = ((scalar_mult_expr *) nodes[j])->param_source->value[0];
        for (int i = 0; i < size; i++) coef[j * size + i] = a;
    }
    expr *a = new_parameter(z->d1, z->d2, PARAM_FIXED, z->n_vars, coef);
    sp_free(coef);
    return new_vector_mult(a, z);
}

expr *new_scalar_mult(expr *param_node, expr *child)
{
    scalar_mult_expr *mult_node =
        (scalar_mult_expr *) sp_calloc(1, sizeof(scalar_mult_expr));
    expr *node = &mult_node->base;

    init_expr(node, child->d1, child->d2, child->n_vars, forward, jacobian_init_impl,
              eval_jacobian_impl, is_affine, wsum_hess_init_impl,
              eval_wsum_hess_impl, free_type_data);
    node->left = child;
    expr_retain(child);

    mult_node->param_source = param_node;
    expr_retain(param_node);

    /* special case for handling broadcasting of constants correctly */
    mult_node->base.needs_parameter_refresh = true;
    mult_node->base.set_needs_refresh_children = set_needs_refresh_param_source;
    node->stack = stack_scalar_mult;

    return node;
}
