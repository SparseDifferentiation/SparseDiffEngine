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
#include "sparsediff_linalg/matmul.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include "subexpr.h"
#include "vectorize.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Vector elementwise multiplication: y = a \circ child
 * where a comes from param_source */

static void forward(expr *node, const double *u)
{
    expr *child = node->left;
    vector_mult_expr *vnode = (vector_mult_expr *) node;

    /* call forward for param_source expr tree (this extra logic is needed
       in case the parameter is a broadcast or promote node which needs to refresh
       its values) */
    if (vnode->base.needs_parameter_refresh)
    {
        vnode->param_source->forward(vnode->param_source, NULL);
        vnode->base.needs_parameter_refresh = false;
    }

    const double *a = vnode->param_source->value;

    /* child's forward pass */
    child->forward(child, u);

    /* local forward pass: elementwise multiply by a */
    for (int i = 0; i < node->size; i++)
    {
        node->value[i] = a[i] * child->value[i];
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
    expr *x = node->left;
    const double *a = ((vector_mult_expr *) node)->param_source->value;

    /* evaluate jacobian of child */
    eval_jacobian(x);

    /* row-wise scale child's jacobian: diag(a) @ Jx */
    DA_matrices_fill_values(a, x->jacobian, node->jacobian);
}

static void wsum_hess_init_impl(expr *node)
{
    expr *x = node->left;

    /* initialize child's weighted Hessian */
    wsum_hess_init(x);

    /* same sparsity as child */
    node->wsum_hess = copy_sparsity_matrices_alloc(x->wsum_hess);

    /* workspace for storing scaled weights */
    node->work->dwork = (double *) sp_malloc(node->size * sizeof(double));
}

static void eval_wsum_hess_impl(expr *node, const double *w)
{
    expr *x = node->left;
    const double *a = ((vector_mult_expr *) node)->param_source->value;

    /* scale weights w by a */
    for (int i = 0; i < node->size; i++)
    {
        node->work->dwork[i] = a[i] * w[i];
    }

    eval_wsum_hess(x, node->work->dwork);

    /* copy values from child to this node */
    memcpy(node->wsum_hess->x, x->wsum_hess->x,
           node->wsum_hess->nnz * sizeof(double));
}

/* param_source lives outside left/right, so the refresh walk reaches it
   here -- and reports whether it actually holds an updatable parameter. */
static bool set_needs_refresh_param_source(expr *node)
{
    return expr_set_needs_refresh(((vector_mult_expr *) node)->param_source);
}

static void free_type_data(expr *node)
{
    vector_mult_expr *vnode = (vector_mult_expr *) node;
    if (vnode->param_source != NULL)
    {
        free_expr(vnode->param_source);
        vnode->param_source = NULL;
    }
}

static bool is_affine(const expr *node)
{
    return node->left->is_affine(node->left);
}

/* stack of k vector mults by constants: one vector mult by the concatenated
   constant vector */
static expr *stack_vector_mult(expr **nodes, int k)
{
    for (int j = 0; j < k; j++)
    {
        expr *a = ((vector_mult_expr *) nodes[j])->param_source;
        if (!expr_is_fixed_parameter(a)) return NULL;
    }
    expr *z = vectorize_zip_children(nodes, k, false);
    int size = nodes[0]->size;
    double *coef = (double *) sp_malloc(z->size * sizeof(double));
    for (int j = 0; j < k; j++)
    {
        const double *a = ((vector_mult_expr *) nodes[j])->param_source->value;
        memcpy(coef + j * size, a, size * sizeof(double));
    }
    expr *a = new_parameter(z->d1, z->d2, PARAM_FIXED, z->n_vars, coef);
    sp_free(coef);
    return new_vector_mult(a, z);
}

expr *new_vector_mult(expr *param_node, expr *child)
{
    vector_mult_expr *vnode =
        (vector_mult_expr *) sp_calloc(1, sizeof(vector_mult_expr));
    expr *node = &vnode->base;

    init_expr(node, child->d1, child->d2, child->n_vars, forward, jacobian_init_impl,
              eval_jacobian_impl, is_affine, wsum_hess_init_impl,
              eval_wsum_hess_impl, free_type_data);
    node->left = child;
    expr_retain(child);

    vnode->param_source = param_node;
    expr_retain(param_node);

    /* special case for handling broadcasting of constants correctly */
    vnode->base.needs_parameter_refresh = true;
    vnode->base.set_needs_refresh_children = set_needs_refresh_param_source;
    node->stack = stack_vector_mult;

    return node;
}
