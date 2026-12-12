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
#include "atoms/elementwise_full_dom.h"
#include <math.h>

/* ----------------------- sin ----------------------- */
static void sin_forward(expr *node, const double *u)
{
    expr_forward(node->left, u);
    for (int i = 0; i < node->size; i++)
    {
        node->value[i] = sin(node->left->value[i]);
    }
}

static void sin_local_jacobian(expr *node, double *vals)
{
    double *x = node->left->value;
    for (int j = 0; j < node->size; j++)
    {
        vals[j] = cos(x[j]);
    }
}

static void sin_local_wsum_hess(expr *node, double *out, const double *w)
{
    for (int j = 0; j < node->size; j++)
    {
        out[j] = -w[j] * node->value[j];
    }
}

expr *new_sin(expr *child)
{
    expr *node = new_elementwise(child);
    node->type = ATOM_SIN;
    node->forward_impl = sin_forward;
    node->local_jacobian = sin_local_jacobian;
    node->local_wsum_hess = sin_local_wsum_hess;
    return node;
}

/* ----------------------- cos ----------------------- */
static void cos_forward(expr *node, const double *u)
{
    expr_forward(node->left, u);
    for (int i = 0; i < node->size; i++)
    {
        node->value[i] = cos(node->left->value[i]);
    }
}

static void cos_local_jacobian(expr *node, double *vals)
{
    double *x = node->left->value;
    for (int j = 0; j < node->size; j++)
    {
        vals[j] = -sin(x[j]);
    }
}

static void cos_local_wsum_hess(expr *node, double *out, const double *w)
{
    for (int j = 0; j < node->size; j++)
    {
        out[j] = -w[j] * node->value[j];
    }
}

expr *new_cos(expr *child)
{
    expr *node = new_elementwise(child);
    node->type = ATOM_COS;
    node->forward_impl = cos_forward;
    node->local_jacobian = cos_local_jacobian;
    node->local_wsum_hess = cos_local_wsum_hess;
    return node;
}

/* ----------------------- atan ----------------------- */
static void atan_forward(expr *node, const double *u)
{
    expr_forward(node->left, u);
    for (int i = 0; i < node->size; i++)
    {
        node->value[i] = atan(node->left->value[i]);
    }
}

static void atan_local_jacobian(expr *node, double *vals)
{
    double *x = node->left->value;
    for (int j = 0; j < node->size; j++)
    {
        vals[j] = 1.0 / (1.0 + x[j] * x[j]);
    }
}

static void atan_local_wsum_hess(expr *node, double *out, const double *w)
{
    double *x = node->left->value;
    for (int j = 0; j < node->size; j++)
    {
        double c = 1.0 + x[j] * x[j];
        out[j] = w[j] * (-2.0 * x[j]) / (c * c);
    }
}

expr *new_atan(expr *child)
{
    expr *node = new_elementwise(child);
    node->type = ATOM_ATAN;
    node->forward_impl = atan_forward;
    node->local_jacobian = atan_local_jacobian;
    node->local_wsum_hess = atan_local_wsum_hess;
    return node;
}
