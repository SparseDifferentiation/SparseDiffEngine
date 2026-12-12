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
#include "atoms/elementwise_restricted_dom.h"
#include <math.h>

static void forward(expr *node, const double *u)
{
    expr_forward(node->left, u);
    for (int i = 0; i < node->size; i++)
    {
        node->value[i] = tan(node->left->value[i]);
    }
}

static void local_jacobian(expr *node, double *vals)
{
    double *x = node->left->value;
    for (int j = 0; j < node->size; j++)
    {
        double c = cos(x[j]);
        vals[j] = 1.0 / (c * c);
    }
}

static void local_wsum_hess(expr *node, double *out, const double *w)
{
    double *x = node->left->value;
    for (int j = 0; j < node->size; j++)
    {
        double c = cos(x[j]);
        out[j] = 2.0 * w[j] * node->value[j] / (c * c);
    }
}

expr *new_tan(expr *child)
{
    expr *node = new_elementwise(child);
    if (!node) return NULL;
    node->type = ATOM_TAN;
    node->forward_impl = forward;
    node->local_jacobian = local_jacobian;
    node->local_wsum_hess = local_wsum_hess;
    return node;
}
