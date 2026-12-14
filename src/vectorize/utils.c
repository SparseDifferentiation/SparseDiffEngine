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
#include "utils.h"
#include "atoms/affine.h"
#include "subexpr.h"

uint64_t hash_combine(uint64_t h, uint64_t x)
{
    x *= 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    h ^= x;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return h;
}

bool is_constant(const expr *node)
{
    return node->type == ATOM_PARAMETER &&
           ((const parameter_expr *) node)->param_id == PARAM_FIXED;
}

expr *as_shape(expr *z, int d1, int d2)
{
    return z->d1 == d1 && z->d2 == d2 ? z : new_reshape(z, d1, d2);
}

int n_child_slots(const expr *node)
{
    return node->type == ATOM_HSTACK ? ((const hstack_expr *) node)->n_args : 2;
}

expr **child_slot(expr *node, int i)
{
    if (node->type == ATOM_HSTACK)
    {
        return &((hstack_expr *) node)->args[i];
    }
    return i == 0 ? &node->left : &node->right;
}
