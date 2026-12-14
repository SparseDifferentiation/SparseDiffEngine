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
#ifndef VECTORIZE_UTILS_H
#define VECTORIZE_UTILS_H

#include "expr.h"
#include <stdbool.h>
#include <stdint.h>

/* h with x mixed in, to hash a sequence one element at a time. */
uint64_t hash_combine(uint64_t h, uint64_t x);

/* A parameter that cannot be updated. */
bool is_constant(const expr *node);

/* z if it has shape (d1, d2), else a reshape of z. */
expr *as_shape(expr *z, int d1, int d2);

/* Child slots of a node: the args of an hstack, else left and right. A slot
   can be NULL. */
int n_child_slots(const expr *node);
expr **child_slot(expr *node, int i);

#endif /* VECTORIZE_UTILS_H */
