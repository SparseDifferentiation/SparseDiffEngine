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
#ifndef VECTORIZE_H
#define VECTORIZE_H

#include "expr.h"

/* Match two complete loops over a single variable vector, in index order:
       total += f(x[i])       -> sum(f(x))
       constraints[i]=f(x[i]) -> one constraint f(x), in the same row order
   f is identity, cos or exp. The accumulator may start at a fixed scalar
   zero. Partial ranges, mixed rows and nested expressions are left alone.
   Run before derivative initialization; a sum may differ by rounding. */
#define VECTORIZE_MIN_GROUP 2

/* The first n_separate roots are independent reductions. The remaining roots
   are one constraint list, batched only if the entire list matches. Returns
   the output count. Input references remain the caller's; each output has
   its own reference. The input graph is not rewired. */
int vectorize_exprs(expr **roots, int n_roots, int n_separate);

/* Try one reduction. The caller retains its input and owns the returned reference.
 */
expr *vectorize_expr(expr *root);

#endif /* VECTORIZE_H */
