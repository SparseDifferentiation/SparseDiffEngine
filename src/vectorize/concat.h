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
#ifndef VECTORIZE_CONCAT_H
#define VECTORIZE_CONCAT_H

#include "expr.h"

/* Builds concatenations of nodes and remembers them, so that each is built
   once. Opaque: only concat.c looks inside. */
typedef struct Concatenator Concatenator;

Concatenator *new_concatenator(void);

/* Releases the concatenations it built. */
void free_concatenator(Concatenator *c);

/* A node whose flat (column-major) value is the concatenation of k nodes of
   equal shape: by a rule if one applies, else an hstack of the nodes. The same
   k nodes give the same node again. The result is owned by the concatenator,
   and the k nodes must outlive it. */
expr *concat_nodes(Concatenator *c, expr **nodes, int k);

/* Same, but by a rule only: NULL if no rule applies. Not remembered, and the
   result may be floating. Implemented in rules.c. */
expr *concat_nodes_by_rule(Concatenator *c, expr **nodes, int k);

#endif /* VECTORIZE_CONCAT_H */
