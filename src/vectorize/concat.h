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

/* Builds the node that replaces k nodes, and remembers what it built. Defined
   in concat.c. */
typedef struct Concatenator Concatenator;

Concatenator *new_concatenator(void);

/* Releases the nodes it built. */
void free_concatenator(Concatenator *concatenator);

/* Returns one node whose values are the values of the k nodes, one after the
   other. Its shape is not defined (see as_shape in utils.h). For cos(a),
   cos(b) and cos(c) it is cos(hstack(a, b, c)). If no rule fits the nodes, it
   is an hstack of them. Nodes of different atoms or shapes fit no rule.
   Asking again for the same k nodes in the same order returns the same node.
   The same nodes means the same pointers, not expressions that look alike: two
   roots that share no nodes before the pass share none after it. The
   concatenator holds a reference to the result, and the k nodes must outlive
   it. */
expr *concat_nodes(Concatenator *concatenator, expr **nodes, int k);

/* Same, but returns NULL if no rule fits the nodes. Uses the concatenator for
   the children of the nodes. The result itself is not remembered or owned by
   the concatenator: the caller retains it to keep it. Defined in rules.c. */
expr *try_concat_nodes(Concatenator *concatenator, expr **nodes, int k);

#endif /* VECTORIZE_CONCAT_H */
