// SPDX-License-Identifier: Apache-2.0
/*
 * Copyright IBM Corp. 2026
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

#include "testsupport.h"

#include <stdbool.h>

/// Repeated calls to zdnn_is_nnpa_installed() must be stable.
void stfle_alignment_repeatable() {
  bool first = zdnn_is_nnpa_installed();
  for (int i = 0; i < 100; i++) {
    TEST_ASSERT_EQUAL_MESSAGE(first, zdnn_is_nnpa_installed(),
                              "STFLE result changed between calls");
  }
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(stfle_alignment_repeatable);
  return UNITY_END();
}
