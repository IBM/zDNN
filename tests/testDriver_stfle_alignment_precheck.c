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

static bool saved_precheck_enabled;

void setUp(void) { saved_precheck_enabled = precheck_enabled; }

void tearDown(void) { precheck_enabled = saved_precheck_enabled; }

/*********************************************************************
 * Detection must give the same answer with precheck on as with precheck off.
 * *******************************************************************/
void stfle_alignment_precheck_matches_baseline() {
  precheck_enabled = false;
  bool baseline = zdnn_is_nnpa_installed();

  precheck_enabled = true;
  TEST_ASSERT_EQUAL_MESSAGE(baseline, zdnn_is_nnpa_installed(),
                            "STFLE result changed with precheck enabled");
}

/// Repeated calls with precheck enabled must be stable.
void stfle_alignment_precheck_repeatable() {
  precheck_enabled = true;
  bool first = zdnn_is_nnpa_installed();
  for (int i = 0; i < 100; i++) {
    TEST_ASSERT_EQUAL_MESSAGE(first, zdnn_is_nnpa_installed(),
                              "STFLE result changed between calls");
  }
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(stfle_alignment_precheck_matches_baseline);
  RUN_TEST(stfle_alignment_precheck_repeatable);
  return UNITY_END();
}
