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

#include <stddef.h>
#include <stdio.h>
#include <string.h>

/*********************************************************************
 * Regression test for ZDNN_STATUS_CATEGORY_BITMASK
 *
 * This test verifies that the ZDNN_STATUS_CATEGORY_BITMASK correctly
 * identifies status categories (warning, parameter error, data error,
 * hardware error) and that consumers can distinguish between them
 * using the mask-then-compare pattern.
 *
 * Status categories overlap in their bit patterns, so direct
 * comparison without masking will not work correctly.
 *********************************************************************/

void setUp(void) {}

void tearDown(void) {}

/**
 * Test that ZDNN_OK is correctly identified (no category bits set)
 */
void test_status_ok_has_no_category() {
  zdnn_status status = ZDNN_OK;
  uint32_t category = status & ZDNN_STATUS_CATEGORY_BITMASK;
  
  TEST_ASSERT_EQUAL_HEX32_MESSAGE(0x00000000, category,
                                  "ZDNN_OK should have no category bits set");
}

/**
 * Test that warning statuses are correctly identified
 */
void test_warning_status_masking() {
  zdnn_status status = ZDNN_ELEMENT_RANGE_VIOLATION;
  
  // Verify the status has the warning category
  TEST_ASSERT_EQUAL_HEX32_MESSAGE(
      ZDNN_WARNING, status & ZDNN_STATUS_CATEGORY_BITMASK,
      "ZDNN_ELEMENT_RANGE_VIOLATION should match ZDNN_WARNING category");
  
  // Verify it does NOT match other categories
  TEST_ASSERT_NOT_EQUAL_MESSAGE(
      ZDNN_PARAMETER_ERROR, status & ZDNN_STATUS_CATEGORY_BITMASK,
      "Warning status should not match PARAMETER_ERROR category");
  
  TEST_ASSERT_NOT_EQUAL_MESSAGE(
      ZDNN_DATA_ERROR, status & ZDNN_STATUS_CATEGORY_BITMASK,
      "Warning status should not match DATA_ERROR category");
  
  TEST_ASSERT_NOT_EQUAL_MESSAGE(
      ZDNN_HW_ERROR, status & ZDNN_STATUS_CATEGORY_BITMASK,
      "Warning status should not match HW_ERROR category");
}

/**
 * Test that parameter error statuses are correctly identified
 */
void test_parameter_error_status_masking() {
  zdnn_status statuses[] = {
      ZDNN_INVALID_SHAPE,
      ZDNN_INVALID_LAYOUT,
      ZDNN_INVALID_TYPE,
      ZDNN_INVALID_FORMAT,
      ZDNN_INVALID_DIRECTION,
      ZDNN_INVALID_CONCAT_INFO,
      ZDNN_INVALID_STRIDE_PADDING,
      ZDNN_INVALID_STRIDES,
      ZDNN_MISALIGNED_PARMBLOCK,
      ZDNN_INVALID_CLIPPING_VALUE,
      ZDNN_INVALID_ADJUSTMENT_FACTOR,
      ZDNN_INVALID_EPSILON,
      ZDNN_INVALID_TRANSFORM_TYPE,
      ZDNN_INVALID_BETA,
      ZDNN_INVALID_GAMMA,
      ZDNN_INVALID_BESSEL_CORRECTION,
      ZDNN_INVALID_SCALE,
      ZDNN_INVALID_OFFSET
  };
  
  for (size_t i = 0; i < sizeof(statuses) / sizeof(statuses[0]); i++) {
    zdnn_status status = statuses[i];
    
    // Verify the status has the parameter error category
    TEST_ASSERT_EQUAL_HEX32_MESSAGE(
        ZDNN_PARAMETER_ERROR, status & ZDNN_STATUS_CATEGORY_BITMASK,
        "Parameter error status should match PARAMETER_ERROR category");
    
    // Verify it does NOT match other categories
    TEST_ASSERT_NOT_EQUAL_MESSAGE(
        ZDNN_WARNING, status & ZDNN_STATUS_CATEGORY_BITMASK,
        "Parameter error status should not match WARNING category");
    
    TEST_ASSERT_NOT_EQUAL_MESSAGE(
        ZDNN_DATA_ERROR, status & ZDNN_STATUS_CATEGORY_BITMASK,
        "Parameter error status should not match DATA_ERROR category");
    
    TEST_ASSERT_NOT_EQUAL_MESSAGE(
        ZDNN_HW_ERROR, status & ZDNN_STATUS_CATEGORY_BITMASK,
        "Parameter error status should not match HW_ERROR category");
  }
}

/**
 * Test that data error statuses are correctly identified
 */
void test_data_error_status_masking() {
  zdnn_status statuses[] = {
      ZDNN_ALLOCATION_FAILURE,
      ZDNN_INVALID_BUFFER,
      ZDNN_CONVERT_FAILURE,
      ZDNN_INVALID_STATE,
      ZDNN_UNSUPPORTED_AIU_EXCEPTION
  };
  
  for (size_t i = 0; i < sizeof(statuses) / sizeof(statuses[0]); i++) {
    zdnn_status status = statuses[i];
    
    // Verify the status has the data error category
    TEST_ASSERT_EQUAL_HEX32_MESSAGE(
        ZDNN_DATA_ERROR, status & ZDNN_STATUS_CATEGORY_BITMASK,
        "Data error status should match DATA_ERROR category");
    
    // Verify it does NOT match other categories
    TEST_ASSERT_NOT_EQUAL_MESSAGE(
        ZDNN_WARNING, status & ZDNN_STATUS_CATEGORY_BITMASK,
        "Data error status should not match WARNING category");
    
    TEST_ASSERT_NOT_EQUAL_MESSAGE(
        ZDNN_PARAMETER_ERROR, status & ZDNN_STATUS_CATEGORY_BITMASK,
        "Data error status should not match PARAMETER_ERROR category");
    
    TEST_ASSERT_NOT_EQUAL_MESSAGE(
        ZDNN_HW_ERROR, status & ZDNN_STATUS_CATEGORY_BITMASK,
        "Data error status should not match HW_ERROR category");
  }
}

/**
 * Test that hardware error statuses are correctly identified
 */
void test_hardware_error_status_masking() {
  zdnn_status statuses[] = {
      ZDNN_UNSUPPORTED_PARMBLOCK,
      ZDNN_UNAVAILABLE_FUNCTION,
      ZDNN_UNSUPPORTED_FORMAT,
      ZDNN_UNSUPPORTED_TYPE,
      ZDNN_EXCEEDS_MDIS,
      ZDNN_EXCEEDS_MTS,
      ZDNN_MISALIGNED_TENSOR,
      ZDNN_MISALIGNED_SAVEAREA,
      ZDNN_FUNC_RC_F000,
      ZDNN_FUNC_RC_F001,
      ZDNN_FUNC_RC_F002,
      ZDNN_FUNC_RC_F003,
      ZDNN_FUNC_RC_F004,
      ZDNN_FUNC_RC_F005,
      ZDNN_FUNC_RC_F006,
      ZDNN_FUNC_RC_F007,
      ZDNN_FUNC_RC_F008,
      ZDNN_FUNC_RC_F009
  };
  
  for (size_t i = 0; i < sizeof(statuses) / sizeof(statuses[0]); i++) {
    zdnn_status status = statuses[i];
    
    // Verify the status has the hardware error category
    TEST_ASSERT_EQUAL_HEX32_MESSAGE(
        ZDNN_HW_ERROR, status & ZDNN_STATUS_CATEGORY_BITMASK,
        "Hardware error status should match HW_ERROR category");
    
    // Verify it does NOT match other categories
    TEST_ASSERT_NOT_EQUAL_MESSAGE(
        ZDNN_WARNING, status & ZDNN_STATUS_CATEGORY_BITMASK,
        "Hardware error status should not match WARNING category");
    
    TEST_ASSERT_NOT_EQUAL_MESSAGE(
        ZDNN_PARAMETER_ERROR, status & ZDNN_STATUS_CATEGORY_BITMASK,
        "Hardware error status should not match PARAMETER_ERROR category");
    
    TEST_ASSERT_NOT_EQUAL_MESSAGE(
        ZDNN_DATA_ERROR, status & ZDNN_STATUS_CATEGORY_BITMASK,
        "Hardware error status should not match DATA_ERROR category");
  }
}

/**
 * Test that all four status categories can be distinguished from each other
 */
void test_categories_are_distinguishable() {
  // Get one status from each category
  zdnn_status warning = ZDNN_ELEMENT_RANGE_VIOLATION;
  zdnn_status param_error = ZDNN_INVALID_SHAPE;
  zdnn_status data_error = ZDNN_ALLOCATION_FAILURE;
  zdnn_status hw_error = ZDNN_UNSUPPORTED_PARMBLOCK;
  
  // Extract categories
  uint32_t warning_cat = warning & ZDNN_STATUS_CATEGORY_BITMASK;
  uint32_t param_cat = param_error & ZDNN_STATUS_CATEGORY_BITMASK;
  uint32_t data_cat = data_error & ZDNN_STATUS_CATEGORY_BITMASK;
  uint32_t hw_cat = hw_error & ZDNN_STATUS_CATEGORY_BITMASK;
  
  // Verify all categories are different from each other
  TEST_ASSERT_NOT_EQUAL_MESSAGE(warning_cat, param_cat,
                                "WARNING and PARAMETER_ERROR categories should differ");
  TEST_ASSERT_NOT_EQUAL_MESSAGE(warning_cat, data_cat,
                                "WARNING and DATA_ERROR categories should differ");
  TEST_ASSERT_NOT_EQUAL_MESSAGE(warning_cat, hw_cat,
                                "WARNING and HW_ERROR categories should differ");
  TEST_ASSERT_NOT_EQUAL_MESSAGE(param_cat, data_cat,
                                "PARAMETER_ERROR and DATA_ERROR categories should differ");
  TEST_ASSERT_NOT_EQUAL_MESSAGE(param_cat, hw_cat,
                                "PARAMETER_ERROR and HW_ERROR categories should differ");
  TEST_ASSERT_NOT_EQUAL_MESSAGE(data_cat, hw_cat,
                                "DATA_ERROR and HW_ERROR categories should differ");
  
  // Verify they match their expected category constants
  TEST_ASSERT_EQUAL_HEX32(ZDNN_WARNING, warning_cat);
  TEST_ASSERT_EQUAL_HEX32(ZDNN_PARAMETER_ERROR, param_cat);
  TEST_ASSERT_EQUAL_HEX32(ZDNN_DATA_ERROR, data_cat);
  TEST_ASSERT_EQUAL_HEX32(ZDNN_HW_ERROR, hw_cat);
}

/**
 * Test the mask-then-compare pattern for determining if a status is a warning
 */
void test_is_warning_pattern() {
  // Test with a warning status
  zdnn_status warning = ZDNN_ELEMENT_RANGE_VIOLATION;
  bool is_warning = ((warning & ZDNN_STATUS_CATEGORY_BITMASK) == ZDNN_WARNING);
  TEST_ASSERT_TRUE_MESSAGE(is_warning, "Should identify warning status correctly");
  
  // Test with non-warning statuses
  zdnn_status param_error = ZDNN_INVALID_SHAPE;
  is_warning = ((param_error & ZDNN_STATUS_CATEGORY_BITMASK) == ZDNN_WARNING);
  TEST_ASSERT_FALSE_MESSAGE(is_warning, "Should not identify parameter error as warning");
  
  zdnn_status data_error = ZDNN_ALLOCATION_FAILURE;
  is_warning = ((data_error & ZDNN_STATUS_CATEGORY_BITMASK) == ZDNN_WARNING);
  TEST_ASSERT_FALSE_MESSAGE(is_warning, "Should not identify data error as warning");
  
  zdnn_status hw_error = ZDNN_UNSUPPORTED_PARMBLOCK;
  is_warning = ((hw_error & ZDNN_STATUS_CATEGORY_BITMASK) == ZDNN_WARNING);
  TEST_ASSERT_FALSE_MESSAGE(is_warning, "Should not identify hardware error as warning");
  
  zdnn_status ok = ZDNN_OK;
  is_warning = ((ok & ZDNN_STATUS_CATEGORY_BITMASK) == ZDNN_WARNING);
  TEST_ASSERT_FALSE_MESSAGE(is_warning, "Should not identify ZDNN_OK as warning");
}

/**
 * Test that direct comparison without masking does NOT work correctly
 * This demonstrates why the mask is necessary
 */
void test_direct_comparison_fails() {
  // This test demonstrates the WRONG way to check status categories
  zdnn_status warning = ZDNN_ELEMENT_RANGE_VIOLATION;
  
  // Direct comparison will fail because the lower bits differ
  bool wrong_check = (warning == ZDNN_WARNING);
  TEST_ASSERT_FALSE_MESSAGE(
      wrong_check,
      "Direct comparison without masking should fail (demonstrates why mask is needed)");
  
  // Correct comparison with mask succeeds
  bool correct_check = ((warning & ZDNN_STATUS_CATEGORY_BITMASK) == ZDNN_WARNING);
  TEST_ASSERT_TRUE_MESSAGE(
      correct_check,
      "Comparison with mask should succeed");
}

int main() {
  UNITY_BEGIN();
  
  RUN_TEST(test_status_ok_has_no_category);
  RUN_TEST(test_warning_status_masking);
  RUN_TEST(test_parameter_error_status_masking);
  RUN_TEST(test_data_error_status_masking);
  RUN_TEST(test_hardware_error_status_masking);
  RUN_TEST(test_categories_are_distinguishable);
  RUN_TEST(test_is_warning_pattern);
  RUN_TEST(test_direct_comparison_fails);
  
  return UNITY_END();
}
