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

#include <string.h>

/*
 * Conformance tests verifying that is_operation_available() / query_nnpa_op()
 * accurately reflect NNPA function and parameter-block capability bits across
 * all mapped zDNN operation APIs (issue #53).
 */

static nnpa_qaf_parameter_block saved_query_result;

void setUp(void) { saved_query_result = nnpa_query_result; }

void tearDown(void) { nnpa_query_result = saved_query_result; }

static void set_bit_in_word(uint64_t *word, uint8_t bit_in_word, bool enabled) {
  uint64_t mask = (uint64_t)1 << ((BIT_SIZEOF(uint64_t) - 1) - bit_in_word);
  if (enabled) {
    *word |= mask;
  } else {
    *word &= ~mask;
  }
}

static void set_function_bit(nnpa_function_code func, bool enabled) {
  uint16_t bit_pos = (uint16_t)func;
  if (bit_pos < 64) {
    set_bit_in_word(&nnpa_query_result.installed_functions_vector.bits_0to63,
                    (uint8_t)bit_pos, enabled);
  } else if (bit_pos < 128) {
    set_bit_in_word(&nnpa_query_result.installed_functions_vector.bits_64to127,
                    (uint8_t)(bit_pos - 64), enabled);
  } else if (bit_pos < 192) {
    set_bit_in_word(&nnpa_query_result.installed_functions_vector.bits_128to191,
                    (uint8_t)(bit_pos - 128), enabled);
  } else if (bit_pos < 256) {
    set_bit_in_word(&nnpa_query_result.installed_functions_vector.bits_192to255,
                    (uint8_t)(bit_pos - 192), enabled);
  }
}

static void set_parmblk_fmt_bit(nnpa_parmblk_format fmt, bool enabled) {
  uint8_t bit_pos = (uint8_t)fmt;
  if (bit_pos < 64) {
    set_bit_in_word(
        &nnpa_query_result.installed_parameter_block_formats.bits_0to63,
        bit_pos, enabled);
  } else if (bit_pos < 128) {
    set_bit_in_word(
        &nnpa_query_result.installed_parameter_block_formats.bits_64to127,
        (uint8_t)(bit_pos - 64), enabled);
  }
}

static void clear_query_capabilities(void) {
  memset(&nnpa_query_result, 0, sizeof(nnpa_query_result));
}

typedef struct single_op_mapping {
  zdnn_operation_apis api;
  nnpa_function_code func;
  nnpa_parmblk_format fmt;
  const char *name;
} single_op_mapping;

static const single_op_mapping SINGLE_OP_MAPPINGS[] = {
    {ZDNN_ADD, NNPA_ADD, NNPA_PARMBLKFORMAT_0, "ZDNN_ADD"},
    {ZDNN_SUB, NNPA_SUB, NNPA_PARMBLKFORMAT_0, "ZDNN_SUB"},
    {ZDNN_MUL, NNPA_MUL, NNPA_PARMBLKFORMAT_0, "ZDNN_MUL"},
    {ZDNN_DIV, NNPA_DIV, NNPA_PARMBLKFORMAT_0, "ZDNN_DIV"},
    {ZDNN_MIN, NNPA_MIN, NNPA_PARMBLKFORMAT_0, "ZDNN_MIN"},
    {ZDNN_MAX, NNPA_MAX, NNPA_PARMBLKFORMAT_0, "ZDNN_MAX"},
    {ZDNN_LOG, NNPA_LOG, NNPA_PARMBLKFORMAT_0, "ZDNN_LOG"},
    {ZDNN_EXP, NNPA_EXP, NNPA_PARMBLKFORMAT_0, "ZDNN_EXP"},
    {ZDNN_TANH, NNPA_TANH, NNPA_PARMBLKFORMAT_0, "ZDNN_TANH"},
    {ZDNN_BATCHNORM, NNPA_BATCHNORMALIZATION, NNPA_PARMBLKFORMAT_0,
     "ZDNN_BATCHNORM"},
    {ZDNN_SIGMOID, NNPA_SIGMOID, NNPA_PARMBLKFORMAT_0, "ZDNN_SIGMOID"},
    {ZDNN_MEANREDUCE2D, NNPA_AVGPOOL2D, NNPA_PARMBLKFORMAT_0,
     "ZDNN_MEANREDUCE2D"},
    {ZDNN_AVGPOOL2D, NNPA_AVGPOOL2D, NNPA_PARMBLKFORMAT_0, "ZDNN_AVGPOOL2D"},
    {ZDNN_MAXPOOL2D, NNPA_MAXPOOL2D, NNPA_PARMBLKFORMAT_0, "ZDNN_MAXPOOL2D"},
    {ZDNN_CONV2D, NNPA_CONVOLUTION, NNPA_PARMBLKFORMAT_0, "ZDNN_CONV2D"},
    {ZDNN_RELU, NNPA_RELU, NNPA_PARMBLKFORMAT_0, "ZDNN_RELU"},
    {ZDNN_SOFTMAX, NNPA_SOFTMAX, NNPA_PARMBLKFORMAT_0, "ZDNN_SOFTMAX"},
    {ZDNN_MATMUL_OP, NNPA_MATMUL_OP, NNPA_PARMBLKFORMAT_0, "ZDNN_MATMUL_OP"},
    {ZDNN_SQRT, NNPA_SQRT, NNPA_PARMBLKFORMAT_1, "ZDNN_SQRT"},
    {ZDNN_INVSQRT, NNPA_INVSQRT, NNPA_PARMBLKFORMAT_1, "ZDNN_INVSQRT"},
    {ZDNN_NORM, NNPA_NORM, NNPA_PARMBLKFORMAT_1, "ZDNN_NORM"},
    {ZDNN_MOMENTS, NNPA_MOMENTS, NNPA_PARMBLKFORMAT_1, "ZDNN_MOMENTS"},
    {ZDNN_LAYERNORM, NNPA_LAYERNORM, NNPA_PARMBLKFORMAT_1, "ZDNN_LAYERNORM"},
    {ZDNN_REDUCE, NNPA_REDUCE, NNPA_PARMBLKFORMAT_1, "ZDNN_REDUCE"},
    {ZDNN_GELU, NNPA_GELU, NNPA_PARMBLKFORMAT_1, "ZDNN_GELU"},
    {ZDNN_LEAKY_RELU, NNPA_RELU, NNPA_PARMBLKFORMAT_1, "ZDNN_LEAKY_RELU"},
    {ZDNN_SOFTMAX_MASK, NNPA_SOFTMAX, NNPA_PARMBLKFORMAT_1,
     "ZDNN_SOFTMAX_MASK"},
    {ZDNN_TRANSFORM_ZTENSOR_WITH_SATURATION, NNPA_TRANSFORM,
     NNPA_PARMBLKFORMAT_1, "ZDNN_TRANSFORM_ZTENSOR_WITH_SATURATION"},
    {ZDNN_TRANSFORM_QUANTIZED_ZTENSOR, NNPA_TRANSFORM, NNPA_PARMBLKFORMAT_1,
     "ZDNN_TRANSFORM_QUANTIZED_ZTENSOR"},
};

void test_single_op_capability_mapping(void) {
  size_t count = sizeof(SINGLE_OP_MAPPINGS) / sizeof(SINGLE_OP_MAPPINGS[0]);

  for (size_t i = 0; i < count; i++) {
    const single_op_mapping *m = &SINGLE_OP_MAPPINGS[i];
    nnpa_parmblk_format other_fmt = (m->fmt == NNPA_PARMBLKFORMAT_0)
                                        ? NNPA_PARMBLKFORMAT_1
                                        : NNPA_PARMBLKFORMAT_0;

    // 1. Expected function + parmblock format -> available.
    clear_query_capabilities();
    set_function_bit(m->func, true);
    set_parmblk_fmt_bit(m->fmt, true);
    TEST_ASSERT_MESSAGE_FORMATTED(
        is_operation_available(m->api) == true,
        "%s should be available when func=%d and fmt=%d are set", m->name,
        m->func, m->fmt);
    TEST_ASSERT_MESSAGE_FORMATTED(
        query_nnpa_op(m->api) == is_operation_available(m->api),
        "%s query_nnpa_op() diverged from is_operation_available()", m->name);

    // 2. Missing function bit -> unavailable.
    set_function_bit(m->func, false);
    TEST_ASSERT_MESSAGE_FORMATTED(
        is_operation_available(m->api) == false,
        "%s should be unavailable when func=%d is cleared", m->name, m->func);

    // 3. Function set, wrong parmblock format only -> unavailable.
    set_function_bit(m->func, true);
    set_parmblk_fmt_bit(m->fmt, false);
    set_parmblk_fmt_bit(other_fmt, true);
    TEST_ASSERT_MESSAGE_FORMATTED(
        is_operation_available(m->api) == false,
        "%s should be unavailable when only wrong fmt=%d is set", m->name,
        other_fmt);
  }
}

void test_conv2d_telum1_capability_profile(void) {
  clear_query_capabilities();

  // Simulate Telum I: format 0 + Conv2D/base functions installed, format 1 not
  // installed.
  set_parmblk_fmt_bit(NNPA_PARMBLKFORMAT_0, true);
  set_function_bit(NNPA_CONVOLUTION, true);
  set_function_bit(NNPA_ADD, true);
  set_function_bit(NNPA_RELU, true);
  set_function_bit(NNPA_GELU, true);

  TEST_ASSERT_TRUE_MESSAGE(
      is_operation_available(ZDNN_CONV2D),
      "ZDNN_CONV2D must be available with NNPA_CONVOLUTION + FORMAT_0");
  TEST_ASSERT_TRUE(is_operation_available(ZDNN_ADD));
  TEST_ASSERT_TRUE(is_operation_available(ZDNN_RELU));
  TEST_ASSERT_FALSE_MESSAGE(
      is_operation_available(ZDNN_LEAKY_RELU),
      "ZDNN_LEAKY_RELU requires FORMAT_1 and must be false on Telum I");
  TEST_ASSERT_FALSE_MESSAGE(
      is_operation_available(ZDNN_GELU),
      "ZDNN_GELU requires FORMAT_1 and must be false on Telum I");

  // Clearing NNPA_CONVOLUTION while keeping FORMAT_0 disables ZDNN_CONV2D.
  set_function_bit(NNPA_CONVOLUTION, false);
  TEST_ASSERT_FALSE_MESSAGE(
      is_operation_available(ZDNN_CONV2D),
      "ZDNN_CONV2D must be false when NNPA_CONVOLUTION is not installed");
}

void test_multi_op_lstm_gru_mapping(void) {
  const struct {
    zdnn_operation_apis api;
    nnpa_function_code act_func;
    const char *name;
  } multi_ops[] = {
      {ZDNN_LSTM, NNPA_LSTMACT, "ZDNN_LSTM"},
      {ZDNN_GRU, NNPA_GRUACT, "ZDNN_GRU"},
  };

  for (size_t i = 0; i < sizeof(multi_ops) / sizeof(multi_ops[0]); i++) {
    clear_query_capabilities();
    set_function_bit(multi_ops[i].act_func, true);
    set_function_bit(NNPA_MATMUL_OP, true);
    set_function_bit(NNPA_MATMUL_OP_BCAST23, true);
    set_parmblk_fmt_bit(NNPA_PARMBLKFORMAT_0, true);

    TEST_ASSERT_MESSAGE_FORMATTED(is_operation_available(multi_ops[i].api),
                                  "%s should be available with all bits set",
                                  multi_ops[i].name);

    // Clearing any required bit must make it unavailable.
    set_function_bit(multi_ops[i].act_func, false);
    TEST_ASSERT_FALSE(is_operation_available(multi_ops[i].api));
    set_function_bit(multi_ops[i].act_func, true);

    set_function_bit(NNPA_MATMUL_OP, false);
    TEST_ASSERT_FALSE(is_operation_available(multi_ops[i].api));
    set_function_bit(NNPA_MATMUL_OP, true);

    set_function_bit(NNPA_MATMUL_OP_BCAST23, false);
    TEST_ASSERT_FALSE(is_operation_available(multi_ops[i].api));
    set_function_bit(NNPA_MATMUL_OP_BCAST23, true);

    set_parmblk_fmt_bit(NNPA_PARMBLKFORMAT_0, false);
    TEST_ASSERT_FALSE(is_operation_available(multi_ops[i].api));
  }
}

void test_unmapped_operations_return_false(void) {
  memset(&nnpa_query_result, 0xFF, sizeof(nnpa_query_result));

  TEST_ASSERT_FALSE(is_operation_available(ZDNN_TRANSFORM_ZTENSOR));
  TEST_ASSERT_FALSE(is_operation_available(ZDNN_TRANSFORM_ORIGTENSOR));
  TEST_ASSERT_FALSE(is_operation_available(ZDNN_RESHAPE_ZTENSOR));
  TEST_ASSERT_FALSE(is_operation_available((zdnn_operation_apis)999));
}

int main(void) {
  UNITY_BEGIN();

  RUN_TEST(test_single_op_capability_mapping);
  RUN_TEST(test_conv2d_telum1_capability_profile);
  RUN_TEST(test_multi_op_lstm_gru_mapping);
  RUN_TEST(test_unmapped_operations_return_false);

  return UNITY_END();
}
