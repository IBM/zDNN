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

#include <stdio.h>
#include <string.h>

/*
 * Regression tests for set_zdnn_status() format-string construction, prefixing,
 * boundary lengths, and very long format inputs (issue #40).
 */

#define CAPTURE_BUF_SIZE BUFSIZ

void setUp(void) {
  log_level = LOGLEVEL_INFO;
  log_module[0] = '\0';
  status_diag = (uint32_t)STATUS_DIAG_NOT_SET;
}

void tearDown(void) {}

void test_status_formatting_normal(void) {
  char buf_stderr[CAPTURE_BUF_SIZE] = {0};
  char buf_stdout[CAPTURE_BUF_SIZE] = {0};

  // Normal formatted error message.
  stderr_to_pipe();
  zdnn_status rtn = set_zdnn_status(ZDNN_INVALID_SHAPE, __func__, __FILE__,
                                    __LINE__, "dim %u invalid (%s)", 3,
                                    "mismatch");
  restore_stderr(buf_stderr, CAPTURE_BUF_SIZE - 1);
  TEST_ASSERT_EQUAL_UINT(ZDNN_INVALID_SHAPE, rtn);
  TEST_ASSERT_NOT_NULL(
      strstr(buf_stderr, "ZDNN_INVALID_SHAPE: dim 3 invalid (mismatch)\n"));

  // Literal "%%" is formatted once (no double formatting).
  memset(buf_stderr, 0, sizeof(buf_stderr));
  stderr_to_pipe();
  rtn = set_zdnn_status(ZDNN_INVALID_TYPE, __func__, __FILE__, __LINE__,
                        "100%% invalid (%d)", 7);
  restore_stderr(buf_stderr, CAPTURE_BUF_SIZE - 1);
  TEST_ASSERT_EQUAL_UINT(ZDNN_INVALID_TYPE, rtn);
  TEST_ASSERT_NOT_NULL(
      strstr(buf_stderr, "ZDNN_INVALID_TYPE: 100% invalid (7)\n"));

  // Default status message when format == NULL.
  memset(buf_stderr, 0, sizeof(buf_stderr));
  stderr_to_pipe();
  rtn = set_zdnn_status(ZDNN_INVALID_BUFFER, __func__, __FILE__, __LINE__,
                        NULL);
  restore_stderr(buf_stderr, CAPTURE_BUF_SIZE - 1);
  TEST_ASSERT_EQUAL_UINT(ZDNN_INVALID_BUFFER, rtn);
  TEST_ASSERT_NOT_NULL(
      strstr(buf_stderr, zdnn_get_status_message(ZDNN_INVALID_BUFFER)));

  // Unknown status code uses "(?)" prefix safely.
  memset(buf_stderr, 0, sizeof(buf_stderr));
  stderr_to_pipe();
  rtn = set_zdnn_status((zdnn_status)0xDEADBEEF, __func__, __FILE__, __LINE__,
                        "unknown status %d", 99);
  restore_stderr(buf_stderr, CAPTURE_BUF_SIZE - 1);
  TEST_ASSERT_EQUAL_UINT((zdnn_status)0xDEADBEEF, rtn);
  TEST_ASSERT_NOT_NULL(strstr(buf_stderr, "(?): unknown status 99\n"));

  // Warning status routes to stdout.
  stdout_to_pipe();
  rtn = set_zdnn_status(ZDNN_ELEMENT_RANGE_VIOLATION, __func__, __FILE__,
                        __LINE__, "range warning %d", 1);
  restore_stdout(buf_stdout, CAPTURE_BUF_SIZE - 1);
  TEST_ASSERT_EQUAL_UINT(ZDNN_ELEMENT_RANGE_VIOLATION, rtn);
  TEST_ASSERT_NOT_NULL(
      strstr(buf_stdout, "ZDNN_ELEMENT_RANGE_VIOLATION: range warning 1\n"));

  // ZDNN_OK routes to stdout in debug builds and stderr in non-debug builds.
#ifdef ZDNN_CONFIG_DEBUG
  memset(buf_stdout, 0, sizeof(buf_stdout));
  stdout_to_pipe();
  rtn = set_zdnn_status(ZDNN_OK, __func__, __FILE__, __LINE__, "ok %s", "msg");
  restore_stdout(buf_stdout, CAPTURE_BUF_SIZE - 1);
  TEST_ASSERT_EQUAL_UINT(ZDNN_OK, rtn);
  TEST_ASSERT_NOT_NULL(strstr(buf_stdout, "ZDNN_OK: ok msg\n"));
#else
  memset(buf_stderr, 0, sizeof(buf_stderr));
  stderr_to_pipe();
  rtn = set_zdnn_status(ZDNN_OK, __func__, __FILE__, __LINE__, "ok %s", "msg");
  restore_stderr(buf_stderr, CAPTURE_BUF_SIZE - 1);
  TEST_ASSERT_EQUAL_UINT(ZDNN_OK, rtn);
  TEST_ASSERT_NOT_NULL(strstr(buf_stderr, "ZDNN_OK: ok msg\n"));
#endif
}

void test_status_formatting_boundary_lengths(void) {
  // Exercise lengths around MAX_STATUS_FMTSTR_SIZE (1024) minus prefix length
  // ("ZDNN_INVALID_SHAPE: " = 20, "ZDNN_UNSUPPORTED_AIU_EXCEPTION: " = 32),
  // which previously overflowed full_fmtstr via strncat().
  const size_t lengths[] = {991, 992, 1003, 1004, 1023, 1024, 1025};
  char fmt[1032];
  char buf_stderr[CAPTURE_BUF_SIZE] = {0};

  for (size_t i = 0; i < sizeof(lengths) / sizeof(lengths[0]); i++) {
    size_t len = lengths[i];
    memset(fmt, 'B', len);
    fmt[len] = '\0';

    memset(buf_stderr, 0, sizeof(buf_stderr));
    stderr_to_pipe();
    zdnn_status rtn = set_zdnn_status(ZDNN_INVALID_SHAPE, __func__, __FILE__,
                                      __LINE__, fmt, NO_ARG);
    restore_stderr(buf_stderr, CAPTURE_BUF_SIZE - 1);
    TEST_ASSERT_EQUAL_UINT(ZDNN_INVALID_SHAPE, rtn);
    TEST_ASSERT_NOT_NULL(strstr(buf_stderr, "ZDNN_INVALID_SHAPE: BBBB"));

    memset(buf_stderr, 0, sizeof(buf_stderr));
    stderr_to_pipe();
    rtn = set_zdnn_status(ZDNN_UNSUPPORTED_AIU_EXCEPTION, __func__, __FILE__,
                          __LINE__, fmt, NO_ARG);
    restore_stderr(buf_stderr, CAPTURE_BUF_SIZE - 1);
    TEST_ASSERT_EQUAL_UINT(ZDNN_UNSUPPORTED_AIU_EXCEPTION, rtn);
    TEST_ASSERT_NOT_NULL(
        strstr(buf_stderr, "ZDNN_UNSUPPORTED_AIU_EXCEPTION: BBBB"));
  }

  // Format specifier landing right across byte 1022..1023 must not leave a
  // dangling '%' passed to vsnprintf().
  memset(fmt, 'C', 1002);
  fmt[1002] = '%';
  fmt[1003] = 's';
  fmt[1004] = '\0';

  memset(buf_stderr, 0, sizeof(buf_stderr));
  stderr_to_pipe();
  zdnn_status rtn = set_zdnn_status(ZDNN_INVALID_SHAPE, __func__, __FILE__,
                                    __LINE__, fmt, "TAIL");
  restore_stderr(buf_stderr, CAPTURE_BUF_SIZE - 1);
  TEST_ASSERT_EQUAL_UINT(ZDNN_INVALID_SHAPE, rtn);
  TEST_ASSERT_NOT_NULL(strstr(buf_stderr, "ZDNN_INVALID_SHAPE: CCCC"));
}

void test_status_formatting_very_long_inputs(void) {
  char long_fmt[4096];
  char buf_first[CAPTURE_BUF_SIZE] = {0};
  char buf_second[CAPTURE_BUF_SIZE] = {0};

  // Very long format string with NO_ARG; verify deterministic output.
  memset(long_fmt, 'L', sizeof(long_fmt) - 1);
  long_fmt[sizeof(long_fmt) - 1] = '\0';
  int fixed_line = __LINE__;

  stderr_to_pipe();
  zdnn_status rtn1 = set_zdnn_status(ZDNN_ALLOCATION_FAILURE, __func__,
                                     __FILE__, fixed_line, long_fmt, NO_ARG);
  restore_stderr(buf_first, CAPTURE_BUF_SIZE - 1);
  TEST_ASSERT_EQUAL_UINT(ZDNN_ALLOCATION_FAILURE, rtn1);
  TEST_ASSERT_NOT_NULL(strstr(buf_first, "ZDNN_ALLOCATION_FAILURE: LLLL"));

  stderr_to_pipe();
  zdnn_status rtn2 = set_zdnn_status(ZDNN_ALLOCATION_FAILURE, __func__,
                                     __FILE__, fixed_line, long_fmt, NO_ARG);
  restore_stderr(buf_second, CAPTURE_BUF_SIZE - 1);
  TEST_ASSERT_EQUAL_UINT(ZDNN_ALLOCATION_FAILURE, rtn2);
  TEST_ASSERT_EQUAL_STRING(buf_first, buf_second);

  // Very long format string with trailing format specifiers.
  memcpy(long_fmt + 2048, " end=%d %s", sizeof(" end=%d %s"));
  memset(buf_first, 0, sizeof(buf_first));
  stderr_to_pipe();
  zdnn_status rtn3 = set_zdnn_status(ZDNN_INVALID_FORMAT, __func__, __FILE__,
                                     __LINE__, long_fmt, 123, "ok");
  restore_stderr(buf_first, CAPTURE_BUF_SIZE - 1);
  TEST_ASSERT_EQUAL_UINT(ZDNN_INVALID_FORMAT, rtn3);
  TEST_ASSERT_NOT_NULL(strstr(buf_first, "ZDNN_INVALID_FORMAT: LLLL"));

  // Short format string with a very long %s argument.
  char long_arg[2048];
  memset(long_arg, 'A', sizeof(long_arg) - 1);
  long_arg[sizeof(long_arg) - 1] = '\0';
  memset(buf_first, 0, sizeof(buf_first));
  stderr_to_pipe();
  zdnn_status rtn4 = set_zdnn_status(ZDNN_INVALID_STATE, __func__, __FILE__,
                                     __LINE__, "arg=%s", long_arg);
  restore_stderr(buf_first, CAPTURE_BUF_SIZE - 1);
  TEST_ASSERT_EQUAL_UINT(ZDNN_INVALID_STATE, rtn4);
  TEST_ASSERT_NOT_NULL(strstr(buf_first, "ZDNN_INVALID_STATE: arg=AAAA"));
}

int main(void) {
  UNITY_BEGIN();

  RUN_TEST(test_status_formatting_normal);
  RUN_TEST(test_status_formatting_boundary_lengths);
  RUN_TEST(test_status_formatting_very_long_inputs);

  return UNITY_END();
}
