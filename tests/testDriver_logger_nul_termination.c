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

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

/*
 * Regression tests for log_message() output termination, formatting, and
 * boundary handling on both no-argument (arg == NULL) and formatted paths.
 */

#define CAPTURE_BUF_SIZE 4096
#define OVERSIZED_LEN 2048

void setUp(void) {
  log_level = LOGLEVEL_ERROR;
  log_module[0] = '\0';
}

void tearDown(void) {}

static int capture_noarg(log_levels lvl, const char *func, const char *file,
                         int line, const char *msg, char *buf, int buf_size) {
  bool use_stdout = (lvl != LOGLEVEL_ERROR && lvl != LOGLEVEL_FATAL);
  if (use_stdout) {
    stdout_to_pipe();
  } else {
    stderr_to_pipe();
  }
  log_message(lvl, func, file, line, msg, NULL);
  return use_stdout ? restore_stdout(buf, buf_size)
                    : restore_stderr(buf, buf_size);
}

static int capture_formatted(log_levels lvl, const char *func, const char *file,
                             int line, char *buf, int buf_size, const char *fmt,
                             ...) {
  bool use_stdout = (lvl != LOGLEVEL_ERROR && lvl != LOGLEVEL_FATAL);
  va_list arg;
  if (use_stdout) {
    stdout_to_pipe();
  } else {
    stderr_to_pipe();
  }
  va_start(arg, fmt);
  log_message(lvl, func, file, line, fmt, arg);
  va_end(arg);
  return use_stdout ? restore_stdout(buf, buf_size)
                    : restore_stderr(buf, buf_size);
}

static void assert_well_formed_log(const char *buf, int len,
                                   const char *expected_prefix) {
  TEST_ASSERT_TRUE_MESSAGE(len > 1, "Expected non-empty log output");
  TEST_ASSERT_TRUE_MESSAGE(len < CAPTURE_BUF_SIZE,
                           "Captured log unexpectedly filled capture buffer");
  TEST_ASSERT_EQUAL_CHAR('\0', buf[len]);
  TEST_ASSERT_EQUAL_UINT_MESSAGE((unsigned int)len, (unsigned int)strlen(buf),
                                 "Unexpected embedded NUL in log output");
  TEST_ASSERT_EQUAL_CHAR('\n', buf[len - 1]);
  TEST_ASSERT_TRUE_MESSAGE(buf[len - 2] != '\n',
                           "Unexpected doubled trailing newline");
  if (expected_prefix) {
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(expected_prefix, buf,
                                     strlen(expected_prefix),
                                     "Log output prefix mismatch");
  }
}

// Compare the no-arg path against the formatted ("%s") path using identical
// call-site metadata so any truncation or termination divergence is caught
// without relying on internal buffer sizes.
static void assert_noarg_matches_formatted(log_levels lvl, const char *func,
                                           const char *file, int line,
                                           const char *msg,
                                           const char *expected_prefix,
                                           const char *expected_substr) {
  char buf_noarg[CAPTURE_BUF_SIZE] = {0};
  char buf_fmt[CAPTURE_BUF_SIZE] = {0};

  int len_noarg =
      capture_noarg(lvl, func, file, line, msg, buf_noarg, CAPTURE_BUF_SIZE);
  int len_fmt = capture_formatted(lvl, func, file, line, buf_fmt,
                                  CAPTURE_BUF_SIZE, "%s", msg);

  assert_well_formed_log(buf_noarg, len_noarg, expected_prefix);
  assert_well_formed_log(buf_fmt, len_fmt, expected_prefix);
  if (expected_substr) {
    TEST_ASSERT_NOT_NULL(strstr(buf_noarg, expected_substr));
  }
  TEST_ASSERT_EQUAL_INT_MESSAGE(len_fmt, len_noarg,
                                "No-arg output length diverged from formatted");
  TEST_ASSERT_EQUAL_MEMORY_MESSAGE(buf_fmt, buf_noarg, (size_t)len_fmt,
                                   "No-arg output diverged from formatted");
}

void test_no_arg_short_and_literal_messages(void) {
  char buf[CAPTURE_BUF_SIZE] = {0};

  int len = capture_noarg(LOGLEVEL_ERROR, __func__, __FILE__, __LINE__,
                          "Short no-arg message", buf, CAPTURE_BUF_SIZE);
  assert_well_formed_log(buf, len, "ERROR: ");
  TEST_ASSERT_NOT_NULL(strstr(buf, "Short no-arg message\n"));

  memset(buf, 0, sizeof(buf));
  len = capture_noarg(LOGLEVEL_ERROR, __func__, __FILE__, __LINE__,
                      "Message with newline\n", buf, CAPTURE_BUF_SIZE);
  assert_well_formed_log(buf, len, "ERROR: ");
  TEST_ASSERT_NOT_NULL(strstr(buf, "Message with newline\n"));

  memset(buf, 0, sizeof(buf));
  len = capture_noarg(LOGLEVEL_ERROR, __func__, __FILE__, __LINE__,
                      "Literal %s %n %x", buf, CAPTURE_BUF_SIZE);
  assert_well_formed_log(buf, len, "ERROR: ");
  TEST_ASSERT_NOT_NULL(strstr(buf, "Literal %s %n %x\n"));
}

void test_no_arg_oversized_messages(void) {
  char long_msg[OVERSIZED_LEN];
  memset(long_msg, 'A', sizeof(long_msg) - 1);
  long_msg[sizeof(long_msg) - 1] = '\0';

  assert_noarg_matches_formatted(LOGLEVEL_ERROR, __func__, __FILE__, __LINE__,
                                 long_msg, "ERROR: ", "AAAA");

  // Oversized message ending in '\n' still terminates with a single '\n'.
  long_msg[sizeof(long_msg) - 2] = '\n';
  assert_noarg_matches_formatted(LOGLEVEL_ERROR, __func__, __FILE__, __LINE__,
                                 long_msg, "ERROR: ", "AAAA");
}

void test_no_arg_stdout_oversized_message(void) {
  log_level = LOGLEVEL_INFO;

  char long_msg[OVERSIZED_LEN];
  memset(long_msg, 'S', sizeof(long_msg) - 1);
  long_msg[sizeof(long_msg) - 1] = '\0';

  assert_noarg_matches_formatted(LOGLEVEL_INFO, __func__, __FILE__, __LINE__,
                                 long_msg, "INFO: ", "SSSS");
}

void test_formatted_message_preserves_arguments(void) {
  char buf[CAPTURE_BUF_SIZE] = {0};

  int len = capture_formatted(LOGLEVEL_ERROR, __func__, __FILE__, __LINE__, buf,
                              CAPTURE_BUF_SIZE, "Value=%d tag=%s", 42, "ok");
  assert_well_formed_log(buf, len, "ERROR: ");
  TEST_ASSERT_NOT_NULL(strstr(buf, "Value=42 tag=ok\n"));
}

void test_oversized_metadata_header_safe(void) {
  char long_func[OVERSIZED_LEN];
  memset(long_func, 'H', sizeof(long_func) - 1);
  long_func[sizeof(long_func) - 1] = '\0';

  assert_noarg_matches_formatted(LOGLEVEL_ERROR, long_func, "hdr_test.c", 1,
                                 "PAYLOAD", "ERROR: HHHH", NULL);
}

void test_no_arg_null_format_safe(void) {
  char buf[CAPTURE_BUF_SIZE] = {0};

  int len = capture_noarg(LOGLEVEL_ERROR, __func__, __FILE__, __LINE__, NULL,
                          buf, CAPTURE_BUF_SIZE);
  assert_well_formed_log(buf, len, "ERROR: ");
}

int main(void) {
  UNITY_BEGIN();

  RUN_TEST(test_no_arg_short_and_literal_messages);
  RUN_TEST(test_no_arg_oversized_messages);
  RUN_TEST(test_no_arg_stdout_oversized_message);
  RUN_TEST(test_formatted_message_preserves_arguments);
  RUN_TEST(test_oversized_metadata_header_safe);
  RUN_TEST(test_no_arg_null_format_safe);

  return UNITY_END();
}
