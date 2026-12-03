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
 * Regression coverage for log_message()'s no-formatting path and boundary
 * conditions.
 *
 * Historical behavior (bug):
 * - When arg == NULL, log_message() used strncpy() without guaranteeing
 *   NUL-termination and then called strlen() on msg_buf.
 * - When payload length >= remaining (LOG_BUFFER_LEN - header_len), msg_buf
 *   had no NUL terminator, causing strlen() and fprintf() to read past the end
 *   of msg_buf (undefined behavior / stack buffer over-read / >= 513 bytes
 *   emitted instead of <= 512).
 * - Unclamped header_len >= LOG_BUFFER_LEN also caused out-of-bounds pointer
 *   arithmetic and negative-to-unsigned size wraparound.
 */

// Matches LOG_BUFFER_LEN in zdnn/logger.c; capture buffer is larger so any
// over-read or unintended trailing output is observed instead of truncated.
#define LOGGER_BUF_LEN 512
#define CAPTURE_BUF_SIZE 4096

void setUp(void) {
  log_level = LOGLEVEL_ERROR;
  log_module[0] = '\0';
}

void tearDown(void) {}

// Fill stack bytes with non-zero characters prior to calling log_message()
// so an unterminated msg_buf is more likely to expose trailing stack bytes
// even without sanitizers.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void prime_stack_pattern(void) {
  volatile unsigned char scratch[LOGGER_BUF_LEN * 2];
  for (size_t i = 0; i < sizeof(scratch); i++) {
    scratch[i] = 'Z';
  }
}

static void call_log_message_formatted(log_levels lvl, const char *func,
                                       const char *file, int line,
                                       const char *fmt, ...) {
  va_list arg;
  va_start(arg, fmt);
  log_message(lvl, func, file, line, fmt, arg);
  va_end(arg);
}

// Measure the exact runtime header string and byte length produced by
// log_message() for the given call-site metadata.
static int measure_header(log_levels lvl, const char *func, const char *file,
                          int line, char *hdr_out, size_t hdr_out_size) {
  char buf[CAPTURE_BUF_SIZE] = {0};

  stderr_to_pipe();
  log_message(lvl, func, file, line, "", NULL);
  int len = restore_stderr(buf, CAPTURE_BUF_SIZE);

  TEST_ASSERT_TRUE_MESSAGE(len > 1, "Failed to capture logger header");
  TEST_ASSERT_EQUAL_CHAR('\n', buf[len - 1]);

  int hdr_len = len - 1;
  TEST_ASSERT_TRUE_MESSAGE((size_t)hdr_len < hdr_out_size,
                           "Header exceeds test buffer");
  memcpy(hdr_out, buf, (size_t)hdr_len);
  hdr_out[hdr_len] = '\0';
  return hdr_len;
}

static void assert_captured_log(const char *buf, int len,
                                const char *expected_hdr, int hdr_len,
                                const char *expected_payload,
                                int expected_payload_len,
                                bool expect_trailing_newline) {
  int expected_len = hdr_len + expected_payload_len +
                     (expect_trailing_newline ? 1 : 0);

  TEST_ASSERT_EQUAL_INT_MESSAGE(expected_len, len,
                                "Captured log byte count mismatch");
  TEST_ASSERT_TRUE_MESSAGE(len <= LOGGER_BUF_LEN,
                           "Logged output exceeded internal buffer capacity");
  TEST_ASSERT_EQUAL_CHAR('\0', buf[len]);
  TEST_ASSERT_EQUAL_MEMORY_MESSAGE(expected_hdr, buf, (size_t)hdr_len,
                                   "Logger header prefix mismatch");
  if (expected_payload_len > 0) {
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(expected_payload, buf + hdr_len,
                                     (size_t)expected_payload_len,
                                     "Logger payload mismatch");
  }
  TEST_ASSERT_EQUAL_CHAR('\n', buf[len - 1]);
}

// 1. Short message that fits within the buffer is preserved completely.
void test_log_message_arg_null_short_fits(void) {
  const char *func = __func__;
  const char *file = __FILE__;
  int line = __LINE__;
  char hdr[LOGGER_BUF_LEN];
  int hdr_len = measure_header(LOGLEVEL_ERROR, func, file, line, hdr,
                               sizeof(hdr));

  const char *short_msg = "A message that comfortably fits in the buffer";
  int msg_len = (int)strlen(short_msg);
  char buf[CAPTURE_BUF_SIZE] = {0};

  prime_stack_pattern();
  stderr_to_pipe();
  log_message(LOGLEVEL_ERROR, func, file, line, short_msg, NULL);
  int len = restore_stderr(buf, CAPTURE_BUF_SIZE);

  assert_captured_log(buf, len, hdr, hdr_len, short_msg, msg_len, true);
}

// 2. Message one byte shy of maximum payload capacity (max_payload - 1).
void test_log_message_arg_null_near_boundary(void) {
  const char *func = __func__;
  const char *file = __FILE__;
  int line = __LINE__;
  char hdr[LOGGER_BUF_LEN];
  int hdr_len = measure_header(LOGLEVEL_ERROR, func, file, line, hdr,
                               sizeof(hdr));

  int max_payload = LOGGER_BUF_LEN - 1 - hdr_len;
  TEST_ASSERT_TRUE(max_payload > 2);

  char msg[LOGGER_BUF_LEN];
  memset(msg, 'N', (size_t)(max_payload - 1));
  msg[max_payload - 1] = '\0';

  char buf[CAPTURE_BUF_SIZE] = {0};
  prime_stack_pattern();
  stderr_to_pipe();
  log_message(LOGLEVEL_ERROR, func, file, line, msg, NULL);
  int len = restore_stderr(buf, CAPTURE_BUF_SIZE);

  assert_captured_log(buf, len, hdr, hdr_len, msg, max_payload - 1, true);
}

// 3. Message that exactly fills the available payload capacity (max_payload).
void test_log_message_arg_null_exact_capacity(void) {
  const char *func = __func__;
  const char *file = __FILE__;
  int line = __LINE__;
  char hdr[LOGGER_BUF_LEN];
  int hdr_len = measure_header(LOGLEVEL_ERROR, func, file, line, hdr,
                               sizeof(hdr));

  int max_payload = LOGGER_BUF_LEN - 1 - hdr_len;
  TEST_ASSERT_TRUE(max_payload > 1);

  char msg[LOGGER_BUF_LEN];
  memset(msg, 'E', (size_t)max_payload);
  msg[max_payload] = '\0';

  char buf[CAPTURE_BUF_SIZE] = {0};
  prime_stack_pattern();
  stderr_to_pipe();
  log_message(LOGLEVEL_ERROR, func, file, line, msg, NULL);
  int len = restore_stderr(buf, CAPTURE_BUF_SIZE);

  assert_captured_log(buf, len, hdr, hdr_len, msg, max_payload, true);
}

// 4. Message exceeding payload capacity by 1 byte (max_payload + 1 == remaining).
// On the buggy strncpy() implementation, this fills msg_buf without writing
// NUL, causing strlen() to read out of bounds and emit >= LOGGER_BUF_LEN + 1
// bytes.
void test_log_message_arg_null_exceeds_by_one(void) {
  const char *func = __func__;
  const char *file = __FILE__;
  int line = __LINE__;
  char hdr[LOGGER_BUF_LEN];
  int hdr_len = measure_header(LOGLEVEL_ERROR, func, file, line, hdr,
                               sizeof(hdr));

  int max_payload = LOGGER_BUF_LEN - 1 - hdr_len;
  TEST_ASSERT_TRUE(max_payload > 1);

  char msg[LOGGER_BUF_LEN];
  memset(msg, 'O', (size_t)(max_payload + 1));
  msg[max_payload + 1] = '\0';

  char buf[CAPTURE_BUF_SIZE] = {0};
  prime_stack_pattern();
  stderr_to_pipe();
  log_message(LOGLEVEL_ERROR, func, file, line, msg, NULL);
  int len = restore_stderr(buf, CAPTURE_BUF_SIZE);

  assert_captured_log(buf, len, hdr, hdr_len, msg, max_payload, true);
}

// 5. Message substantially larger than the internal buffer is truncated cleanly.
void test_log_message_arg_null_large_truncation(void) {
  const char *func = __func__;
  const char *file = __FILE__;
  int line = __LINE__;
  char hdr[LOGGER_BUF_LEN];
  int hdr_len = measure_header(LOGLEVEL_ERROR, func, file, line, hdr,
                               sizeof(hdr));

  int max_payload = LOGGER_BUF_LEN - 1 - hdr_len;
  TEST_ASSERT_TRUE(max_payload > 1);

  char long_msg[2048];
  memset(long_msg, 'B', sizeof(long_msg) - 1);
  long_msg[sizeof(long_msg) - 1] = '\0';

  char buf[CAPTURE_BUF_SIZE] = {0};
  prime_stack_pattern();
  stderr_to_pipe();
  log_message(LOGLEVEL_ERROR, func, file, line, long_msg, NULL);
  int len = restore_stderr(buf, CAPTURE_BUF_SIZE);

  assert_captured_log(buf, len, hdr, hdr_len, long_msg, max_payload, true);
}

// 6. Existing trailing newline behavior: preserved without doubling when it
// fits, and auto-appended when truncated away at the buffer boundary.
void test_log_message_arg_null_newline_handling(void) {
  const char *func = __func__;
  const char *file = __FILE__;
  int line = __LINE__;
  char hdr[LOGGER_BUF_LEN];
  int hdr_len = measure_header(LOGLEVEL_ERROR, func, file, line, hdr,
                               sizeof(hdr));

  int max_payload = LOGGER_BUF_LEN - 1 - hdr_len;
  TEST_ASSERT_TRUE(max_payload > 2);

  // Subcase A: fits with trailing '\n' at last payload slot (no extra '\n').
  char msg_fits[LOGGER_BUF_LEN];
  memset(msg_fits, 'L', (size_t)(max_payload - 1));
  msg_fits[max_payload - 1] = '\n';
  msg_fits[max_payload] = '\0';

  char buf[CAPTURE_BUF_SIZE] = {0};
  prime_stack_pattern();
  stderr_to_pipe();
  log_message(LOGLEVEL_ERROR, func, file, line, msg_fits, NULL);
  int len = restore_stderr(buf, CAPTURE_BUF_SIZE);

  assert_captured_log(buf, len, hdr, hdr_len, msg_fits, max_payload, false);
  TEST_ASSERT_EQUAL_CHAR('L', buf[len - 2]);

  // Subcase B: trailing '\n' is one byte past max_payload so it is truncated;
  // logger must append a single '\n' after the truncated 'L' payload.
  char msg_trunc[LOGGER_BUF_LEN];
  memset(msg_trunc, 'L', (size_t)max_payload);
  msg_trunc[max_payload] = '\n';
  msg_trunc[max_payload + 1] = '\0';

  memset(buf, 0, sizeof(buf));
  prime_stack_pattern();
  stderr_to_pipe();
  log_message(LOGLEVEL_ERROR, func, file, line, msg_trunc, NULL);
  len = restore_stderr(buf, CAPTURE_BUF_SIZE);

  assert_captured_log(buf, len, hdr, hdr_len, msg_trunc, max_payload, true);
}

// 7. Formatted logging (arg != NULL) works for both fitting and truncated input.
void test_log_message_formatted_preserved_and_truncated(void) {
  const char *func = __func__;
  const char *file = __FILE__;
  int line = __LINE__;
  char hdr[LOGGER_BUF_LEN];
  int hdr_len = measure_header(LOGLEVEL_ERROR, func, file, line, hdr,
                               sizeof(hdr));

  int max_payload = LOGGER_BUF_LEN - 1 - hdr_len;
  const char *expected_fit = "Formatted value: 12345, string: hello";

  char buf[CAPTURE_BUF_SIZE] = {0};
  prime_stack_pattern();
  stderr_to_pipe();
  call_log_message_formatted(LOGLEVEL_ERROR, func, file, line,
                             "Formatted value: %d, string: %s", 12345, "hello");
  int len = restore_stderr(buf, CAPTURE_BUF_SIZE);

  assert_captured_log(buf, len, hdr, hdr_len, expected_fit,
                      (int)strlen(expected_fit), true);

  char long_arg[2048];
  memset(long_arg, 'F', sizeof(long_arg) - 1);
  long_arg[sizeof(long_arg) - 1] = '\0';

  memset(buf, 0, sizeof(buf));
  prime_stack_pattern();
  stderr_to_pipe();
  call_log_message_formatted(LOGLEVEL_ERROR, func, file, line, "%s", long_arg);
  len = restore_stderr(buf, CAPTURE_BUF_SIZE);

  assert_captured_log(buf, len, hdr, hdr_len, long_arg, max_payload, true);
}

static void assert_truncated_header_only(const char *buf, int len) {
  TEST_ASSERT_EQUAL_INT(LOGGER_BUF_LEN, len);
  TEST_ASSERT_EQUAL_CHAR('\n', buf[len - 1]);
  TEST_ASSERT_EQUAL_CHAR('\0', buf[len]);
  TEST_ASSERT_EQUAL_UINT_MESSAGE((unsigned int)len, (unsigned int)strlen(buf),
                                 "Unexpected embedded NUL in captured log");
  TEST_ASSERT_EQUAL_MEMORY("ERROR: HHHH", buf, 11);
  TEST_ASSERT_NULL_MESSAGE(strstr(buf, "PAYLOAD"),
                           "Payload should be completely truncated");
}

// 8. Header-boundary conditions: header_len == LOG_BUFFER_LEN - 1,
// header_len == LOG_BUFFER_LEN, and header_len > LOG_BUFFER_LEN.
void test_log_message_header_boundaries(void) {
  const char *file = "hdr_test.c";
  int line = 1;
  char base_hdr[LOGGER_BUF_LEN];
  int base_len = measure_header(LOGLEVEL_ERROR, "", file, line, base_hdr,
                                sizeof(base_hdr));

  int len_exact_m1 = (LOGGER_BUF_LEN - 1) - base_len;
  int len_exact = LOGGER_BUF_LEN - base_len;
  int len_over = LOGGER_BUF_LEN + 100;
  TEST_ASSERT_TRUE(len_exact_m1 > 0);

  char long_func[LOGGER_BUF_LEN + 128];
  char buf[CAPTURE_BUF_SIZE];
  const char *payload = "PAYLOAD";

  // Case A: header_len == LOG_BUFFER_LEN - 1 (remaining == 1).
  // Buggy strncpy(..., 1) overwrites msg_buf[511] with 'P', dropping the NUL.
  memset(long_func, 'H', (size_t)len_exact_m1);
  long_func[len_exact_m1] = '\0';
  memset(buf, 0, sizeof(buf));
  prime_stack_pattern();
  stderr_to_pipe();
  log_message(LOGLEVEL_ERROR, long_func, file, line, payload, NULL);
  int len = restore_stderr(buf, CAPTURE_BUF_SIZE);
  assert_truncated_header_only(buf, len);

  // Case B: header_len == LOG_BUFFER_LEN (clamped to LOG_BUFFER_LEN - 1).
  memset(long_func, 'H', (size_t)len_exact);
  long_func[len_exact] = '\0';
  memset(buf, 0, sizeof(buf));
  prime_stack_pattern();
  stderr_to_pipe();
  log_message(LOGLEVEL_ERROR, long_func, file, line, payload, NULL);
  len = restore_stderr(buf, CAPTURE_BUF_SIZE);
  assert_truncated_header_only(buf, len);

  // Case C: header_len > LOG_BUFFER_LEN on both arg == NULL and arg != NULL.
  memset(long_func, 'H', (size_t)len_over);
  long_func[len_over] = '\0';
  memset(buf, 0, sizeof(buf));
  prime_stack_pattern();
  stderr_to_pipe();
  log_message(LOGLEVEL_ERROR, long_func, file, line, payload, NULL);
  len = restore_stderr(buf, CAPTURE_BUF_SIZE);
  assert_truncated_header_only(buf, len);

  memset(buf, 0, sizeof(buf));
  prime_stack_pattern();
  stderr_to_pipe();
  call_log_message_formatted(LOGLEVEL_ERROR, long_func, file, line, "%s",
                             payload);
  len = restore_stderr(buf, CAPTURE_BUF_SIZE);
  assert_truncated_header_only(buf, len);
}

// 9. Verify stdout logging path (e.g., LOGLEVEL_INFO) also enforces truncation
// and NUL termination cleanly.
void test_log_message_stdout_arg_null_truncation(void) {
  log_level = LOGLEVEL_INFO;

  const char *func = __func__;
  const char *file = __FILE__;
  int line = __LINE__;

  char probe_buf[CAPTURE_BUF_SIZE] = {0};
  stdout_to_pipe();
  log_message(LOGLEVEL_INFO, func, file, line, "", NULL);
  int probe_len = restore_stdout(probe_buf, CAPTURE_BUF_SIZE);
  TEST_ASSERT_TRUE(probe_len > 1);
  int hdr_len = probe_len - 1;
  char hdr[LOGGER_BUF_LEN];
  memcpy(hdr, probe_buf, (size_t)hdr_len);
  hdr[hdr_len] = '\0';

  int max_payload = LOGGER_BUF_LEN - 1 - hdr_len;
  char long_msg[1024];
  memset(long_msg, 'S', sizeof(long_msg) - 1);
  long_msg[sizeof(long_msg) - 1] = '\0';

  char buf[CAPTURE_BUF_SIZE] = {0};
  prime_stack_pattern();
  stdout_to_pipe();
  log_message(LOGLEVEL_INFO, func, file, line, long_msg, NULL);
  int len = restore_stdout(buf, CAPTURE_BUF_SIZE);

  assert_captured_log(buf, len, hdr, hdr_len, long_msg, max_payload, true);
}

int main(void) {
  UNITY_BEGIN();

  RUN_TEST(test_log_message_arg_null_short_fits);
  RUN_TEST(test_log_message_arg_null_near_boundary);
  RUN_TEST(test_log_message_arg_null_exact_capacity);
  RUN_TEST(test_log_message_arg_null_exceeds_by_one);
  RUN_TEST(test_log_message_arg_null_large_truncation);
  RUN_TEST(test_log_message_arg_null_newline_handling);
  RUN_TEST(test_log_message_formatted_preserved_and_truncated);
  RUN_TEST(test_log_message_header_boundaries);
  RUN_TEST(test_log_message_stdout_arg_null_truncation);

  return UNITY_END();
}
