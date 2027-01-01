# SPDX-License-Identifier: Apache-2.0
# Runs COMMAND and fails unless it exits with STATUS and its output matches the regex OUTPUT.
execute_process(COMMAND ${COMMAND} RESULT_VARIABLE status OUTPUT_VARIABLE out ERROR_VARIABLE err)
set(text "${out}${err}")
if(NOT status STREQUAL STATUS)
  message(FATAL_ERROR "expected exit status ${STATUS}, got ${status}; output:\n${text}")
endif()
if(NOT text MATCHES "${OUTPUT}")
  message(FATAL_ERROR "output does not match '${OUTPUT}':\n${text}")
endif()
