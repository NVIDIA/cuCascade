# =============================================================================
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# =============================================================================

# Checks that RUN_SCRIPT (test/install_consumer/run.cmake) refuses a WORK_DIR
# that would make it delete the wrong directory. Each case runs a copy of the
# script against a fake source and build tree in TEST_DIR.

if(NOT DEFINED RUN_SCRIPT OR NOT EXISTS "${RUN_SCRIPT}")
  message(FATAL_ERROR "RUN_SCRIPT must name test/install_consumer/run.cmake")
endif()
if(NOT DEFINED TEST_DIR OR TEST_DIR STREQUAL "")
  message(FATAL_ERROR "TEST_DIR must name a scratch directory")
endif()

# Recreates the fake tree with BUILD_DIR at build/release.
function(_reset_tree)
  file(REMOVE_RECURSE "${TEST_DIR}")
  file(MAKE_DIRECTORY "${TEST_DIR}/test/install_consumer"
       "${TEST_DIR}/build/release")
  file(COPY_FILE "${RUN_SCRIPT}" "${TEST_DIR}/test/install_consumer/run.cmake"
       INPUT_MAY_BE_RECENT)
  file(TOUCH "${TEST_DIR}/build/release/CMakeCache.txt"
       "${TEST_DIR}/build/release/marker")
endfunction()

# Runs the script with work_dir and checks that it fails with expected_error. An
# optional third argument sets the working directory (default TEST_DIR).
function(_check_refused work_dir expected_error)
  set(_cwd "${TEST_DIR}")
  if(ARGC GREATER 2)
    set(_cwd "${ARGV2}")
  endif()
  execute_process(
    COMMAND
      "${CMAKE_COMMAND}" "-DBUILD_DIR=${TEST_DIR}/build/release"
      "-DWORK_DIR=${work_dir}" -DVARIANTS=core -P
      "${TEST_DIR}/test/install_consumer/run.cmake"
    WORKING_DIRECTORY "${_cwd}"
    RESULT_VARIABLE _result
    OUTPUT_VARIABLE _output
    ERROR_VARIABLE _output)
  if(_result EQUAL 0 OR NOT _output MATCHES "${expected_error}")
    message(FATAL_ERROR "WORK_DIR=${work_dir} was not refused:\n${_output}")
  endif()
endfunction()

function(_check_exists path)
  if(NOT EXISTS "${TEST_DIR}/${path}")
    message(FATAL_ERROR "${path} was removed")
  endif()
endfunction()

# A ';' must not split WORK_DIR into separate path components.
_reset_tree()
file(MAKE_DIRECTORY "${TEST_DIR}/build/core;smoke"
     "${TEST_DIR}/build/core/smoke")
file(TOUCH "${TEST_DIR}/build/core;smoke/marker"
     "${TEST_DIR}/build/core/smoke/marker")
_check_refused("build/core;smoke" "are not supported")
_check_exists("build/core;smoke/marker")
_check_exists(build/core/smoke/marker)

# Nor may a ';' in the working directory that a relative WORK_DIR resolves
# against.
_check_refused(. "are not supported" "${TEST_DIR}/build/core;smoke")
_check_exists("build/core;smoke/marker")
_check_exists(build/core/smoke/marker)

# A '[' must not join path components into one list item.
_reset_tree()
file(MAKE_DIRECTORY "${TEST_DIR}/build/a[;b]" "${TEST_DIR}/build/a[/b]")
file(TOUCH "${TEST_DIR}/build/a[;b]/marker" "${TEST_DIR}/build/a[/b]/marker")
_check_refused("build/a[/b]" "are not supported")
_check_exists("build/a[;b]/marker")
_check_exists("build/a[/b]/marker")

# A symlinked parent must not hide that WORK_DIR is BUILD_DIR.
_reset_tree()
file(CREATE_LINK . "${TEST_DIR}/build/alias" SYMBOLIC)
_check_refused(build/alias/release "WORK_DIR must be a directory under")
_check_exists(build/release/marker)

file(REMOVE_RECURSE "${TEST_DIR}")
