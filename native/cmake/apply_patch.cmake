# Applies PATCH to the fetched source in the current directory, once (BL-077).
# Run as a FetchContent PATCH_COMMAND:
#   cmake -DPATCH=<file> -DGIT=<git> -P apply_patch.cmake
# Already applied (the reverse applies cleanly): nothing to do. Neither applies: stop, because
# the dependency's version and the patch no longer match.
if(NOT PATCH OR NOT GIT)
  message(FATAL_ERROR "apply_patch.cmake: PATCH and GIT are required")
endif()
execute_process(
  COMMAND "${GIT}" apply --ignore-whitespace --reverse --check "${PATCH}"
  RESULT_VARIABLE already OUTPUT_QUIET ERROR_QUIET)
if(already EQUAL 0)
  message(STATUS "Patch already applied: ${PATCH}")
  return()
endif()
execute_process(
  COMMAND "${GIT}" apply --ignore-whitespace "${PATCH}"
  RESULT_VARIABLE res ERROR_VARIABLE err)
if(NOT res EQUAL 0)
  message(FATAL_ERROR "Could not apply ${PATCH}: ${err}")
endif()
message(STATUS "Applied patch: ${PATCH}")
