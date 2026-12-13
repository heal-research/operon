# Runs operon_nsgp with --pareto-front and validates the written file.
# Required -D variables: NSGP (executable), OUT (front file), WORKDIR, ARGS (';'-separated CLI arguments).
# Optional: EXPECT_COUNT (exact number of front entries).
#           EXPECT_SELECTED_LISTED (any value): the model printed on the last stdout line must be one of the exported
#           expressions.
file(REMOVE "${OUT}")

execute_process(
    COMMAND "${NSGP}" ${ARGS} --pareto-front "${OUT}"
    WORKING_DIRECTORY "${WORKDIR}"
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE stdout
)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "operon_nsgp exited with '${rc}'")
endif()

if(NOT EXISTS "${OUT}")
    message(FATAL_ERROR "front file was not written: ${OUT}")
endif()

file(READ "${OUT}" json)
string(JSON type ERROR_VARIABLE err TYPE "${json}")
if(err OR NOT type STREQUAL "ARRAY")
    message(FATAL_ERROR "front file is not a JSON array (type='${type}', error='${err}')")
endif()
string(JSON n LENGTH "${json}")
if(n EQUAL 0)
    message(FATAL_ERROR "front file is an empty array")
endif()

if(DEFINED EXPECT_COUNT AND NOT n EQUAL EXPECT_COUNT)
    message(FATAL_ERROR "front file has ${n} entries, expected ${EXPECT_COUNT}")
endif()

set(expressions "")
math(EXPR last "${n} - 1")
foreach(i RANGE ${last})
    string(JSON expr ERROR_VARIABLE err GET "${json}" ${i} expression)
    if(err OR expr STREQUAL "")
        message(FATAL_ERROR "entry ${i}: missing or empty 'expression' (${err})")
    endif()
    list(APPEND expressions "${expr}")
    string(JSON otype ERROR_VARIABLE err TYPE "${json}" ${i} objectives)
    if(err OR NOT otype STREQUAL "ARRAY")
        message(FATAL_ERROR "entry ${i}: 'objectives' is not an array (${err})")
    endif()
endforeach()

if(DEFINED EXPECT_SELECTED_LISTED)
    string(STRIP "${stdout}" stdout)
    string(REGEX MATCH "[^\n]+$" printed "${stdout}")
    if(printed STREQUAL "")
        message(FATAL_ERROR "no model printed on stdout")
    endif()
    list(FIND expressions "${printed}" pos)
    if(pos EQUAL -1)
        message(FATAL_ERROR "printed model '${printed}' is not among the exported expressions: ${expressions}")
    endif()
endif()
message(STATUS "front file OK: ${n} entries")
