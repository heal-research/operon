# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright 2025-present Bogdan Burlacu and contributors
#
# Runs a CLI program twice with the same seed, without and with --restarts, and checks that the restarts did extra
# coefficient-optimizer work (the res_eval column of the last progress row).
# Required -D variables: CLI (executable), WORKDIR, ARGS ('|'-separated CLI arguments).
string(REPLACE "|" ";" args "${ARGS}")

function(last_res_eval restarts out_var)
    execute_process(
        COMMAND "${CLI}" ${args} --restarts ${restarts}
        WORKING_DIRECTORY "${WORKDIR}"
        RESULT_VARIABLE rc
        OUTPUT_VARIABLE stdout
    )
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "${CLI} --restarts ${restarts} exited with '${rc}'")
    endif()
    string(REPLACE "\n" ";" lines "${stdout}")
    set(row "")
    foreach(line IN LISTS lines)
        if(line MATCHES "^ *[0-9]+ ")
            set(row "${line}")
        endif()
    endforeach()
    # progress row columns: iteration, r2_tr, r2_te, mae_tr, mae_te, nmse_tr, nmse_te, mse_tr, mse_te, best_fit,
    # avg_fit, best_len, avg_len, eval_cnt, res_eval
    string(REGEX REPLACE "^ +" "" row "${row}")
    string(REGEX REPLACE " +" ";" fields "${row}")
    list(LENGTH fields n)
    if(n LESS 15)
        message(FATAL_ERROR "no progress row found in the output of ${CLI}")
    endif()
    list(GET fields 14 value)
    set(${out_var} "${value}" PARENT_SCOPE)
endfunction()

last_res_eval(0 plain)
last_res_eval(2 restarted)
if(NOT restarted GREATER plain)
    message(FATAL_ERROR "res_eval with --restarts 2 is ${restarted}, expected more than ${plain} without restarts")
endif()
