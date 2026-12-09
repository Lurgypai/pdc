#!/usr/bin/env bash
set -euo pipefail

pdc_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
if (( $# > 1 )); then
    echo "Usage: $0 [PDC-build-directory]" >&2
    exit 2
fi
build_dir=${1:-$pdc_dir/build}
if [[ ! -f "$build_dir/src/tests/CTestTestfile.cmake" ]]; then
    echo "PDC CTests are missing from $build_dir. Configure and build PDC with BUILD_TESTING=ON." >&2
    exit 1
fi
build_dir=$(cd -- "$build_dir" && pwd -P)
bin_dir="$build_dir/bin"

pdc_env=${PDC_ENV:-$pdc_dir/../../pdc_env.sh}
if [[ -n ${PDC_ENV:-} || -r "$pdc_env" ]]; then
    source "$pdc_env"
fi
export PATH="$bin_dir:$PATH"
export LD_LIBRARY_PATH="$bin_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset PDC_TMPDIR PDC_DATA_LOC

tests=(encryption_transform encryption_transform_chacha20 compression_encryption_transform
       compression_encryption_transform_2D compression_encryption_transform_3D multi_region_transform)
pattern=$(IFS='|'; printf '^(%s)$' "${tests[*]}")

# Reuse the configured CTest entries and fixture keys. The stock PDC test
# launcher clears its data directories, so run it away from the real build bin.
work_dir=$(mktemp -d "$build_dir/encryption-ctests.XXXXXX")
trap 'rm -rf -- "$work_dir"' EXIT
for program in pdc_server close_server run_test.sh "${tests[@]}"; do
    if [[ -x "$bin_dir/$program" ]]; then
        ln -s -- "$bin_dir/$program" "$work_dir/$program"
    fi
done
if [[ ! -d ${TMPDIR:-/tmp} ]]; then
    export TMPDIR="$work_dir"
fi

export PDC_CTEST_REGISTRY="$build_dir/src/tests/CTestTestfile.cmake"
export PDC_CTEST_WORK_DIR="$work_dir"
export PDC_CTEST_TESTS
PDC_CTEST_TESTS=$(IFS=';'; printf '%s' "${tests[*]}")
cat > "$work_dir/CTestTestfile.cmake" <<'CTEST'
include("$ENV{PDC_CTEST_REGISTRY}")
set_tests_properties($ENV{PDC_CTEST_TESTS} PROPERTIES WORKING_DIRECTORY "$ENV{PDC_CTEST_WORK_DIR}")
CTEST

selected_tests=$(LC_ALL=C ctest --test-dir "$work_dir" -N -R "$pattern")
if [[ $selected_tests == *'Total Tests: 0'* ]]; then
    echo "No encryption CTests are registered in $build_dir. Enable the encryption dependencies and rebuild PDC." >&2
    exit 1
fi
ctest --test-dir "$work_dir" --output-on-failure --parallel 1 -R "$pattern"
